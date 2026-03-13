"""
Interference Source Localization
=================================
Estimates the geographic location of an interference source using:
  1. Weighted least-squares triangulation (path-loss model)
  2. Gradient-boosted regression refinement (ML)

Input  : list of {lat, lng, rssi, frequency_mhz} for ≥3 base stations
Output : estimated (latitude, longitude) of interference source
"""

import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings("ignore")

# ── Constants ──────────────────────────────────────────────────────────────────
EARTH_RADIUS_KM = 6371.0
DEFAULT_PATH_LOSS_EXP = 3.5      # typical urban value; range 2 (free space) – 4 (dense urban)
DEFAULT_TX_POWER_DBM  = 30.0     # assumed rogue transmitter power


# ── Geometry helpers ───────────────────────────────────────────────────────────

def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in km."""
    r  = math.radians
    d  = math.sin(r(lat2 - lat1) / 2) ** 2
    d += math.cos(r(lat1)) * math.cos(r(lat2)) * math.sin(r(lng2 - lng1) / 2) ** 2
    return EARTH_RADIUS_KM * 2 * math.asin(math.sqrt(d))


def offset_point(lat: float, lng: float, d_km: float, bearing_deg: float) -> Tuple[float, float]:
    """Move (lat, lng) by d_km in direction bearing_deg."""
    R  = EARTH_RADIUS_KM
    br = math.radians(bearing_deg)
    dr = d_km / R
    la1, lo1 = math.radians(lat), math.radians(lng)
    la2 = math.asin(math.sin(la1) * math.cos(dr) +
                    math.cos(la1) * math.sin(dr) * math.cos(br))
    lo2 = lo1 + math.atan2(
        math.sin(br) * math.sin(dr) * math.cos(la1),
        math.cos(dr) - math.sin(la1) * math.sin(la2)
    )
    return math.degrees(la2), math.degrees(lo2)


def rssi_to_distance_km(
    rssi_dbm: float,
    tx_power_dbm: float = DEFAULT_TX_POWER_DBM,
    path_loss_exp: float = DEFAULT_PATH_LOSS_EXP,
    freq_mhz: float = 2100.0,
) -> float:
    """
    Free-space / log-distance path loss model:
      RSSI = Pt - 10*n*log10(d) - FSPL_1m
    Solved for d (km).
    """
    fspl_1m   = 20 * math.log10(freq_mhz) + 20 * math.log10(1e-3) + 92.44
    path_loss = tx_power_dbm - rssi_dbm
    exponent  = (path_loss - fspl_1m) / (10 * path_loss_exp)
    d_m       = 10 ** exponent
    return max(d_m / 1000.0, 1e-6)


# ── Triangulation ──────────────────────────────────────────────────────────────

def triangulate(
    observations: List[Dict],
    tx_power_dbm:  float = DEFAULT_TX_POWER_DBM,
    path_loss_exp: float = DEFAULT_PATH_LOSS_EXP,
) -> Tuple[float, float, float]:
    """
    Weighted least-squares triangulation.

    observations: list of dicts, each:
        { 'lat', 'lng', 'rssi_dbm', 'frequency_mhz' }

    Returns: (estimated_lat, estimated_lng, residual_error)
    """
    if len(observations) < 3:
        raise ValueError("Need at least 3 base-station observations.")

    # Convert RSSI → distance estimate for each observer
    lats, lngs, dists, weights = [], [], [], []
    for obs in observations:
        d = rssi_to_distance_km(obs["rssi_dbm"], tx_power_dbm, path_loss_exp, obs.get("frequency_mhz", 2100))
        lats.append(obs["lat"])
        lngs.append(obs["lng"])
        dists.append(d)
        # Weight inversely proportional to estimated distance (closer BS → more reliable)
        weights.append(1.0 / (d + 1e-6))

    lats, lngs, dists, weights = map(np.array, [lats, lngs, dists, weights])
    init_lat = np.average(lats, weights=weights)
    init_lng = np.average(lngs, weights=weights)

    def cost(xy):
        lat_e, lng_e = xy
        residuals = []
        for i in range(len(lats)):
            d_est  = haversine_km(lats[i], lngs[i], lat_e, lng_e)
            residuals.append(weights[i] * (d_est - dists[i]) ** 2)
        return sum(residuals)

    result = minimize(cost, x0=[init_lat, init_lng], method="Nelder-Mead",
                      options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 5000})

    lat_est, lng_est = result.x
    return lat_est, lng_est, result.fun


# ── ML Refinement ──────────────────────────────────────────────────────────────

def build_feature_vector(observations: List[Dict]) -> np.ndarray:
    """
    Pack per-observation measurements into a fixed-length feature vector.
    Sort by RSSI descending (strongest signal first) and take top-8.
    """
    obs_sorted = sorted(observations, key=lambda o: o["rssi_dbm"], reverse=True)
    obs_sorted = obs_sorted[:8]

    features = []
    for obs in obs_sorted:
        features.extend([
            obs["lat"],
            obs["lng"],
            obs["rssi_dbm"],
            obs.get("frequency_mhz", 2100) / 5000,   # normalise
        ])
    # Pad to 8 observations
    while len(features) < 32:
        features.extend([0.0, 0.0, -120.0, 0.0])

    return np.array(features[:32], dtype=np.float32)


def generate_training_data(n_samples: int = 5000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthetic training data:
    • Place a random interference source
    • Simulate RSSI at random base stations
    • Build feature vectors + triangulation estimate as additional features
    Returns: X, y_lat, y_lng
    """
    rng = np.random.default_rng(7)
    city_lat, city_lng = 40.712, -74.006

    X, y_lat, y_lng = [], [], []

    for _ in range(n_samples):
        # True source position
        true_lat = city_lat + rng.uniform(-0.3, 0.3)
        true_lng = city_lng + rng.uniform(-0.3, 0.3)
        tx_pwr   = rng.uniform(20, 45)

        # Random base stations around source
        n_obs = rng.integers(3, 9)
        obs = []
        for _ in range(n_obs):
            bs_lat = city_lat + rng.uniform(-0.4, 0.4)
            bs_lng = city_lng + rng.uniform(-0.4, 0.4)
            d_km   = haversine_km(bs_lat, bs_lng, true_lat, true_lng)
            freq   = rng.choice([700, 850, 1800, 2100, 2600, 3500])
            fspl   = 20 * math.log10(freq) + 20 * math.log10(max(d_km * 1000, 1)) + 92.44 - 60
            rssi   = tx_pwr - fspl + rng.normal(0, 3)  # 3 dB measurement noise
            obs.append({"lat": bs_lat, "lng": bs_lng, "rssi_dbm": float(rssi), "frequency_mhz": float(freq)})

        try:
            tri_lat, tri_lng, _ = triangulate(obs, tx_power_dbm=tx_pwr)
        except Exception:
            continue

        fv = build_feature_vector(obs)
        # Append triangulation estimate as extra features
        fv = np.append(fv, [tri_lat, tri_lng])
        X.append(fv)
        y_lat.append(true_lat)
        y_lng.append(true_lng)

    return np.array(X), np.array(y_lat), np.array(y_lng)


def train_localization_models(save: bool = True):
    print("Generating synthetic localization training data …")
    X, y_lat, y_lng = generate_training_data(5000)
    X_tr, X_te, yl_tr, yl_te, yn_tr, yn_te = train_test_split(
        X, y_lat, y_lng, test_size=0.15, random_state=42
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    params = {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05,
              "subsample": 0.8, "random_state": 42}

    print("Training latitude model …")
    lat_model = GradientBoostingRegressor(**params)
    lat_model.fit(X_tr_s, yl_tr)

    print("Training longitude model …")
    lng_model = GradientBoostingRegressor(**params)
    lng_model.fit(X_tr_s, yn_tr)

    # Evaluate
    lat_pred = lat_model.predict(X_te_s)
    lng_pred = lng_model.predict(X_te_s)
    errors_km = [haversine_km(yl_te[i], yn_te[i], lat_pred[i], lng_pred[i])
                 for i in range(len(X_te))]
    print(f"Mean localization error : {np.mean(errors_km):.3f} km")
    print(f"Median error            : {np.median(errors_km):.3f} km")
    print(f"90th percentile error   : {np.percentile(errors_km, 90):.3f} km")

    return lat_model, lng_model, scaler


# ── Inference wrapper ──────────────────────────────────────────────────────────

class InterferenceLocalizer:
    """
    Two-stage localizer:
      1. Triangulation → coarse estimate
      2. GBR refinement → precise estimate

    Usage:
        loc    = InterferenceLocalizer(lat_model, lng_model, scaler)
        result = loc.locate(observations)
        # result["estimated_lat"], result["estimated_lng"], result["error_radius_km"]
    """

    def __init__(self, lat_model, lng_model, scaler):
        self.lat_model = lat_model
        self.lng_model = lng_model
        self.scaler    = scaler

    def locate(self, observations: List[Dict]) -> Dict:
        # Stage 1: triangulation
        tri_lat, tri_lng, tri_residual = triangulate(observations)

        # Stage 2: ML refinement
        fv = build_feature_vector(observations)
        fv = np.append(fv, [tri_lat, tri_lng]).reshape(1, -1)
        fv_s = self.scaler.transform(fv)

        ml_lat = float(self.lat_model.predict(fv_s)[0])
        ml_lng = float(self.lng_model.predict(fv_s)[0])

        # Rough confidence: stronger / more observers → tighter radius
        n_obs = len(observations)
        mean_rssi = np.mean([o["rssi_dbm"] for o in observations])
        error_radius = max(0.1, 2.0 / math.sqrt(n_obs) * (1 + abs(mean_rssi + 70) / 30))

        return {
            "estimated_lat":    ml_lat,
            "estimated_lng":    ml_lng,
            "triangulation_lat": tri_lat,
            "triangulation_lng": tri_lng,
            "error_radius_km":  round(error_radius, 3),
            "num_observations": n_obs,
            "method":           "triangulation+gbr",
        }


# ── Demo ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    lat_m, lng_m, sc = train_localization_models()

    localizer = InterferenceLocalizer(lat_m, lng_m, sc)

    # Simulate 5 base stations detecting a rogue transmitter
    test_obs = [
        {"lat": 40.720, "lng": -74.010, "rssi_dbm": -62.0, "frequency_mhz": 2100},
        {"lat": 40.700, "lng": -74.020, "rssi_dbm": -71.0, "frequency_mhz": 2100},
        {"lat": 40.730, "lng": -73.990, "rssi_dbm": -78.0, "frequency_mhz": 2100},
        {"lat": 40.710, "lng": -73.980, "rssi_dbm": -80.0, "frequency_mhz": 2100},
        {"lat": 40.740, "lng": -74.030, "rssi_dbm": -85.0, "frequency_mhz": 2100},
    ]

    result = localizer.locate(test_obs)
    print("\nLocalization result:")
    for k, v in result.items():
        print(f"  {k:<25} {v}")
