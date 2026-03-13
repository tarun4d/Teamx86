"""
Synthetic Dataset Generator for Wireless Spectrum Analysis
Generates data for 1000 base stations over 30 days
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

# ── Config ─────────────────────────────────────────────────────────────────────
SEED = 42
NUM_BASE_STATIONS = 1000
DAYS = 30
SAMPLES_PER_HOUR = 1          # one record per hour per station
FREQ_BANDS = ["700MHz", "850MHz", "1800MHz", "2100MHz", "2600MHz", "3500MHz", "5GHz"]
INTERFERENCE_TYPES = ["none", "co-channel", "adjacent-channel", "intermod", "rogue-transmitter", "external"]

np.random.seed(SEED)
random.seed(SEED)


# ── Helper functions ────────────────────────────────────────────────────────────

def generate_base_stations(n: int) -> pd.DataFrame:
    """Create a stable lookup table of base stations with geographic clusters."""
    # Simulate a metropolitan region with suburban and rural clusters
    clusters = {
        "urban_core":    {"center": (40.712, -74.006), "radius": 0.05,  "count": int(n * 0.35)},
        "suburban_north":{"center": (40.800, -74.050), "radius": 0.15,  "count": int(n * 0.20)},
        "suburban_south":{"center": (40.620, -73.980), "radius": 0.15,  "count": int(n * 0.20)},
        "rural_west":    {"center": (40.700, -74.200), "radius": 0.30,  "count": int(n * 0.15)},
        "rural_east":    {"center": (40.690, -73.800), "radius": 0.30,  "count": int(n * 0.10)},
    }

    stations = []
    bs_id = 1
    for zone, cfg in clusters.items():
        clat, clng = cfg["center"]
        for _ in range(cfg["count"]):
            lat = clat + np.random.uniform(-cfg["radius"], cfg["radius"])
            lng = clng + np.random.uniform(-cfg["radius"], cfg["radius"])
            stations.append({
                "base_station_id": f"BS{bs_id:04d}",
                "zone": zone,
                "latitude": round(lat, 6),
                "longitude": round(lng, 6),
                "frequency_band": random.choice(FREQ_BANDS),
                "max_capacity_mbps": random.choice([50, 100, 150, 200, 300, 500]),
                "antenna_height_m": random.randint(15, 60),
                "transmit_power_dbm": random.randint(33, 46),
            })
            bs_id += 1

    # Fill any remainder
    while len(stations) < n:
        lat = 40.712 + np.random.uniform(-0.40, 0.40)
        lng = -74.006 + np.random.uniform(-0.40, 0.40)
        stations.append({
            "base_station_id": f"BS{bs_id:04d}",
            "zone": "rural_east",
            "latitude": round(lat, 6),
            "longitude": round(lng, 6),
            "frequency_band": random.choice(FREQ_BANDS),
            "max_capacity_mbps": 100,
            "antenna_height_m": 30,
            "transmit_power_dbm": 40,
        })
        bs_id += 1

    return pd.DataFrame(stations)


def traffic_multiplier(hour: int, is_weekend: bool, zone: str) -> float:
    """Return a realistic traffic multiplier based on time-of-day and zone."""
    # Diurnal curve (urban)
    urban_curve = [0.15, 0.12, 0.10, 0.10, 0.12, 0.20,
                   0.45, 0.72, 0.88, 0.92, 0.93, 0.90,
                   0.88, 0.87, 0.88, 0.90, 0.94, 0.98,
                   1.00, 0.97, 0.90, 0.78, 0.55, 0.30]
    rural_curve  = [0.10, 0.08, 0.07, 0.07, 0.10, 0.18,
                    0.40, 0.65, 0.80, 0.82, 0.80, 0.78,
                    0.76, 0.75, 0.78, 0.82, 0.88, 0.95,
                    1.00, 0.95, 0.85, 0.70, 0.50, 0.25]

    base = urban_curve[hour] if "urban" in zone else rural_curve[hour]
    if is_weekend:
        base *= 1.15 if 10 <= hour <= 22 else 0.90
    return base


def generate_signal_strength(base_power: float, traffic_mult: float) -> float:
    """RSSI in dBm – degrades under high load."""
    noise = np.random.normal(0, 2.5)
    load_penalty = -traffic_mult * 8
    return round(base_power + load_penalty + noise, 2)


def generate_interference(zone: str, hour: int, rogue_stations: set, bs_id: str) -> dict:
    """Generate interference level and type."""
    base_prob = {"urban_core": 0.25, "suburban_north": 0.12, "suburban_south": 0.12,
                 "rural_west": 0.06, "rural_east": 0.05}.get(zone, 0.08)

    # Evening hours have more interference
    time_factor = 1.4 if 18 <= hour <= 22 else 1.0
    prob = min(base_prob * time_factor, 0.45)

    is_rogue = bs_id in rogue_stations
    if is_rogue:
        itype = "rogue-transmitter"
        level = round(np.random.uniform(0.55, 0.95), 3)
    elif np.random.random() < prob:
        itype = random.choice(INTERFERENCE_TYPES[1:])
        level = round(np.random.uniform(0.20, 0.75), 3)
    else:
        itype = "none"
        level = round(np.random.uniform(0.00, 0.08), 3)

    return {"interference_type": itype, "interference_level": level}


def generate_records(stations_df: pd.DataFrame) -> pd.DataFrame:
    """Generate hourly records for every station over DAYS days."""
    start_dt = datetime(2024, 1, 1, 0, 0, 0)
    timestamps = [start_dt + timedelta(hours=h) for h in range(DAYS * 24)]

    # Randomly designate ~2% of stations as rogue transmitters
    rogue_stations = set(
        np.random.choice(stations_df["base_station_id"].values,
                         size=int(NUM_BASE_STATIONS * 0.02), replace=False)
    )

    # Large event: stadium near urban core on day 10, hours 18-23
    event_day = 10
    event_hours = set(range(event_day * 24 + 18, event_day * 24 + 24))

    records = []
    total = len(stations_df) * len(timestamps)
    print(f"Generating {total:,} records …")

    for _, station in stations_df.iterrows():
        bs_id  = station["base_station_id"]
        zone   = station["zone"]
        lat    = station["latitude"]
        lng    = station["longitude"]
        band   = station["frequency_band"]
        cap    = station["max_capacity_mbps"]
        power  = station["transmit_power_dbm"]

        for ts_idx, ts in enumerate(timestamps):
            hour       = ts.hour
            is_weekend = ts.weekday() >= 5
            t_mult     = traffic_multiplier(hour, is_weekend, zone)

            # Spike during large event
            is_event = ts_idx in event_hours and "urban" in zone
            if is_event:
                t_mult = min(t_mult * 1.80, 1.0)

            rssi       = generate_signal_strength(power, t_mult)
            interf     = generate_interference(zone, hour, rogue_stations, bs_id)
            traffic    = round(cap * t_mult * np.random.uniform(0.85, 1.05), 2)
            bw_usage   = round(min(traffic / cap, 1.0) * 100, 2)           # %
            num_users  = int(t_mult * random.randint(50, 500) * np.random.uniform(0.9, 1.1))
            snr        = round(rssi - (-95 + interf["interference_level"] * 20), 2)
            throughput = round(traffic * (1 - interf["interference_level"] * 0.4), 2)

            records.append({
                "base_station_id":   bs_id,
                "timestamp":         ts.isoformat(),
                "latitude":          lat,
                "longitude":         lng,
                "frequency_band":    band,
                "signal_strength_dbm": rssi,
                "interference_level":  interf["interference_level"],
                "interference_type":   interf["interference_type"],
                "num_users":          num_users,
                "user_traffic_mbps":  traffic,
                "bandwidth_usage_pct": bw_usage,
                "throughput_mbps":    throughput,
                "snr_db":             snr,
                "zone":               zone,
                "is_event_period":    int(is_event),
                "is_rogue_transmitter": int(bs_id in rogue_stations),
            })

    return pd.DataFrame(records)


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    out_dir = os.path.join(os.path.dirname(__file__), "synthetic")
    os.makedirs(out_dir, exist_ok=True)

    print("Step 1/3 – Generating base station metadata …")
    stations_df = generate_base_stations(NUM_BASE_STATIONS)
    stations_path = os.path.join(out_dir, "base_stations.csv")
    stations_df.to_csv(stations_path, index=False)
    print(f"  Saved {len(stations_df)} stations → {stations_path}")

    print("Step 2/3 – Generating time-series records …")
    records_df = generate_records(stations_df)
    records_path = os.path.join(out_dir, "spectrum_records.csv")
    records_df.to_csv(records_path, index=False)
    print(f"  Saved {len(records_df):,} records → {records_path}")

    print("Step 3/3 – Generating summary statistics …")
    summary = records_df.groupby("base_station_id").agg(
        avg_signal_strength   = ("signal_strength_dbm", "mean"),
        avg_interference      = ("interference_level", "mean"),
        avg_bandwidth_pct     = ("bandwidth_usage_pct", "mean"),
        avg_users             = ("num_users", "mean"),
        peak_traffic_mbps     = ("user_traffic_mbps", "max"),
        interference_events   = ("interference_level", lambda x: (x > 0.20).sum()),
    ).reset_index().round(3)
    summary_path = os.path.join(out_dir, "station_summary.csv")
    summary.merge(stations_df[["base_station_id", "zone", "latitude", "longitude",
                                "frequency_band", "max_capacity_mbps"]],
                  on="base_station_id").to_csv(summary_path, index=False)
    print(f"  Saved summary → {summary_path}")
    print("\nDataset generation complete.")
    print(records_df.dtypes)
    print(records_df.head(3))


if __name__ == "__main__":
    main()
