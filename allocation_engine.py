"""
Adaptive Spectrum Allocation Engine
=====================================
Uses constrained optimization (scipy) + a simple Q-learning agent to
dynamically assign frequency bands to base stations, minimising interference
and maximising spectrum utilisation.

Components:
  AllocationOptimizer  – one-shot scipy optimisation
  SpectrumRLAgent      – online Q-table RL agent (suitable for small networks)
  AllocationEngine     – unified facade used by the FastAPI layer
"""

import math
import random
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict

# ── Data structures ─────────────────────────────────────────────────────────────

FREQ_BANDS = ["700MHz", "850MHz", "1800MHz", "2100MHz", "2600MHz", "3500MHz"]
BAND_CAPACITY = {          # relative capacity weight
    "700MHz":  0.60, "850MHz":  0.70, "1800MHz": 0.90,
    "2100MHz": 1.00, "2600MHz": 1.20, "3500MHz": 1.50,
}
BAND_IDX = {b: i for i, b in enumerate(FREQ_BANDS)}
N_BANDS  = len(FREQ_BANDS)


@dataclass
class BaseStation:
    station_id:      str
    lat:             float
    lng:             float
    current_band:    str
    demand_forecast: float       # normalised 0-1
    interference_lvl: float      # 0-1
    capacity_used:   float       # 0-1

@dataclass
class AllocationResult:
    station_id:       str
    recommended_band: str
    current_band:     str
    expected_interference_reduction: float
    expected_utilisation_gain:       float
    reason:           str


# ── Helpers ─────────────────────────────────────────────────────────────────────

def haversine_km(lat1, lng1, lat2, lng2):
    r = math.radians
    a = math.sin(r(lat2-lat1)/2)**2 + math.cos(r(lat1))*math.cos(r(lat2))*math.sin(r(lng2-lng1)/2)**2
    return 6371 * 2 * math.asin(math.sqrt(a))


def interference_penalty(band_a: str, band_b: str, distance_km: float) -> float:
    """
    Heuristic co-channel / adjacent-channel penalty.
    Returns 0-1 (1 = maximum mutual interference).
    """
    ia, ib = BAND_IDX[band_a], BAND_IDX[band_b]
    delta  = abs(ia - ib)
    if delta == 0:
        base = 1.0         # same channel → full co-channel
    elif delta == 1:
        base = 0.5         # adjacent channel
    else:
        base = 0.0

    # Penalty fades with distance (significant below 5 km)
    proximity = max(0.0, 1.0 - distance_km / 5.0)
    return base * proximity


# ── LP-based one-shot optimiser ─────────────────────────────────────────────────

class AllocationOptimizer:
    """
    Formulates the band assignment as a linear programme:
      minimise:  w1 * interference  +  w2 * (1 - utilisation)
      subject to: each station assigned exactly one band (binary → relaxed LP)
    """

    def __init__(self, w_interference: float = 0.6, w_utilisation: float = 0.4):
        self.w1 = w_interference
        self.w2 = w_utilisation

    def _build_cost_vector(
        self, stations: List[BaseStation]
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(stations)
        c = np.zeros(n * N_BANDS)          # objective coefficients

        for i, st in enumerate(stations):
            for b_idx, band in enumerate(FREQ_BANDS):
                var_idx = i * N_BANDS + b_idx

                # Interference cost: sum penalties against all neighbours
                interf = 0.0
                for j, nb in enumerate(stations):
                    if i == j:
                        continue
                    dist = haversine_km(st.lat, st.lng, nb.lat, nb.lng)
                    nb_band = FREQ_BANDS[b_idx]   # candidate band for station i
                    interf += interference_penalty(nb_band, nb.current_band, dist)

                # Utilisation benefit (higher capacity band for high-demand stations)
                cap_benefit = BAND_CAPACITY[band] * st.demand_forecast

                c[var_idx] = self.w1 * interf - self.w2 * cap_benefit

        return c

    def optimise(self, stations: List[BaseStation]) -> List[AllocationResult]:
        n   = len(stations)
        c   = self._build_cost_vector(stations)

        # Equality constraint: exactly one band per station (relaxed LP)
        A_eq = np.zeros((n, n * N_BANDS))
        b_eq = np.ones(n)
        for i in range(n):
            A_eq[i, i * N_BANDS:(i + 1) * N_BANDS] = 1.0

        bounds = [(0, 1)] * (n * N_BANDS)

        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

        results = []
        for i, st in enumerate(stations):
            probs   = res.x[i * N_BANDS:(i + 1) * N_BANDS]
            best_b  = FREQ_BANDS[int(probs.argmax())]

            # Estimate gains
            old_if  = sum(interference_penalty(st.current_band, nb.current_band,
                          haversine_km(st.lat, st.lng, nb.lat, nb.lng))
                          for j, nb in enumerate(stations) if i != j)
            new_if  = sum(interference_penalty(best_b, nb.current_band,
                          haversine_km(st.lat, st.lng, nb.lat, nb.lng))
                          for j, nb in enumerate(stations) if i != j)

            results.append(AllocationResult(
                station_id=st.station_id,
                recommended_band=best_b,
                current_band=st.current_band,
                expected_interference_reduction=round(max(0, old_if - new_if), 4),
                expected_utilisation_gain=round(
                    BAND_CAPACITY[best_b] - BAND_CAPACITY[st.current_band], 4),
                reason="LP optimisation"
            ))

        return results


# ── Q-learning RL agent ─────────────────────────────────────────────────────────

class SpectrumRLAgent:
    """
    Tabular Q-learning for small networks (< 50 stations).
    State  : (station_id, discretised_demand_bucket, interference_bucket)
    Action : choose from N_BANDS bands
    Reward : -(interference_penalty) + utilisation_gain
    """

    def __init__(
        self,
        stations: List[BaseStation],
        alpha:  float = 0.1,
        gamma:  float = 0.95,
        eps:    float = 1.0,
        eps_min: float = 0.05,
        eps_decay: float = 0.995,
    ):
        self.stations  = {s.station_id: s for s in stations}
        self.alpha     = alpha
        self.gamma     = gamma
        self.eps       = eps
        self.eps_min   = eps_min
        self.eps_decay = eps_decay
        self.q_table: Dict[Tuple, np.ndarray] = defaultdict(lambda: np.zeros(N_BANDS))

    def _state(self, station: BaseStation) -> Tuple:
        demand_b = min(int(station.demand_forecast * 5), 4)       # 0-4
        interf_b = min(int(station.interference_lvl * 5), 4)      # 0-4
        return (station.station_id, demand_b, interf_b)

    def _reward(self, station: BaseStation, new_band: str, all_stations: List[BaseStation]) -> float:
        interf_total = sum(
            interference_penalty(new_band, nb.current_band,
                                 haversine_km(station.lat, station.lng, nb.lat, nb.lng))
            for nb in all_stations if nb.station_id != station.station_id
        )
        util_gain = BAND_CAPACITY[new_band] * station.demand_forecast
        return -interf_total + util_gain

    def select_action(self, state: Tuple) -> int:
        if random.random() < self.eps:
            return random.randrange(N_BANDS)
        return int(self.q_table[state].argmax())

    def update(self, state, action, reward, next_state):
        q_old = self.q_table[state][action]
        q_next_max = self.q_table[next_state].max()
        self.q_table[state][action] = q_old + self.alpha * (
            reward + self.gamma * q_next_max - q_old
        )

    def train(self, n_episodes: int = 2000) -> List[float]:
        all_stations = list(self.stations.values())
        rewards_ep   = []
        for _ in range(n_episodes):
            ep_reward = 0.0
            for station in all_stations:
                state  = self._state(station)
                action = self.select_action(state)
                new_band = FREQ_BANDS[action]

                reward = self._reward(station, new_band, all_stations)
                ep_reward += reward

                # Simulate transition: update station's band
                station.current_band = new_band
                next_state = self._state(station)
                self.update(state, action, reward, next_state)

            self.eps = max(self.eps_min, self.eps * self.eps_decay)
            rewards_ep.append(ep_reward)

        return rewards_ep

    def recommend(self) -> List[AllocationResult]:
        results = []
        all_stations = list(self.stations.values())
        for station in all_stations:
            state       = self._state(station)
            best_action = int(self.q_table[state].argmax())
            best_band   = FREQ_BANDS[best_action]
            results.append(AllocationResult(
                station_id=station.station_id,
                recommended_band=best_band,
                current_band=station.current_band,
                expected_interference_reduction=float(self.q_table[state][best_action]),
                expected_utilisation_gain=BAND_CAPACITY[best_band] * station.demand_forecast,
                reason="Q-learning RL agent"
            ))
        return results


# ── Unified facade ──────────────────────────────────────────────────────────────

class AllocationEngine:
    """
    Usage:
        engine  = AllocationEngine(method="lp")  # or "rl"
        recs    = engine.recommend(stations, demand_predictions, interference_reports)
        # → List[AllocationResult]
    """

    def __init__(self, method: str = "lp"):
        assert method in ("lp", "rl"), "method must be 'lp' or 'rl'"
        self.method = method

    def recommend(
        self,
        stations:            List[Dict],
        demand_predictions:  Dict[str, float],   # station_id → normalised demand
        interference_reports: Dict[str, float],  # station_id → interference level
    ) -> List[Dict]:

        bs_list = [
            BaseStation(
                station_id=s["base_station_id"],
                lat=s["latitude"],
                lng=s["longitude"],
                current_band=s["frequency_band"],
                demand_forecast=demand_predictions.get(s["base_station_id"], 0.5),
                interference_lvl=interference_reports.get(s["base_station_id"], 0.1),
                capacity_used=s.get("bandwidth_usage_pct", 50) / 100,
            )
            for s in stations
        ]

        if self.method == "lp":
            opt     = AllocationOptimizer()
            results = opt.optimise(bs_list)
        else:
            agent   = SpectrumRLAgent(bs_list)
            agent.train(n_episodes=1000)
            results = agent.recommend()

        return [
            {
                "station_id":        r.station_id,
                "current_band":      r.current_band,
                "recommended_band":  r.recommended_band,
                "change_needed":     r.current_band != r.recommended_band,
                "interference_gain": r.expected_interference_reduction,
                "utilisation_gain":  r.expected_utilisation_gain,
                "reason":            r.reason,
            }
            for r in results
        ]


# ── Demo ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rng = np.random.default_rng(1)

    stations = [
        {"base_station_id": f"BS{i:04d}",
         "latitude": 40.712 + rng.uniform(-0.1, 0.1),
         "longitude": -74.006 + rng.uniform(-0.1, 0.1),
         "frequency_band": random.choice(FREQ_BANDS),
         "bandwidth_usage_pct": rng.uniform(20, 95)}
        for i in range(20)
    ]

    demand   = {s["base_station_id"]: rng.uniform(0.3, 1.0) for s in stations}
    interf   = {s["base_station_id"]: rng.uniform(0.0, 0.6) for s in stations}

    for method in ("lp", "rl"):
        print(f"\n{'='*50}")
        print(f"Method: {method.upper()}")
        engine = AllocationEngine(method=method)
        recs   = engine.recommend(stations, demand, interf)
        changes = [r for r in recs if r["change_needed"]]
        print(f"  Stations needing reallocation: {len(changes)}/{len(recs)}")
        for r in changes[:5]:
            print(f"  {r['station_id']}: {r['current_band']} → {r['recommended_band']}  "
                  f"(interf_gain={r['interference_gain']:.3f})")
