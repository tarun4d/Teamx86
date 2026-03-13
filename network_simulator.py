"""
Network Simulation Engine
==========================
Simulates base stations, mobile users, spectrum demand, and interference
under configurable scenarios:
  • steady_state    — normal operation
  • large_event     — stadium / concert demand spike
  • network_outage  — base station failures
  • traffic_spike   — sudden broadband surge
"""

import math
import random
import uuid
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum

# ── Config ─────────────────────────────────────────────────────────────────────
EARTH_R = 6371.0
FREQ_BANDS  = ["700MHz", "850MHz", "1800MHz", "2100MHz", "2600MHz", "3500MHz"]
BAND_RADIUS = {"700MHz": 5.0, "850MHz": 4.0, "1800MHz": 2.5,
               "2100MHz": 2.0, "2600MHz": 1.5, "3500MHz": 0.8}   # km coverage


class ScenarioType(str, Enum):
    STEADY_STATE   = "steady_state"
    LARGE_EVENT    = "large_event"
    NETWORK_OUTAGE = "network_outage"
    TRAFFIC_SPIKE  = "traffic_spike"


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class SimBaseStation:
    station_id:  str
    lat:         float
    lng:         float
    band:        str
    capacity:    float       # Mbps
    is_active:   bool = True
    load:        float = 0.0 # 0-1
    interference: float = 0.0

    @property
    def coverage_radius_km(self) -> float:
        return BAND_RADIUS.get(self.band, 2.0)


@dataclass
class MobileUser:
    user_id:    str
    lat:        float
    lng:        float
    data_rate:  float        # Mbps demanded
    connected_bs: Optional[str] = None


@dataclass
class SimSnapshot:
    tick:               int
    timestamp_offset_s: int
    base_stations:      List[SimBaseStation]
    users:              List[MobileUser]
    interference_events: List[Dict]
    kpis: Dict = field(default_factory=dict)


# ── Geometry ───────────────────────────────────────────────────────────────────

def haversine_km(lat1, lng1, lat2, lng2):
    r = math.radians
    a = (math.sin(r(lat2-lat1)/2)**2 +
         math.cos(r(lat1)) * math.cos(r(lat2)) * math.sin(r(lng2-lng1)/2)**2)
    return EARTH_R * 2 * math.asin(math.sqrt(a))


# ── Simulation ─────────────────────────────────────────────────────────────────

class NetworkSimulator:
    """
    Discrete-event network simulator.

    Parameters
    ----------
    n_stations   : number of base stations
    n_users      : initial number of mobile users
    center       : (lat, lng) of simulation area
    area_radius  : km radius of simulation area
    tick_seconds : time step in seconds (default 60 = 1 minute)
    seed         : RNG seed
    """

    def __init__(
        self,
        n_stations:   int   = 50,
        n_users:      int   = 500,
        center:       Tuple = (40.712, -74.006),
        area_radius:  float = 5.0,
        tick_seconds: int   = 60,
        seed:         int   = 42,
    ):
        self.rng          = np.random.default_rng(seed)
        self.center       = center
        self.area_radius  = area_radius
        self.tick_seconds = tick_seconds
        self.tick         = 0
        self.history: List[SimSnapshot] = []

        self.base_stations: Dict[str, SimBaseStation] = {}
        self.users: Dict[str, MobileUser] = {}

        self._init_base_stations(n_stations)
        self._init_users(n_users)

    # ── Initialisation ──────────────────────────────────────────────────────────

    def _random_point(self, radius_km: float) -> Tuple[float, float]:
        """Random point within radius_km of center."""
        r  = radius_km * math.sqrt(self.rng.random())
        th = self.rng.random() * 2 * math.pi
        dlat = math.degrees(r / EARTH_R)
        dlng = math.degrees(r / (EARTH_R * math.cos(math.radians(self.center[0]))))
        return (self.center[0] + dlat * math.cos(th),
                self.center[1] + dlng * math.sin(th))

    def _init_base_stations(self, n: int):
        for i in range(n):
            lat, lng = self._random_point(self.area_radius)
            bs = SimBaseStation(
                station_id=f"BS{i:04d}",
                lat=lat, lng=lng,
                band=random.choice(FREQ_BANDS),
                capacity=self.rng.choice([100.0, 150.0, 200.0, 300.0]),
            )
            self.base_stations[bs.station_id] = bs

    def _init_users(self, n: int):
        for i in range(n):
            lat, lng = self._random_point(self.area_radius)
            u = MobileUser(
                user_id=f"U{i:06d}",
                lat=lat, lng=lng,
                data_rate=self.rng.uniform(0.5, 10.0),
            )
            self.users[u.user_id] = u

    # ── Association ────────────────────────────────────────────────────────────

    def _associate_users(self):
        """Connect each user to nearest active base station within coverage."""
        active_bs = [bs for bs in self.base_stations.values() if bs.is_active]
        for user in self.users.values():
            best_bs, best_d = None, float("inf")
            for bs in active_bs:
                d = haversine_km(user.lat, user.lng, bs.lat, bs.lng)
                if d < bs.coverage_radius_km and d < best_d:
                    best_d, best_bs = d, bs
            user.connected_bs = best_bs.station_id if best_bs else None

    # ── Load & interference ────────────────────────────────────────────────────

    def _compute_load(self):
        load_map: Dict[str, float] = {sid: 0.0 for sid in self.base_stations}
        for user in self.users.values():
            if user.connected_bs and user.connected_bs in load_map:
                load_map[user.connected_bs] += user.data_rate

        for sid, bs in self.base_stations.items():
            demanded = load_map[sid]
            bs.load  = min(demanded / bs.capacity, 1.0) if bs.capacity > 0 else 0.0

    def _compute_interference(self):
        bs_list = list(self.base_stations.values())
        for i, bs_i in enumerate(bs_list):
            if not bs_i.is_active:
                bs_i.interference = 0.0
                continue
            total = 0.0
            for j, bs_j in enumerate(bs_list):
                if i == j or not bs_j.is_active:
                    continue
                d = haversine_km(bs_i.lat, bs_i.lng, bs_j.lat, bs_j.lng)
                if d < 3.0:   # only nearby stations matter
                    same   = 1.0 if bs_i.band == bs_j.band else 0.0
                    adj    = 0.4 if abs(FREQ_BANDS.index(bs_i.band) -
                                       FREQ_BANDS.index(bs_j.band)) == 1 else 0.0
                    total += (same + adj) * (1 - d / 3.0) * bs_j.load
            bs_i.interference = min(total, 1.0)

    # ── User mobility ──────────────────────────────────────────────────────────

    def _move_users(self, speed_mps: float = 1.5):
        """Random-walk user positions."""
        d_km = speed_mps * self.tick_seconds / 1000.0
        for user in self.users.values():
            angle = self.rng.random() * 2 * math.pi
            dlat  = math.degrees(d_km * math.cos(angle) / EARTH_R)
            dlng  = math.degrees(d_km * math.sin(angle) /
                                 (EARTH_R * math.cos(math.radians(user.lat))))
            user.lat = max(self.center[0] - 0.1, min(self.center[0] + 0.1,
                                                      user.lat + dlat))
            user.lng = max(self.center[1] - 0.1, min(self.center[1] + 0.1,
                                                      user.lng + dlng))

    # ── Scenarios ──────────────────────────────────────────────────────────────

    def apply_scenario(self, scenario: ScenarioType, **kwargs):
        if scenario == ScenarioType.LARGE_EVENT:
            self._scenario_large_event(**kwargs)
        elif scenario == ScenarioType.NETWORK_OUTAGE:
            self._scenario_outage(**kwargs)
        elif scenario == ScenarioType.TRAFFIC_SPIKE:
            self._scenario_traffic_spike(**kwargs)
        # steady_state: no changes

    def _scenario_large_event(
        self,
        event_lat: float  = None,
        event_lng: float  = None,
        extra_users: int  = 2000,
        radius_km: float  = 0.5,
    ):
        """Inject a mass of users at a geographic point (e.g., stadium)."""
        lat = event_lat or self.center[0]
        lng = event_lng or self.center[1]
        for i in range(extra_users):
            u_lat = lat + self.rng.uniform(-radius_km * 0.01, radius_km * 0.01)
            u_lng = lng + self.rng.uniform(-radius_km * 0.01, radius_km * 0.01)
            uid   = f"EVENT_U{i:06d}"
            self.users[uid] = MobileUser(
                user_id=uid, lat=u_lat, lng=u_lng,
                data_rate=self.rng.uniform(2.0, 15.0)
            )
        print(f"  [Scenario] Large event: +{extra_users} users near ({lat:.4f}, {lng:.4f})")

    def _scenario_outage(self, n_outages: int = 3, station_ids: List[str] = None):
        """Take random (or specified) base stations offline."""
        ids = station_ids or random.sample(list(self.base_stations.keys()), n_outages)
        for sid in ids:
            if sid in self.base_stations:
                self.base_stations[sid].is_active = False
        print(f"  [Scenario] Network outage: {ids} taken offline")

    def _scenario_traffic_spike(self, multiplier: float = 3.0):
        """Multiply all user data rates by multiplier."""
        for user in self.users.values():
            user.data_rate *= multiplier
        print(f"  [Scenario] Traffic spike: all user data_rates × {multiplier}")

    def restore_scenario(self):
        """Undo outages and traffic spikes."""
        for bs in self.base_stations.values():
            bs.is_active = True
        event_keys = [k for k in self.users if k.startswith("EVENT_")]
        for k in event_keys:
            del self.users[k]

    # ── KPI snapshot ───────────────────────────────────────────────────────────

    def _kpis(self) -> Dict:
        active    = [bs for bs in self.base_stations.values() if bs.is_active]
        connected = sum(1 for u in self.users.values() if u.connected_bs)
        return {
            "active_base_stations":   len(active),
            "total_users":            len(self.users),
            "connected_users":        connected,
            "coverage_rate":          connected / max(len(self.users), 1),
            "avg_load":               np.mean([bs.load for bs in active]) if active else 0,
            "peak_load":              max((bs.load for bs in active), default=0),
            "avg_interference":       np.mean([bs.interference for bs in active]) if active else 0,
            "overloaded_stations":    sum(1 for bs in active if bs.load > 0.9),
            "high_interference_stas": sum(1 for bs in active if bs.interference > 0.5),
        }

    def _interference_events(self) -> List[Dict]:
        events = []
        for bs in self.base_stations.values():
            if bs.is_active and bs.interference > 0.4:
                events.append({
                    "station_id":  bs.station_id,
                    "lat":         bs.lat,
                    "lng":         bs.lng,
                    "interference": round(bs.interference, 4),
                    "load":        round(bs.load, 4),
                    "band":        bs.band,
                    "severity":    "high" if bs.interference > 0.7 else "medium",
                })
        return events

    # ── Step & run ─────────────────────────────────────────────────────────────

    def step(self) -> SimSnapshot:
        self._move_users()
        self._associate_users()
        self._compute_load()
        self._compute_interference()

        snap = SimSnapshot(
            tick=self.tick,
            timestamp_offset_s=self.tick * self.tick_seconds,
            base_stations=list(self.base_stations.values()),
            users=list(self.users.values()),
            interference_events=self._interference_events(),
            kpis=self._kpis(),
        )
        self.history.append(snap)
        self.tick += 1
        return snap

    def run(
        self,
        n_ticks:  int,
        scenario: Optional[ScenarioType] = None,
        inject_at: Optional[int] = None,
        **scenario_kwargs,
    ) -> List[SimSnapshot]:
        """
        Run simulation for n_ticks steps.
        Optionally inject a scenario at tick inject_at.
        """
        snapshots = []
        for t in range(n_ticks):
            if scenario and inject_at is not None and t == inject_at:
                self.apply_scenario(scenario, **scenario_kwargs)
            snap = self.step()
            snapshots.append(snap)
        return snapshots

    def to_dataframe(self) -> pd.DataFrame:
        """Export KPI history as a DataFrame."""
        rows = []
        for snap in self.history:
            row = {"tick": snap.tick, "time_s": snap.timestamp_offset_s}
            row.update(snap.kpis)
            rows.append(row)
        return pd.DataFrame(rows)


# ── Demo ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Steady-state simulation (30 ticks) ===")
    sim = NetworkSimulator(n_stations=30, n_users=300, seed=7)
    snaps = sim.run(30)
    df = sim.to_dataframe()
    print(df[["tick", "connected_users", "avg_load", "avg_interference",
              "overloaded_stations"]].tail(5).to_string())

    print("\n=== Large event scenario (inject at tick 10) ===")
    sim2 = NetworkSimulator(n_stations=30, n_users=300, seed=7)
    snaps2 = sim2.run(
        20,
        scenario=ScenarioType.LARGE_EVENT,
        inject_at=10,
        extra_users=500,
    )
    df2 = sim2.to_dataframe()
    print(df2[["tick", "total_users", "coverage_rate", "avg_load",
               "overloaded_stations"]].to_string())

    print("\n=== Network outage scenario (inject at tick 5) ===")
    sim3 = NetworkSimulator(n_stations=30, n_users=300, seed=7)
    snaps3 = sim3.run(15, scenario=ScenarioType.NETWORK_OUTAGE, inject_at=5, n_outages=5)
    df3 = sim3.to_dataframe()
    print(df3[["tick", "active_base_stations", "connected_users",
               "coverage_rate"]].to_string())
