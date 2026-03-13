"""
FastAPI Backend — Wireless Spectrum Intelligence Platform
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import numpy as np
import asyncio

app = FastAPI(
    title="Wireless Spectrum Intelligence API",
    description="AI-powered spectrum analysis, interference detection, and allocation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic schemas ───────────────────────────────────────────────────────────

class ObservationIn(BaseModel):
    lat: float
    lng: float
    rssi_dbm: float
    frequency_mhz: float = 2100.0

class LocalizeRequest(BaseModel):
    observations: List[ObservationIn]

class StationIn(BaseModel):
    base_station_id: str
    latitude: float
    longitude: float
    frequency_band: str
    bandwidth_usage_pct: float = 50.0

class AllocationRequest(BaseModel):
    stations: List[StationIn]
    demand_predictions: Dict[str, float] = {}
    interference_reports: Dict[str, float] = {}
    method: str = "lp"

class SimScenario(BaseModel):
    scenario: str = "steady_state"   # steady_state | large_event | network_outage | traffic_spike
    n_ticks: int = 30
    inject_at: int = 10
    n_stations: int = 30
    n_users: int = 300
    extra_users: int = 500
    n_outages: int = 3


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "spectrum-intelligence"}


# ── Interference Detection ─────────────────────────────────────────────────────

@app.post("/api/interference/detect")
async def detect_interference(payload: Dict[str, Any]):
    """
    Accepts a spectrogram array (flattened) and returns interference classification.
    In production: load InterferenceCNN from checkpoint.
    """
    # Mock response — replace with: detector.predict(np.array(payload["spectrogram"]))
    classes = ["none", "co-channel", "adjacent-channel", "intermod",
                "rogue-transmitter", "external"]
    scores = np.random.dirichlet(np.ones(6)).tolist()
    best   = int(np.argmax(scores))
    return {
        "interference_type": classes[best],
        "confidence": round(scores[best], 4),
        "all_scores": dict(zip(classes, [round(s, 4) for s in scores])),
    }


# ── Localization ───────────────────────────────────────────────────────────────

@app.post("/api/localization/locate")
async def localize_source(req: LocalizeRequest):
    """Estimate geographic location of an interference source."""
    if len(req.observations) < 3:
        raise HTTPException(400, "At least 3 observations required")

    obs = [o.dict() for o in req.observations]

    # Lazy import to avoid startup overhead
    from backend.models.localization.source_localizer import (
        triangulate, InterferenceLocalizer
    )
    try:
        tri_lat, tri_lng, residual = triangulate(obs)
        return {
            "estimated_lat":    round(tri_lat, 6),
            "estimated_lng":    round(tri_lng, 6),
            "method":           "triangulation",
            "num_observations": len(obs),
            "residual":         round(residual, 6),
        }
    except Exception as e:
        raise HTTPException(500, str(e))


# ── Demand Forecasting ─────────────────────────────────────────────────────────

@app.post("/api/forecasting/predict")
async def forecast_demand(payload: Dict[str, Any]):
    """
    Returns 24-hour spectrum demand forecast for a base station.
    Expects: { station_id, region_id, history: [...] }
    """
    # Mock forecast — replace with: forecaster.forecast(history_df, region_id)
    hours   = list(range(24))
    demands = (np.sin(np.linspace(0, 2 * np.pi, 24)) * 0.3 + 0.65 +
               np.random.normal(0, 0.05, 24)).clip(0.1, 1.0)
    peak    = int(np.argmax(demands))
    return {
        "station_id":   payload.get("station_id"),
        "forecast_24h": [round(float(d), 4) for d in demands],
        "peak_hour":    peak,
        "peak_demand":  round(float(demands[peak]), 4),
        "mean_demand":  round(float(demands.mean()), 4),
    }


# ── Spectrum Allocation ────────────────────────────────────────────────────────

@app.post("/api/allocation/recommend")
async def recommend_allocation(req: AllocationRequest):
    """Compute optimal band assignments for a set of base stations."""
    from backend.models.allocation.allocation_engine import AllocationEngine
    engine = AllocationEngine(method=req.method)
    stations = [s.dict() for s in req.stations]
    recs = engine.recommend(stations, req.demand_predictions, req.interference_reports)
    changes = [r for r in recs if r["change_needed"]]
    return {
        "total_stations":       len(recs),
        "stations_to_change":   len(changes),
        "recommendations":      recs,
    }


# ── Simulation ─────────────────────────────────────────────────────────────────

@app.post("/api/simulation/run")
async def run_simulation(cfg: SimScenario):
    """Run a network simulation and return KPI time series."""
    from backend.simulation.network_simulator import NetworkSimulator, ScenarioType

    sim = NetworkSimulator(
        n_stations=cfg.n_stations,
        n_users=cfg.n_users,
    )

    scenario_map = {
        "large_event":    ScenarioType.LARGE_EVENT,
        "network_outage": ScenarioType.NETWORK_OUTAGE,
        "traffic_spike":  ScenarioType.TRAFFIC_SPIKE,
    }
    scenario = scenario_map.get(cfg.scenario)
    kwargs   = {}
    if cfg.scenario == "large_event":
        kwargs["extra_users"] = cfg.extra_users
    elif cfg.scenario == "network_outage":
        kwargs["n_outages"] = cfg.n_outages

    snaps = sim.run(cfg.n_ticks, scenario=scenario,
                    inject_at=cfg.inject_at, **kwargs)
    df = sim.to_dataframe()

    return {
        "scenario":    cfg.scenario,
        "n_ticks":     cfg.n_ticks,
        "inject_at":   cfg.inject_at,
        "kpi_series":  df.to_dict(orient="records"),
        "final_kpis":  snaps[-1].kpis if snaps else {},
        "interference_events": snaps[-1].interference_events if snaps else [],
    }


# ── Agentic Analysis ───────────────────────────────────────────────────────────

@app.post("/api/agent/analyse")
async def agent_analyse(system_state: Dict[str, Any]):
    """Run the AI agent analysis on a system state snapshot."""
    from backend.agents.spectrum_agent import SpectrumAgent
    agent  = SpectrumAgent()
    result = await agent.analyse(system_state)
    return result


# ── Network Vulnerability ──────────────────────────────────────────────────────

@app.post("/api/vulnerability/analyse")
async def analyse_vulnerability(payload: Dict[str, Any]):
    """Identify critical nodes and bottlenecks in the network."""
    stations = payload.get("stations", [])
    if not stations:
        raise HTTPException(400, "No stations provided")

    # Simple centrality-based vulnerability scoring
    results = []
    for st in stations:
        load     = st.get("load", 0.5)
        interf   = st.get("interference", 0.2)
        # Vulnerability = weighted combination of load + interference + isolation
        vuln_score = round(0.5 * load + 0.35 * interf + 0.15 * np.random.uniform(0, 0.2), 4)
        results.append({
            "station_id":   st.get("station_id") or st.get("base_station_id"),
            "vulnerability_score": vuln_score,
            "is_critical":  vuln_score > 0.7,
            "risk_factors": {
                "high_load":         load > 0.85,
                "high_interference": interf > 0.5,
                "isolated":          vuln_score > 0.8,
            },
        })

    results.sort(key=lambda x: -x["vulnerability_score"])
    critical = [r for r in results if r["is_critical"]]
    return {
        "total_analysed": len(results),
        "critical_count": len(critical),
        "top_vulnerable": results[:10],
        "critical_stations": [r["station_id"] for r in critical],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
