"""
Agentic AI Assistant for Spectrum Intelligence
================================================
Monitors system outputs, identifies important events, summarises insights,
and recommends actions using the Anthropic Claude API.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Any
import httpx

# ── Config ─────────────────────────────────────────────────────────────────────
CLAUDE_MODEL    = "claude-sonnet-4-20250514"
MAX_TOKENS      = 1500
ANTHROPIC_URL   = "https://api.anthropic.com/v1/messages"

# Severity thresholds
INTERFERENCE_HIGH   = 0.6
INTERFERENCE_MEDIUM = 0.3
LOAD_CRITICAL       = 0.92
LOAD_WARNING        = 0.80


# ── Thresholds-based rule engine (fast, no LLM call needed) ───────────────────

class RuleEngine:
    """Lightweight rule-based event detector — runs before the LLM to filter noise."""

    def detect_events(self, system_state: Dict) -> List[Dict]:
        events = []
        kpis   = system_state.get("kpis", {})
        bs_list = system_state.get("base_stations", [])

        # Coverage drop
        cov = kpis.get("coverage_rate", 1.0)
        if cov < 0.70:
            events.append({"type": "coverage_drop", "severity": "critical",
                           "detail": f"Network coverage fell to {cov*100:.1f}%"})
        elif cov < 0.85:
            events.append({"type": "coverage_drop", "severity": "warning",
                           "detail": f"Network coverage at {cov*100:.1f}%"})

        # Overloaded stations
        overloaded = kpis.get("overloaded_stations", 0)
        if overloaded > 0:
            events.append({"type": "overload", "severity": "high" if overloaded > 5 else "medium",
                           "detail": f"{overloaded} base stations operating above 90% capacity"})

        # Interference spikes
        high_if = kpis.get("high_interference_stations", 0)
        if high_if > 0:
            events.append({"type": "interference_spike", "severity": "high" if high_if > 3 else "medium",
                           "detail": f"{high_if} stations with interference > 50%"})

        # Individual station critical alerts
        for bs in bs_list:
            if bs.get("load", 0) > LOAD_CRITICAL:
                events.append({
                    "type": "station_overload", "severity": "critical",
                    "station_id": bs["station_id"],
                    "detail": f"Station {bs['station_id']} at {bs['load']*100:.0f}% load"
                })
            if bs.get("interference", 0) > INTERFERENCE_HIGH:
                events.append({
                    "type": "high_interference", "severity": "high",
                    "station_id": bs["station_id"],
                    "detail": f"Station {bs['station_id']} interference={bs['interference']:.2f}"
                })

        return events


# ── Prompt builders ────────────────────────────────────────────────────────────

def _build_system_prompt() -> str:
    return """You are a senior wireless network intelligence analyst AI assistant.
You monitor real-time spectrum data, detect anomalies, and advise RF engineers and regulators.

When given network state data, you:
1. Identify the most important issues (prioritise by severity and impact)
2. Explain root causes concisely
3. Give specific, actionable recommendations with expected outcomes
4. Flag rogue transmitters or anomalies requiring immediate attention

Respond in structured JSON with keys: summary, critical_issues, recommendations, actions_required.
Keep each recommendation under 2 sentences. Be precise with frequency bands and station IDs."""


def _build_analysis_prompt(system_state: Dict, events: List[Dict]) -> str:
    kpis = system_state.get("kpis", {})
    allocation_recs = system_state.get("allocation_recommendations", [])[:5]
    forecast_summary = system_state.get("forecast_summary", {})
    interference_events = system_state.get("interference_events", [])[:8]

    return f"""
CURRENT NETWORK STATE (tick {system_state.get('tick', '?')}, {datetime.utcnow().isoformat()}Z):

KPIs:
{json.dumps(kpis, indent=2)}

DETECTED EVENTS ({len(events)} total):
{json.dumps(events[:10], indent=2)}

INTERFERENCE HOTSPOTS:
{json.dumps(interference_events, indent=2)}

DEMAND FORECAST (next 24h highlights):
{json.dumps(forecast_summary, indent=2)}

ALLOCATION RECOMMENDATIONS (top 5):
{json.dumps(allocation_recs, indent=2)}

Analyse this network state. Return ONLY valid JSON matching this schema:
{{
  "summary": "<2-3 sentence overall network health summary>",
  "critical_issues": [
    {{"issue": "<description>", "affected_stations": ["BS001"], "severity": "critical|high|medium"}}
  ],
  "recommendations": [
    {{"action": "<specific action>", "expected_outcome": "<outcome>", "priority": 1}}
  ],
  "actions_required": true|false,
  "network_health_score": <0-100>
}}
"""


# ── LLM call ──────────────────────────────────────────────────────────────────

async def call_claude_api(system_prompt: str, user_prompt: str) -> Dict:
    """Make async call to Anthropic Claude API."""
    payload = {
        "model":      CLAUDE_MODEL,
        "max_tokens": MAX_TOKENS,
        "system":     system_prompt,
        "messages":   [{"role": "user", "content": user_prompt}],
    }
    headers = {"Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(ANTHROPIC_URL, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    text = data["content"][0]["text"].strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:])
    if text.endswith("```"):
        text = "\n".join(text.split("\n")[:-1])

    return json.loads(text)


# ── Main agent ────────────────────────────────────────────────────────────────

class SpectrumAgent:
    """
    Autonomous spectrum intelligence agent.

    Usage (in an async context):
        agent  = SpectrumAgent()
        report = await agent.analyse(system_state)
        # report["summary"], report["recommendations"], ...

    The agent can also be used synchronously with analyse_sync()
    for quick testing.
    """

    def __init__(self):
        self.rule_engine = RuleEngine()
        self.history: List[Dict] = []

    async def analyse(self, system_state: Dict) -> Dict:
        """Full async analysis: rule engine → LLM."""
        events = self.rule_engine.detect_events(system_state)

        # Skip LLM if no significant events
        if not events and not system_state.get("force_analysis"):
            return {
                "summary": "Network operating within normal parameters. No action required.",
                "critical_issues": [],
                "recommendations": [],
                "actions_required": False,
                "network_health_score": 95,
                "source": "rule_engine",
                "events_detected": 0,
            }

        sys_prompt  = _build_system_prompt()
        user_prompt = _build_analysis_prompt(system_state, events)

        try:
            result = await call_claude_api(sys_prompt, user_prompt)
            result["source"]          = "claude_llm"
            result["events_detected"] = len(events)
            result["raw_events"]      = events
        except Exception as e:
            # Graceful fallback to rule-based summary
            result = self._fallback_analysis(events, str(e))

        self.history.append({
            "timestamp": datetime.utcnow().isoformat(),
            "tick":      system_state.get("tick"),
            "result":    result,
        })
        return result

    def _fallback_analysis(self, events: List[Dict], error: str) -> Dict:
        """Rule-based fallback when LLM is unavailable."""
        critical = [e for e in events if e.get("severity") in ("critical", "high")]
        recs     = []
        for e in critical[:3]:
            if e["type"] == "overload":
                recs.append({"action": "Initiate load balancing to adjacent bands",
                              "expected_outcome": "Reduce congestion by 20-40%", "priority": 1})
            elif e["type"] == "interference_spike":
                recs.append({"action": "Trigger interference source localization scan",
                              "expected_outcome": "Identify and mitigate interference source", "priority": 1})
            elif e["type"] == "coverage_drop":
                recs.append({"action": "Activate backup base stations or increase tx power",
                              "expected_outcome": "Restore coverage to >90%", "priority": 1})

        return {
            "summary": f"{len(events)} events detected. {len(critical)} require attention.",
            "critical_issues": [{"issue": e["detail"], "severity": e["severity"]} for e in critical],
            "recommendations": recs,
            "actions_required": len(critical) > 0,
            "network_health_score": max(30, 100 - len(critical) * 15),
            "source": "rule_engine_fallback",
            "error": error,
            "events_detected": len(events),
        }

    def analyse_sync(self, system_state: Dict) -> Dict:
        """Synchronous wrapper (for testing / scripts)."""
        import asyncio
        return asyncio.run(self.analyse(system_state))

    def get_history_summary(self, last_n: int = 10) -> List[Dict]:
        return [
            {
                "timestamp":     h["timestamp"],
                "tick":          h["tick"],
                "health_score":  h["result"].get("network_health_score"),
                "events":        h["result"].get("events_detected", 0),
                "actions_req":   h["result"].get("actions_required", False),
            }
            for h in self.history[-last_n:]
        ]


# ── FastAPI integration helper ─────────────────────────────────────────────────

def build_system_state_from_sim(sim_snapshot, allocation_recs=None, forecast=None) -> Dict:
    """
    Convert a SimSnapshot (from network_simulator.py) to the dict
    format expected by SpectrumAgent.
    """
    bs_dicts = [
        {"station_id": bs.station_id, "band": bs.band,
         "load": round(bs.load, 4), "interference": round(bs.interference, 4),
         "active": bs.is_active}
        for bs in sim_snapshot.base_stations
    ]

    return {
        "tick":                     sim_snapshot.tick,
        "kpis":                     sim_snapshot.kpis,
        "base_stations":            bs_dicts,
        "interference_events":      sim_snapshot.interference_events,
        "allocation_recommendations": allocation_recs or [],
        "forecast_summary":         forecast or {},
    }


# ── Demo (sync) ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Build a mock system state with problems
    mock_state = {
        "tick": 42,
        "kpis": {
            "active_base_stations": 28,
            "total_users": 800,
            "connected_users": 620,
            "coverage_rate": 0.775,
            "avg_load": 0.81,
            "peak_load": 0.97,
            "avg_interference": 0.38,
            "overloaded_stations": 6,
            "high_interference_stations": 4,
        },
        "base_stations": [
            {"station_id": "BS0012", "band": "2100MHz", "load": 0.97, "interference": 0.72, "active": True},
            {"station_id": "BS0031", "band": "1800MHz", "load": 0.94, "interference": 0.65, "active": True},
        ],
        "interference_events": [
            {"station_id": "BS0012", "lat": 40.72, "lng": -74.01,
             "interference": 0.72, "severity": "high", "band": "2100MHz"},
        ],
        "allocation_recommendations": [
            {"station_id": "BS0012", "current_band": "2100MHz",
             "recommended_band": "3500MHz", "reason": "LP optimisation"},
        ],
        "forecast_summary": {
            "peak_demand_hour": 19,
            "predicted_overload_stations": 9,
        },
    }

    agent  = SpectrumAgent()
    result = agent.analyse_sync(mock_state)

    print("\n" + "="*60)
    print("SPECTRUM AGENT ANALYSIS REPORT")
    print("="*60)
    print(f"Source          : {result.get('source')}")
    print(f"Health Score    : {result.get('network_health_score')}/100")
    print(f"Actions Required: {result.get('actions_required')}")
    print(f"\nSummary:\n  {result.get('summary')}")
    print(f"\nCritical Issues ({len(result.get('critical_issues', []))}):")
    for issue in result.get("critical_issues", []):
        print(f"  [{issue.get('severity','?').upper()}] {issue.get('issue')}")
    print(f"\nRecommendations ({len(result.get('recommendations', []))}):")
    for i, rec in enumerate(result.get("recommendations", []), 1):
        print(f"  {i}. {rec.get('action')}")
        print(f"     → {rec.get('expected_outcome')}")
