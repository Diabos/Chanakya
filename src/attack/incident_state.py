"""
CHANAKYA Incident State Management

The incident state is a structured representation of the security incident,
maintained independently of the conversation transcript.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict
from copy import deepcopy


@dataclass
class Observation:
    """A single analyst observation mapped to ATT&CK."""
    observation_id: str
    raw_text: str
    technique_ids: List[str]
    technique_names: List[str]
    confidence: str  # "high", "medium", "low"
    verified: bool
    timestamp: str
    source: str  # "analyst_input", "llm_extraction"

    @staticmethod
    def create(
        raw_text: str,
        technique_ids: List[str],
        technique_names: List[str],
        confidence: str = "medium",
        verified: bool = False,
        source: str = "llm_extraction",
    ) -> "Observation":
        return Observation(
            observation_id=str(uuid.uuid4())[:8],
            raw_text=raw_text,
            technique_ids=technique_ids,
            technique_names=technique_names,
            confidence=confidence,
            verified=verified,
            timestamp=datetime.now(timezone.utc).isoformat(),
            source=source,
        )


@dataclass
class ForecastRecord:
    """A single forecast result stored in the incident state."""
    forecast_id: str
    timestamp: str
    input_techniques: List[str]
    predictions: List[Dict[str, Any]]  # [{technique_id, name, probability, rank}]
    confidence: str
    support: str
    is_counterfactual: bool
    defense_applied: Optional[str]
    defense_name: Optional[str]

    @staticmethod
    def create(
        input_techniques: List[str],
        predictions: List[Dict[str, Any]],
        confidence: str,
        support: str,
        is_counterfactual: bool = False,
        defense_applied: Optional[str] = None,
        defense_name: Optional[str] = None,
    ) -> "ForecastRecord":
        return ForecastRecord(
            forecast_id=str(uuid.uuid4())[:8],
            timestamp=datetime.now(timezone.utc).isoformat(),
            input_techniques=input_techniques,
            predictions=predictions,
            confidence=confidence,
            support=support,
            is_counterfactual=is_counterfactual,
            defense_applied=defense_applied,
            defense_name=defense_name,
        )


@dataclass
class DefenseRecord:
    """A record of a defense action applied/simulated."""
    defense_id: str
    defense_name: str
    timestamp: str
    simulated: bool  # True = what-if simulation, False = actually applied
    baseline_forecast_id: Optional[str]
    counterfactual_forecast_id: Optional[str]
    probability_shifts: Dict[str, float]  # technique_id -> shift


@dataclass
class IncidentState:
    """
    The structured incident state — maintained independently of chat transcript.

    This is the core data model that tracks the security incident's state
    across the conversation. It stores observations, techniques, forecasts,
    and defense actions.

    Key design:
    - observed_events: chronological sequence WITH repetitions (for forecasting)
    - unique_techniques: deduplicated set (for summaries/catalog display)
    - defense_simulations: what-if counterfactuals (never alter active state)
    - defenses_applied: actually executed defenses (empty in this prototype)
    """
    incident_id: str = ""
    created_at: str = ""
    updated_at: str = ""
    observations: List[Observation] = field(default_factory=list)
    # Chronological sequence WITH repetitions — used for forecasting
    observed_events: List[str] = field(default_factory=list)
    # Deduplicated set — used for summaries/display
    unique_techniques: List[str] = field(default_factory=list)
    technique_names: Dict[str, str] = field(default_factory=dict)
    # Timestamped security signals are tracked separately from ATT&CK mappings.
    security_events: List[Dict[str, str]] = field(default_factory=list)
    assets: List[str] = field(default_factory=list)
    timeline: List[Dict[str, str]] = field(default_factory=list)
    current_stage: str = ""
    context: Dict[str, Any] = field(default_factory=dict)
    # What-if simulations (never alter active incident state)
    defense_simulations: List[DefenseRecord] = field(default_factory=list)
    # Actually executed defenses (empty in prototype)
    defenses_applied: List[DefenseRecord] = field(default_factory=list)
    forecasts: List[ForecastRecord] = field(default_factory=list)
    uncertainty: Dict[str, Any] = field(default_factory=dict)
    provenance: List[Dict[str, str]] = field(default_factory=list)

    def __post_init__(self):
        if not self.incident_id:
            self.incident_id = str(uuid.uuid4())[:12]
        now = datetime.now(timezone.utc).isoformat()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now

    @staticmethod
    def new() -> "IncidentState":
        """Create a new empty incident state."""
        return IncidentState()

    @property
    def observed_techniques(self) -> List[str]:
        """Return unique observed techniques."""
        return list(self.unique_techniques)

    @property
    def attack_stage(self) -> str:
        """Return or set attack stage."""
        return self.current_stage or "Unknown"

    @attack_stage.setter
    def attack_stage(self, stage: str):
        self.current_stage = stage

    def add_observation(
        self,
        obs: Optional[Observation] = None,
        raw_text: Optional[str] = None,
        technique_ids: Optional[List[str]] = None,
        technique_names: Optional[List[str]] = None,
        confidence: str = "medium",
        verified: bool = False,
        source: str = "llm_extraction",
    ) -> Observation:
        """Add an observation and update technique lists."""
        if obs is None:
            obs = Observation.create(
                raw_text=raw_text or "",
                technique_ids=technique_ids or [],
                technique_names=technique_names or [],
                confidence=confidence,
                verified=verified,
                source=source,
            )
        self.observations.append(obs)
        for i, tid in enumerate(obs.technique_ids):
            # Always append to chronological sequence (with repetitions)
            self.observed_events.append(tid)
            # Track unique techniques for display/summaries
            if tid not in self.unique_techniques:
                self.unique_techniques.append(tid)
            if i < len(obs.technique_names):
                self.technique_names[tid] = obs.technique_names[i]
        self._update_stage()
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return obs

    def add_forecast(
        self,
        forecast: Optional[ForecastRecord] = None,
        input_techniques: Optional[List[str]] = None,
        predictions: Optional[List[Dict[str, Any]]] = None,
        confidence: str = "MEDIUM",
        support: str = "MODERATE",
        is_counterfactual: bool = False,
        defense_applied: Optional[str] = None,
        defense_name: Optional[str] = None,
    ) -> ForecastRecord:
        """Add a forecast record."""
        if forecast is None:
            forecast = ForecastRecord.create(
                input_techniques=input_techniques or [],
                predictions=predictions or [],
                confidence=confidence,
                support=support,
                is_counterfactual=is_counterfactual,
                defense_applied=defense_applied,
                defense_name=defense_name,
            )
        self.forecasts.append(forecast)
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return forecast

    def add_security_events(self, events: List[Dict[str, str]]) -> None:
        """Append directly observed security signals without mapping them to ATT&CK."""
        self.security_events.extend(events)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def add_defense_action(
        self,
        defense_id: str,
        defense_name: str,
        simulated: bool = True,
        baseline_forecast_id: Optional[str] = None,
        counterfactual_forecast_id: Optional[str] = None,
        probability_shifts: Optional[Dict[str, float]] = None,
    ) -> DefenseRecord:
        """Add a defense record."""
        record = DefenseRecord(
            defense_id=defense_id,
            defense_name=defense_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            simulated=simulated,
            baseline_forecast_id=baseline_forecast_id,
            counterfactual_forecast_id=counterfactual_forecast_id,
            probability_shifts=probability_shifts or {},
        )
        if simulated:
            self.defense_simulations.append(record)
        else:
            self.defenses_applied.append(record)
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return record

    def add_defense(self, record: DefenseRecord):
        """Add a defense action record."""
        self.defenses_applied.append(record)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def get_status_summary(self) -> Dict[str, Any]:
        """Return structured dictionary summary of incident."""
        return {
            "incident_id": self.incident_id,
            "status": "active" if self.unique_techniques else "new",
            "attack_stage": self.current_stage or "Unknown",
            "observed_techniques": self.unique_techniques,
            "observed_techniques_count": len(self.unique_techniques),
            "observed_events_count": len(self.observed_events),
            "security_events_count": len(self.security_events),
            "defense_simulations": [d.defense_name for d in self.defense_simulations],
            "defenses_applied": [d.defense_name for d in self.defenses_applied],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def reset(self):
        """Reset incident state."""
        now = datetime.now(timezone.utc).isoformat()
        self.incident_id = str(uuid.uuid4())[:12]
        self.created_at = now
        self.updated_at = now
        self.observations.clear()
        self.observed_events.clear()
        self.unique_techniques.clear()
        self.technique_names.clear()
        self.security_events.clear()
        self.assets.clear()
        self.timeline.clear()
        self.current_stage = ""
        self.defense_simulations.clear()
        self.defenses_applied.clear()
        self.forecasts.clear()

    def generate_brief(self) -> str:
        """Generate an analyst-readable incident brief."""
        lines = [
            "=" * 60,
            f"CHANAKYA INCIDENT BRIEF — ID: {self.incident_id}",
            "=" * 60,
            f"Incident Timestamp: {self.created_at[:19]}",
            f"Current Attacker Stage: {self.current_stage or 'Unknown'}",
            f"Total Observed Techniques (unique): {len(self.unique_techniques)}",
            f"Total Observed Events (with repetitions): {len(self.observed_events)}",
            "",
            "OBSERVED ADVERSARY BEHAVIORS (MITRE ATT&CK):",
        ]
        if self.unique_techniques:
            for tid in self.unique_techniques:
                name = self.technique_names.get(tid, "Unknown")
                lines.append(f"  • {tid:<8} {name}")
        else:
            lines.append("  (No confirmed techniques recorded)")

        latest_fc = self.get_latest_forecast(counterfactual=False)
        lines.append("")
        lines.append("LATEST PROBABILISTIC ADVERSARY FORECAST:")
        if latest_fc and latest_fc.predictions:
            lines.append(f"Confidence: {latest_fc.confidence} | Historical Support: {latest_fc.support}")
            for p in latest_fc.predictions[:5]:
                prob_pct = int(round(p.get("probability", 0) * 100))
                lines.append(f"  • {p.get('technique_id', ''):<8} {p.get('technique_name', ''):<28} {prob_pct:>2}% [{p.get('tactic', '')}]")
        else:
            lines.append("  (No forecast recorded)")

        lines.append("")
        lines.append("DEFENSIVE INTERVENTIONS & COUNTERFACTUAL STATUS:")
        if self.defense_simulations:
            lines.append("  What-if Simulations:")
            for d in self.defense_simulations:
                lines.append(f"    • {d.defense_name} ({d.defense_id}) [SIMULATED]")
        if self.defenses_applied:
            lines.append("  Applied Defenses:")
            for d in self.defenses_applied:
                lines.append(f"    • {d.defense_name} ({d.defense_id}) [APPLIED]")
        if not self.defense_simulations and not self.defenses_applied:
            lines.append("  (No defenses simulated or applied)")

        lines.append("")
        lines.append("ANALYST RECOMMENDATION:")
        lines.append("  Review the highest-ranked predicted techniques. Run '/counterfactual <defense>'")
        lines.append("  to model defense suppression effects before executing remediation.")
        lines.append("=" * 60)
        return "\n".join(lines)

    def add_timeline_event(self, event: str, event_type: str = "observation"):
        """Add an event to the timeline."""
        self.timeline.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "type": event_type,
        })

    def _update_stage(self):
        """Infer the current attack stage from observed techniques."""
        # Simple heuristic: use the highest-order tactic observed
        # This would be improved with the ATT&CK knowledge
        tactic_order = {
            "reconnaissance": 1, "resource-development": 2,
            "initial-access": 3, "execution": 4,
            "persistence": 5, "privilege-escalation": 6,
            "defense-evasion": 7, "credential-access": 8,
            "discovery": 9, "lateral-movement": 10,
            "collection": 11, "command-and-control": 12,
            "exfiltration": 13, "impact": 14,
        }
        # We set this from outside when we have ATT&CK knowledge
        pass

    def set_stage(self, stage: str):
        """Set the current attack stage name."""
        self.current_stage = stage
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def get_technique_sequence(self) -> List[str]:
        """Return the ordered list of observed techniques (with repetitions)."""
        return list(self.observed_events)

    def get_latest_forecast(self, counterfactual: bool = False) -> Optional[ForecastRecord]:
        """Get the most recent forecast (baseline or counterfactual)."""
        for f in reversed(self.forecasts):
            if f.is_counterfactual == counterfactual:
                return f
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        data = {
            "incident_id": self.incident_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "observations": [asdict(o) for o in self.observations],
            "observed_events": self.observed_events,
            "unique_techniques": self.unique_techniques,
            "technique_names": self.technique_names,
            "security_events": self.security_events,
            "assets": self.assets,
            "timeline": self.timeline,
            "current_stage": self.current_stage,
            "context": self.context,
            "defense_simulations": [asdict(d) for d in self.defense_simulations],
            "defenses_applied": [asdict(d) for d in self.defenses_applied],
            "forecasts": [asdict(f) for f in self.forecasts],
            "uncertainty": self.uncertainty,
            "provenance": self.provenance,
        }
        return data

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, filepath: str):
        """Save incident state to file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @staticmethod
    def load(filepath: str) -> "IncidentState":
        """Load incident state from file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        state = IncidentState(
            incident_id=data["incident_id"],
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            observed_events=data.get("observed_events", []),
            unique_techniques=data.get("unique_techniques", []),
            technique_names=data.get("technique_names", {}),
            security_events=data.get("security_events", []),
            assets=data.get("assets", []),
            timeline=data.get("timeline", []),
            current_stage=data.get("current_stage", ""),
            context=data.get("context", {}),
            uncertainty=data.get("uncertainty", {}),
            provenance=data.get("provenance", []),
        )

        # Restore observations
        for odata in data.get("observations", []):
            state.observations.append(Observation(**odata))

        # Restore forecasts
        for fdata in data.get("forecasts", []):
            state.forecasts.append(ForecastRecord(**fdata))

        # Restore defense simulations
        for ddata in data.get("defense_simulations", []):
            state.defense_simulations.append(DefenseRecord(**ddata))

        # Restore applied defenses
        for ddata in data.get("defenses_applied", []):
            state.defenses_applied.append(DefenseRecord(**ddata))

        return state

    def summary(self) -> str:
        """Human-readable summary of the incident state."""
        lines = [
            f"Incident ID: {self.incident_id}",
            f"Created: {self.created_at}",
            f"Current Stage: {self.current_stage or 'Unknown'}",
            f"Observations: {len(self.observations)}",
            f"Unique Techniques Observed: {len(self.unique_techniques)}",
            f"Total Events (with repetitions): {len(self.observed_events)}",
        ]
        if self.unique_techniques:
            for tid in self.unique_techniques:
                name = self.technique_names.get(tid, "Unknown")
                lines.append(f"  • {tid} — {name}")
        lines.append(f"Forecasts: {len(self.forecasts)}")
        lines.append(f"Defense Simulations: {len(self.defense_simulations)}")
        lines.append(f"Defenses Applied: {len(self.defenses_applied)}")
        return "\n".join(lines)
