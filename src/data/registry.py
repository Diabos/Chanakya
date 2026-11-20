"""
CHANAKYA Dataset Registry

CHANAKYA maintains three datasets with deliberately different epistemic status.
The registry exists so that no dataset can be silently mistaken for another.

  CHANAKYA-SYN        Controlled / ablation benchmark.
                        Hand-authored playbook templates. Total experimental
                        control, zero external validity. Used for ablation studies
                        and as a stable regression suite. NOT evidence about real
                        adversaries.

  CHANAKYA-ATT&CK     ATT&CK-derived technique sequences.
                        Techniques that real analysts mapped to real, named
                        incidents, ordered by the ATT&CK kill-chain phase.
                        Membership is real (cited ATT&CK `uses` edges);
                        chronology is constructed. Primary temporal benchmark.

  CHANAKYA-DCF-SIM    Controlled defense-conditioned simulation.
                        Technique sequences paired with D3FEND-aligned defenses
                        using ATT&CK `mitigates` edges. Zero qualifying
                        REAL_OBSERVED records. Used to test whether
                        P(A_{t+1} | H_t, D) can be learned in a controlled setting.

Every dataset declares its role, its provenance class distribution, and whether
it may be cited as real-world evidence. Downstream code reads these flags rather
than hard-coding names.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import PROJECT_ROOT
from src.data.provenance import ProvenanceAudit, audit_provenance

__all__ = [
    "DatasetRole",
    "DatasetSpec",
    "DATASETS",
    "get_dataset",
    "load_dataset",
    "dataset_hash",
]


class DatasetRole:
    CONTROLLED_ABLATION = "controlled_ablation_benchmark"
    ATTCK_EVIDENCE_FORECASTING = "attck_evidence_forecasting_benchmark"
    DEFENSE_CONDITIONED_SIMULATION = "defense_conditioned_simulation_benchmark"
    PUBLIC_INCIDENT_RECONSTRUCTION_EVALUATION = "public_incident_reconstruction_evaluation"

    ALL = (
        CONTROLLED_ABLATION,
        ATTCK_EVIDENCE_FORECASTING,
        DEFENSE_CONDITIONED_SIMULATION,
        PUBLIC_INCIDENT_RECONSTRUCTION_EVALUATION,
    )


@dataclass
class DatasetSpec:
    """Static declaration of a dataset's identity and epistemic status."""

    key: str
    display_name: str
    role: str
    path: Path
    provenance_class: str
    real_world_evidence: bool
    scientific_framing: str
    description: str
    permitted_uses: List[str] = field(default_factory=list)
    prohibited_uses: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "role": self.role,
            "path": str(self.path),
            "provenance_class": self.provenance_class,
            "may_be_cited_as_real_world_evidence": self.real_world_evidence,
            "scientific_framing": self.scientific_framing,
            "description": self.description,
            "permitted_uses": list(self.permitted_uses),
            "prohibited_uses": list(self.prohibited_uses),
        }


_DATA = PROJECT_ROOT / "data"

DATASETS: Dict[str, DatasetSpec] = {
    "CHANAKYA-CYOTE-EVAL": DatasetSpec(
        key="CHANAKYA-CYOTE-EVAL",
        display_name="CHANAKYA-CYOTE Public Incident Reconstruction Evaluation",
        role=DatasetRole.PUBLIC_INCIDENT_RECONSTRUCTION_EVALUATION,
        path=_DATA / "cyote_insights_eval.json",
        provenance_class="PUBLIC_INCIDENT_RECONSTRUCTION",
        real_world_evidence=False,
        scientific_framing=(
            "Public incident reconstruction evaluation. CyOTE source records are "
            "published reconstructions and timing evidence, not raw telemetry."
        ),
        description=(
            "Converted CyOTE Insights case-study timing records filtered to the "
            "175-technique enterprise forecasting vocabulary. Kept separate from "
            "all synthetic and training corpora."
        ),
        permitted_uses=[
            "External or qualitative evaluation of supported technique sequences",
            "Testing ordering and provenance handling",
        ],
        prohibited_uses=[
            "Training or mixing with synthetic training data by default",
            "Claiming raw telemetry, sentence-level extraction, or REAL_OBSERVED status",
            "Presenting unsupported or unmapped CyOTE techniques as enterprise IDs",
        ],
    ),
    "CHANAKYA-SYN": DatasetSpec(
        key="CHANAKYA-SYN",
        display_name="CHANAKYA-SYN (Controlled Synthetic Benchmark)",
        role=DatasetRole.CONTROLLED_ABLATION,
        path=_DATA / "chanakya_dcf_8318.json",
        provenance_class="SYNTHETIC_COUNTERFACTUAL",
        real_world_evidence=False,
        scientific_framing=(
            "Controlled / ablation benchmark. Sequences are generated from "
            "hand-authored threat-playbook templates with real CTI references "
            "attached as provenance metadata only."
        ),
        description=(
            "8,318 transition records across 10 authored playbooks. Provides full "
            "experimental control for ablations and regression testing. The "
            "attached report identifiers are metadata labels, NOT extracted from "
            "real incidents, so no sequence here corresponds to a real attack."
        ),
        permitted_uses=[
            "Ablation studies (removing DRF, calibration, conformal head)",
            "Deterministic regression suite",
            "Sanity-checking engineering changes",
        ],
        prohibited_uses=[
            "Citing accuracy on this dataset as real-world forecasting performance",
            "Claiming external validity or generalization to real adversaries",
        ],
    ),
    "CHANAKYA-ATT&CK": DatasetSpec(
        key="CHANAKYA-ATT&CK",
        display_name="CHANAKYA-ATT&CK (ATT&CK-Derived Technique Sequences)",
        role=DatasetRole.ATTCK_EVIDENCE_FORECASTING,
        path=_DATA / "chanakya_cti.json",
        provenance_class="CONTROLLED_SIMULATION",
        real_world_evidence=False,
        scientific_framing=(
            "ATT&CK-derived technique sequences. Membership is backed by real, "
            "cited ATT&CK `uses` edges; the ordering within each window is "
            "analyst-constructed (kill-chain phase sort), because ATT&CK records "
            "no event chronology."
        ),
        description=(
            "4,171 sequences across 200 actors, evidence years 2017–2026. Each "
            "record carries real report URLs, actor labels, and citation dates. "
            "Provenance: membership REAL_OBSERVED, ordering ANALYST_CONSTRUCTED."
        ),
        permitted_uses=[
            "Primary temporal forecasting benchmark",
            "Temporal-holdout evaluation",
            "Baselines comparison",
        ],
        prohibited_uses=[
            "Claiming observed intrusion chronology (ordering is constructed)",
            "Claiming sentence-level event extraction from prose (not performed)",
        ],
    ),
    "CHANAKYA-DCF-SIM": DatasetSpec(
        key="CHANAKYA-DCF-SIM",
        display_name="CHANAKYA-DCF-SIM (Controlled Defense-Conditioned Simulation)",
        role=DatasetRole.DEFENSE_CONDITIONED_SIMULATION,
        path=_DATA / "chanakya_dcf_sim.json",
        provenance_class="CONTROLLED_SIMULATION",
        real_world_evidence=False,
        scientific_framing=(
            "Controlled defense-conditioned simulation. Built from ATT&CK "
            "technique usage and real ATT&CK `mitigates` edges, paired with "
            "D3FEND-aligned defenses. Zero qualifying REAL_OBSERVED records."
        ),
        description=(
            "9,883 records pairing techniques with documented mitigations. All "
            "records are CONTROLLED_SIMULATION; no public source links a "
            "timestamped defender action to later attacker behaviour."
        ),
        permitted_uses=[
            "Testing whether defense conditioning is learnable in controlled setting",
            "Per-provenance-class ablation of the defense conditioning term",
        ],
        prohibited_uses=[
            "Claiming real defense-intervention outcomes (none exist)",
            "Filing a model counterfactual under REAL_OBSERVED (rejected at write time)",
        ],
    ),
}


def get_dataset(key: str) -> DatasetSpec:
    if key not in DATASETS:
        raise KeyError(f"Unknown dataset {key!r}; known: {sorted(DATASETS)}")
    return DATASETS[key]


def dataset_hash(path: Path) -> str:
    """SHA-256 (truncated) of a dataset file, for provenance pinning."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_dataset(key: str) -> List[Dict[str, Any]]:
    """Load a registered dataset's records."""
    spec = get_dataset(key)
    if not spec.path.exists():
        raise FileNotFoundError(
            f"{spec.display_name} not found at {spec.path}. "
            "Run `python -m src.cti.build_dataset` (CTI) or "
            "`python -m src.forecasting.train` (SYN) first."
        )
    with open(spec.path, "r", encoding="utf-8") as f:
        return json.load(f)


def describe_all() -> Dict[str, Any]:
    """Registry snapshot for manifests and documentation generation."""
    out: Dict[str, Any] = {}
    for key, spec in DATASETS.items():
        entry = spec.to_dict()
        entry["exists"] = spec.path.exists()
        if spec.path.exists():
            entry["sha256"] = dataset_hash(spec.path)
            entry["size_bytes"] = spec.path.stat().st_size
        out[key] = entry
    return out
