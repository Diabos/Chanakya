"""
Conformal prediction sets at inference time.

`conformal.py` measures coverage during an experiment. This module applies an
*already calibrated* model to a live forecast.

The distinction matters and is easy to get wrong. Recomputing the calibration
quantile from whatever data is at hand turns a distribution-free coverage
guarantee into a descriptive statistic with no guarantee attached. So the
calibration scores are fitted once, offline, on a held-out calibration split,
serialized, and only ever read here.

If no calibration artifact is available the caller is told so explicitly rather
than being handed a set size that looks rigorous but is not.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

__all__ = [
    "CalibratedConformalSet",
    "build_calibration_artifact",
    "quantify_forecast_uncertainty",
    "DEFAULT_CALIBRATION_PATH",
]

DEFAULT_CALIBRATION_PATH = PROJECT_ROOT / "models" / "conformal_calibration.json"


def _aps_scores(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Adaptive Prediction Set nonconformity scores.

    For each row, the score is the cumulative probability mass up to and
    including the true class, so a small score means the true class was ranked
    confidently.
    """
    sorted_probs, order = probs.sort(dim=-1, descending=True)
    cumulative = sorted_probs.cumsum(dim=-1)
    # Rank (0-based) of the true class in the sorted ordering.
    rank = (order == targets.unsqueeze(-1)).float().argmax(dim=-1)
    return cumulative.gather(1, rank.unsqueeze(-1)).squeeze(-1)


@dataclass
class CalibratedConformalSet:
    """A conformal predictor fixed to a stored calibration sample."""

    scores: List[float]
    num_techniques: int
    dataset: str = ""
    split: str = "calibration"
    alpha: float = 0.1
    metadata: Dict[str, Any] = field(default_factory=dict)

    _sorted_scores: List[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._sorted_scores = sorted(float(s) for s in self.scores)

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: Optional[Path] = None) -> "CalibratedConformalSet":
        p = Path(path) if path else DEFAULT_CALIBRATION_PATH
        with open(p, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls(
            scores=payload["calibration_scores"],
            num_techniques=int(payload["num_techniques"]),
            dataset=payload.get("dataset", ""),
            split=payload.get("split", "calibration"),
            alpha=float(payload.get("alpha", 0.1)),
            metadata=payload.get("metadata", {}),
        )

    def save(self, path: Optional[Path] = None) -> Path:
        p = Path(path) if path else DEFAULT_CALIBRATION_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": self.dataset,
            "split": self.split,
            "alpha": self.alpha,
            "num_techniques": self.num_techniques,
            "calibration_scores": self._sorted_scores,
            "metadata": self.metadata,
        }
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return p

    @staticmethod
    def available(path: Optional[Path] = None) -> bool:
        p = Path(path) if path else DEFAULT_CALIBRATION_PATH
        return p.is_file()

    # ------------------------------------------------------------------
    def quantile(self, coverage: float) -> float:
        """Finite-sample (1 - alpha) order statistic of the calibration scores."""
        if not self._sorted_scores:
            raise ValueError("no calibration scores stored")
        n = len(self._sorted_scores)
        # Split-conformal finite-sample correction: use the ceil((n+1)*coverage)-th
        # order statistic, clamped to the available range.
        k = min(n, max(1, int(-(-(n + 1) * coverage // 1))))
        return self._sorted_scores[k - 1]

    def prediction_set(
        self, probs: torch.Tensor, coverage: float
    ) -> Dict[str, Any]:
        """
        Build a prediction set for one probability vector.

        A class is included when the cumulative probability mass up to that
        class is within the calibrated quantile, which is the rule that makes the
        coverage guarantee hold.
        """
        if probs.dim() == 1:
            probs = probs.unsqueeze(0)
        q = self.quantile(coverage)
        sorted_probs, order = probs.sort(dim=-1, descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)
        include = cumulative <= q + 1e-12

        out = []
        for r in range(probs.size(0)):
            members = [int(i) for i in order[r][include[r]].tolist()]
            out.append({
                "indices": members,
                "size": len(members),
                "threshold": q,
                "top_probability": float(sorted_probs[r, 0]),
            })
        return {"quantile": q, "coverage": coverage, "rows": out}

    def describe(self, coverage: float = 0.9) -> Dict[str, Any]:
        q = self.quantile(coverage)
        n = len(self._sorted_scores)
        return {
            "num_calibration_samples": n,
            "requested_coverage": coverage,
            "quantile_threshold": round(q, 6),
            "calibration_dataset": self.dataset,
            "calibration_split": self.split,
            "guarantee": (
                "Under exchangeability between calibration and deployment data, "
                f"P(true technique in set) >= {coverage}."
            ),
        }


def build_calibration_artifact(
    probs: torch.Tensor,
    targets: torch.Tensor,
    dataset: str = "",
    split: str = "calibration",
    alpha: float = 0.1,
    metadata: Optional[Dict[str, Any]] = None,
    path: Optional[Path] = None,
) -> CalibratedConformalSet:
    """Fit calibration scores on a held-out split and persist them."""
    artifact = CalibratedConformalSet(
        scores=_aps_scores(probs, targets).tolist(),
        num_techniques=int(probs.size(-1)),
        dataset=dataset,
        split=split,
        alpha=alpha,
        metadata=metadata or {},
    )
    artifact.save(path)
    logger.info(
        "Wrote conformal calibration (%d samples) to %s", len(artifact.scores),
        path or DEFAULT_CALIBRATION_PATH,
    )
    return artifact


def quantify_forecast_uncertainty(
    engine,
    technique_ids: Sequence[str],
    target_coverage: float = 0.9,
    defense_id: Optional[int] = None,
    calibration_path: Optional[Path] = None,
    top_k: int = 8,
) -> Dict[str, Any]:
    """
    Live conformal analysis of the current incident forecast.

    Returns the prediction set, the retained mass, and an honest statement of
    whether a calibrated guarantee is available.
    """
    probs = engine.predict_distribution(technique_ids, defense_id=defense_id)

    i2t = engine.idx_to_technique
    attack = engine.attack
    entropy = float(-(probs * torch.log(probs + 1e-10)).sum())
    top_prob = float(probs.max())
    top_idx = int(probs.argmax())
    top_id = i2t.get(top_idx, f"T_UNK_{top_idx}")
    tech = attack.get_technique(top_id)

    response: Dict[str, Any] = {
        "input_techniques": list(technique_ids),
        "requested_coverage": target_coverage,
        "top_prediction": {
            "technique_id": top_id,
            "name": tech.name if tech else "Unknown",
            "tactic": attack.get_tactic_name(top_id) if tech else "Unknown",
            "probability": round(top_prob, 6),
        },
        "predictive_entropy_bits": round(entropy, 4),
        "conformal_calibration_available": False,
    }

    if not CalibratedConformalSet.available(calibration_path):
        response["warning"] = (
            "No conformal calibration artifact found, so no distribution-free "
            "coverage guarantee can be claimed for this forecast. Run the "
            "experiments pipeline to calibrate."
        )
        response["recommendation"] = (
            "Treat the top-1 prediction as one hypothesis; verify against telemetry "
            "before acting."
        )
        return response

    try:
        artifact = CalibratedConformalSet.load(calibration_path)
    except (OSError, KeyError, ValueError) as exc:
        response["warning"] = f"Calibration artifact unreadable ({exc}); no guarantee available."
        return response

    if artifact.num_techniques != int(probs.numel()):
        response["warning"] = (
            f"Calibration was fitted on {artifact.num_techniques} classes but the "
            f"model emits {int(probs.numel())}; sets are not comparable."
        )
        return response

    pset = artifact.prediction_set(probs, target_coverage)
    row = pset["rows"][0]
    members = row["indices"]

    named = []
    for i in members[:top_k]:
        tid = i2t.get(i, f"T_UNK_{i}")
        t = attack.get_technique(tid)
        named.append({
            "technique_id": tid,
            "name": t.name if t else "Unknown",
            "tactic": attack.get_tactic_name(tid) if t else "Unknown",
        })

    retained = float(probs[torch.tensor(members, dtype=torch.long)].sum()) if members else 0.0
    decisive = row["size"] <= 3

    response.update({
        "conformal_calibration_available": True,
        "prediction_set_size": row["size"],
        "retained_probability_mass": round(retained, 6),
        "calibration": artifact.describe(target_coverage),
        "prediction_set_preview": named,
        "assessment": (
            "DECISIVE: the calibrated set is small enough to act on."
            if decisive else
            f"AMBIGUOUS: {row['size']} candidates remain plausible at "
            f"{target_coverage:.0%} coverage. Collect more observations instead "
            "of committing to one technique."
        ),
    })
    return response