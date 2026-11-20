"""
CHANAKYA Explanation Faithfulness Analysis

The orchestrator's LLM writes explanations such as:

    "Credential Access is high because the adversary already holds valid
     credentials and has begun host discovery."

That sentence is fluent and may be entirely unconnected to the numbers the
specialist model actually produced. Nothing in the architecture prevents the LLM
from inventing a plausible causal story.

This module makes that testable. The procedure:

    1. Take the forecast the model actually produced for a target technique.
    2. Ablate one observed technique at a time from the input context.
    3. Recompute the forecast and record the change in the target's probability.
    4. Compare the LLM's *claimed* influencing factors against the model's
       measured sensitivity to the same factors.

A faithful explanation cites only factors the model is actually sensitive to. An
unfaithful explanation cites factors whose removal changes the forecast by less
than a declared tolerance.

This is an audit of the explanation layer, not of the forecast: a forecast may be
accurate and still be explained unfaithfully.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "ObservationSaliency",
    "FaithfulnessReport",
    "observation_ablation_saliency",
    "faithfulness_report",
]


@dataclass
class ObservationSaliency:
    """Measured influence of one observed technique on one predicted technique."""

    observed_technique: str
    target_technique: str
    probability_with: float
    probability_without: float
    absolute_change: float
    rank_with: int
    rank_without: int

    @property
    def relative_change(self) -> float:
        base = self.probability_with
        return (self.absolute_change / base) if base > 1e-12 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "observed_technique": self.observed_technique,
            "target_technique": self.target_technique,
            "probability_with_observation": round(self.probability_with, 6),
            "probability_without_observation": round(self.probability_without, 6),
            "absolute_change": round(self.absolute_change, 6),
            "relative_change": round(self.relative_change, 6),
            "rank_with_observation": self.rank_with,
            "rank_without_observation": self.rank_without,
            "rank_shift": self.rank_with - self.rank_without,
        }


@dataclass
class FaithfulnessReport:
    """Whether an explanation's claimed factors match model behaviour."""

    target_technique: str
    claimed_factors: List[str]
    saliencies: List[ObservationSaliency]
    unfaithful_factors: List[str]
    material_factors: List[str]
    faithfulness_score: float
    tolerance: float
    interpretation: str
    unmentioned_material_factors: List[str] = field(default_factory=list)
    unsupported_factors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_technique": self.target_technique,
            "claimed_factors": list(self.claimed_factors),
            "faithfulness_score": round(self.faithfulness_score, 4),
            "tolerance": self.tolerance,
            "unfaithful_claimed_factors": list(self.unfaithful_factors),
            "unsupported_factors": list(self.unsupported_factors),
            "material_factors": list(self.material_factors),
            "unmentioned_material_factors": list(self.unmentioned_material_factors),
            "interpretation": self.interpretation,
            "per_factor_saliency": [s.to_dict() for s in self.saliencies],
        }


def observation_ablation_saliency(
    engine,
    sequence: Sequence[str],
    target_technique: Optional[str] = None,
    defense_id: Optional[int] = None,
) -> Tuple[List[ObservationSaliency], float]:
    """
    Ablate each observed technique and measure the effect on the forecast.

    Returns (saliencies, target_probability_in_full_context).

    With `target_technique=None` the model's own top-1 prediction is used, so the
    analysis measures sensitivity to whatever the model actually decided matters.
    """
    if not engine.is_available():
        raise RuntimeError("forecast engine is not available")

    seq = list(sequence)
    full_probs = engine.predict_distribution(seq, defense_id=defense_id)

    if target_technique is None:
        target_id = engine.idx_to_technique.get(int(full_probs.argmax()), None)
    else:
        target_id = target_technique

    if target_id is None or target_id not in engine.technique_to_idx:
        return [], 0.0

    t_idx = engine.technique_to_idx[target_id]
    full_rank = int((full_probs > full_probs[t_idx]).sum()) + 1
    out: List[ObservationSaliency] = []

    for observed in seq:
        if observed not in engine.technique_to_idx:
            continue
        reduced = [t for t in seq if t != observed]
        # An empty context is not a meaningful ablation; keep the model honest by
        # skipping rather than scoring padding-only input.
        if not reduced:
            continue
        probs = engine.predict_distribution(reduced, defense_id=defense_id)
        p_with = float(full_probs[t_idx])
        p_without = float(probs[t_idx])
        out.append(ObservationSaliency(
            observed_technique=observed,
            target_technique=target_id,
            probability_with=p_with,
            probability_without=p_without,
            absolute_change=abs(p_with - p_without),
            rank_with=full_rank,
            rank_without=int((probs > probs[t_idx]).sum()) + 1,
        ))

    out.sort(key=lambda s: -s.absolute_change)
    return out, float(full_probs[t_idx])


def faithfulness_report(
    engine,
    sequence: Sequence[str],
    claimed_factors: Sequence[str],
    target_technique: Optional[str] = None,
    defense_id: Optional[int] = None,
    tolerance: float = 0.01,
) -> FaithfulnessReport:
    """
    Score an explanation against measured model sensitivity.

    `claimed_factors` are the ATT&CK IDs the explanation asserts as influential.

    A claimed factor is UNFAITHFUL if removing it moves the target technique's
    probability by less than `tolerance`; the model does not meaningfully depend
    on it. Conversely, a *material* factor the explanation never mentions is
    recorded too, since that is an omission rather than an invention.
    """
    saliencies, target_p = observation_ablation_saliency(
        engine, sequence, target_technique=target_technique, defense_id=defense_id
    )

    if not saliencies:
        return FaithfulnessReport(
            target_technique=target_technique or "unknown",
            claimed_factors=list(claimed_factors),
            saliencies=[],
            unfaithful_factors=list(claimed_factors),
            material_factors=[],
            faithfulness_score=0.0,
            tolerance=tolerance,
            interpretation="Could not ablate any observation; faithfulness undetermined.",
        )

    by_factor = {s.observed_technique: s for s in saliencies}
    claimed = [c for c in claimed_factors]
    matched = [c for c in claimed if c in by_factor]
    # A cited technique that never appeared cannot be measured, so it cannot be
    # supported. Treating silence as agreement would let a hallucinated factor
    # pass the audit.
    unsupported = [c for c in claimed if c not in by_factor]

    negligible = [c for c in matched if by_factor[c].absolute_change < tolerance]
    unfaithful = negligible + unsupported
    material = [s.observed_technique for s in saliencies if s.absolute_change >= tolerance]
    unmentioned = [m for m in material if m not in claimed]

    faithfulness = (
        1.0 - (len(unfaithful) / len(claimed)) if claimed else 0.0
    )

    if not claimed:
        interpretation = "No factors were claimed, so there is nothing to audit."
    elif unsupported and not matched:
        interpretation = (
            f"{len(unsupported)} cited factor(s) were never observed in this incident, "
            "so the explanation asserts a cause with no supporting evidence."
        )
    elif not unfaithful:
        interpretation = (
            "Every factor the explanation cited measurably influences the forecast. "
            "The explanation is faithful with respect to the cited factors."
        )
    else:
        interpretation = (
            f"{len(negligible)} of {len(matched)} cited factors have negligible "
            f"measured influence (< {tolerance} probability change)"
            + (f", and {len(unsupported)} were never observed" if unsupported else "")
            + ". The explanation asserts causes the model does not exhibit."
        )

    if unmentioned:
        interpretation += (
            f" The model is additionally sensitive to {len(unmentioned)} observed "
            "technique(s) the explanation did not mention."
        )

    return FaithfulnessReport(
        target_technique=saliencies[0].target_technique,
        claimed_factors=claimed,
        saliencies=saliencies,
        unfaithful_factors=unfaithful,
        material_factors=material,
        faithfulness_score=faithfulness,
        tolerance=tolerance,
        interpretation=interpretation,
        unmentioned_material_factors=unmentioned,
        unsupported_factors=unsupported,
    )
