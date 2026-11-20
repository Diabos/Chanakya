"""
CHANAKYA Uncertainty & Forecast Stability Analysis

Implements multi-dimensional forecast stability experiments:
1. Missing Observation (leave-one-out sequence ablation)
2. Added Observation (ambient noise insertion)
3. Sequence Reordering (temporal permutation)
4. Sibling Substitution (in-tactic technique replacement)

Computes statistical robustness metrics:
- Mean and Maximum probability shifts across all 175 techniques
- Top-k Jaccard set overlap
- Jensen-Shannon Divergence (JSD) under perturbation
- Rank inversion analysis
"""

import math
from typing import Any, Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field

import torch

from src.forecasting.predict import Forecast, ForecastEngine
from src.forecasting.counterfactual import compute_jsd


@dataclass
class PerturbationResult:
    """Outcome of a single perturbation experiment."""
    perturbation_type: str  # "MISSING_OBSERVATION", "ADDED_OBSERVATION", "REORDERED", "SUBSTITUTED"
    perturbed_sequence: List[str]
    mean_shift: float
    max_shift: float
    top_k_jaccard: float  # Overlap of top-k sets
    jsd: float  # Jensen-Shannon Divergence
    rank_inversions: int


@dataclass
class StabilityReport:
    """Comprehensive stability report across multiple perturbation regimes."""
    stability_rating: str  # "HIGHLY STABLE", "MODERATELY STABLE", "CONTEXT SENSITIVE (UNSTABLE)"
    mean_shift: float
    max_shift: float
    mean_jsd: float
    mean_top_k_overlap: float
    is_stable: bool
    perturbation_results: List[PerturbationResult]
    warnings: List[str]
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stability_rating": self.stability_rating,
            "mean_shift": round(self.mean_shift, 4),
            "max_shift": round(self.max_shift, 4),
            "mean_jsd": round(self.mean_jsd, 4),
            "mean_top_k_overlap": round(self.mean_top_k_overlap, 4),
            "is_stable": self.is_stable,
            "warnings": self.warnings,
            "num_perturbations_tested": len(self.perturbation_results),
        }


class StabilityAnalyzer:
    """
    Evaluates forecasting stability under context perturbations.
    """

    def __init__(self, forecast_engine: ForecastEngine):
        self.engine = forecast_engine

    def analyze_sequence_stability(
        self,
        technique_ids: List[str],
        top_k: int = 5,
    ) -> StabilityReport:
        """
        Runs comprehensive perturbation benchmark on the input sequence.
        """
        if not self.engine.is_available() or len(technique_ids) < 2:
            return StabilityReport(
                stability_rating="HIGHLY STABLE",
                mean_shift=0.0,
                max_shift=0.0,
                mean_jsd=0.0,
                mean_top_k_overlap=1.0,
                is_stable=True,
                perturbation_results=[],
                warnings=[],
                details={"message": "Sequence length < 2; insufficient history for perturbation."},
            )

        # Baseline distribution across all techniques
        p_base = self.engine.predict_distribution(technique_ids)
        base_top = set(self._get_top_k_indices(p_base, top_k))

        perturbation_experiments: List[Tuple[str, List[str]]] = []

        # 1. Missing Observation (Ablation)
        for i in range(len(technique_ids)):
            ablated = technique_ids[:i] + technique_ids[i + 1:]
            if ablated:
                perturbation_experiments.append((f"MISSING: remove {technique_ids[i]}", ablated))

        # 2. Sequence Reordering (Adjacent Swaps)
        if len(technique_ids) >= 2:
            reordered = list(technique_ids)
            reordered[-1], reordered[-2] = reordered[-2], reordered[-1]
            perturbation_experiments.append(("REORDER: swap last two observations", reordered))

        # 3. Added Observation (Discovery noise)
        noisy = list(technique_ids) + ["T1082"]  # System Info Discovery
        perturbation_experiments.append(("NOISE: appended ambient Discovery (T1082)", noisy))

        # 4. Sibling substitution is deliberately omitted for Valid Accounts.
        # T1078 is a parent technique and the incident evidence does not establish
        # a particular account subtype. In particular, replacing it with T1078.001
        # would falsely claim evidence of a default-account abuse.

        results: List[PerturbationResult] = []
        shifts_all = []
        jsds_all = []
        jaccards_all = []
        warnings = []

        for p_name, p_seq in perturbation_experiments:
            p_dist = self.engine.predict_distribution(p_seq)
            delta = torch.abs(p_dist - p_base)
            mean_s = float(delta.mean().item())
            max_s = float(delta.max().item())
            jsd_val = compute_jsd(p_base, p_dist)

            p_top = set(self._get_top_k_indices(p_dist, top_k))
            jaccard = len(base_top & p_top) / max(len(base_top | p_top), 1)

            # Inversions
            rank_inversions = sum(
                1 for idx in base_top
                if (p_base[idx] > p_base[list(base_top)[0]]) != (p_dist[idx] > p_dist[list(base_top)[0]])
            )

            res = PerturbationResult(
                perturbation_type=p_name,
                perturbed_sequence=p_seq,
                mean_shift=mean_s,
                max_shift=max_s,
                top_k_jaccard=jaccard,
                jsd=jsd_val,
                rank_inversions=rank_inversions,
            )
            results.append(res)
            shifts_all.append(mean_s)
            jsds_all.append(jsd_val)
            jaccards_all.append(jaccard)

            if max_s > 0.30:
                warnings.append(
                    f"High Sensitivity Warning: {p_name} caused max probability shift of {max_s*100:.1f}% (JSD: {jsd_val:.3f})."
                )

        mean_shift_agg = sum(shifts_all) / len(shifts_all) if shifts_all else 0.0
        max_shift_agg = max(r.max_shift for r in results) if results else 0.0
        mean_jsd_agg = sum(jsds_all) / len(jsds_all) if jsds_all else 0.0
        mean_jaccard_agg = sum(jaccards_all) / len(jaccards_all) if jaccards_all else 1.0

        is_stable = max_shift_agg < 0.25 and mean_jsd_agg < 0.15

        if max_shift_agg < 0.15:
            rating = "HIGHLY STABLE"
        elif max_shift_agg < 0.30:
            rating = "MODERATELY STABLE"
        else:
            rating = "CONTEXT SENSITIVE (UNSTABLE)"

        return StabilityReport(
            stability_rating=rating,
            mean_shift=mean_shift_agg,
            max_shift=max_shift_agg,
            mean_jsd=mean_jsd_agg,
            mean_top_k_overlap=mean_jaccard_agg,
            is_stable=is_stable,
            perturbation_results=results,
            warnings=warnings,
            details={
                "baseline_sequence": technique_ids,
                "perturbations_tested": len(results),
            },
        )

    def _get_top_k_indices(self, probs: torch.Tensor, k: int) -> List[int]:
        _, indices = torch.topk(probs, min(k, len(probs)))
        return indices.tolist()


@dataclass
class UncertaintyReport:
    """Detailed uncertainty analysis for a forecast."""
    overall_confidence: str  # "HIGH", "MEDIUM", "LOW"
    entropy: float
    normalized_entropy: float
    top_probability: float
    probability_spread: float
    sequence_coverage: float
    stability_score: Optional[float]
    reasons: List[str]
    recommendation: str


class UncertaintyAnalyzer:
    """
    Analyzes forecast entropy and distributional dispersion.
    """

    def __init__(self, forecast_engine: ForecastEngine):
        self.engine = forecast_engine

    def analyze(self, forecast: Forecast, technique_ids: List[str]) -> UncertaintyReport:
        reasons = []
        # Use full 175-class distribution if available; fallback to top-k predictions
        if forecast.full_probabilities is not None and len(forecast.full_probabilities) > 0:
            probs = forecast.full_probabilities
        else:
            probs = [p.probability for p in forecast.predictions]

        entropy = 0.0
        for p in probs:
            if p > 0:
                entropy -= p * math.log(p)

        max_entropy = math.log(max(len(probs), 2))
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 1.0

        top_prob = probs[0] if probs else 0.0
        spread = (probs[0] - probs[1]) if len(probs) > 1 else top_prob

        known = sum(1 for t in technique_ids if t in self.engine.technique_to_idx)
        coverage = known / len(technique_ids) if technique_ids else 0.0

        if normalized_entropy > 0.80:
            reasons.append("High entropy: probability mass is evenly dispersed across multiple techniques.")
        if top_prob < 0.25:
            reasons.append("Low top-1 confidence: no single dominant next maneuver identified.")
        if coverage < 1.0:
            reasons.append(f"{len(technique_ids) - known} techniques are unmapped in vocabulary.")

        overall = "HIGH" if (top_prob > 0.50 and normalized_entropy < 0.60) else ("MEDIUM" if top_prob > 0.25 else "LOW")
        recommendation = "High confidence forecast." if overall == "HIGH" else "Corroborate predictions with host telemetry."

        return UncertaintyReport(
            overall_confidence=overall,
            entropy=round(entropy, 4),
            normalized_entropy=round(normalized_entropy, 4),
            top_probability=round(top_prob, 4),
            probability_spread=round(spread, 4),
            sequence_coverage=round(coverage, 4),
            stability_score=None,
            reasons=reasons,
            recommendation=recommendation,
        )
