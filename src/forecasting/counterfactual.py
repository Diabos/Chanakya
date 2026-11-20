"""
CHANAKYA Counterfactual Engine

Implements TRUE machine learning defense-conditioned adversary forecasting:
  Baseline:       P(T_next | state, defense=0)               <- ML Model forward pass
  Counterfactual: P(T_next | state, defense=defense_id)      <- ML Model conditioned forward pass

Computes the mathematically rigorous Defense Response Fingerprint (DRF) across
the COMPLETE 175-element technique probability distribution:
  - Conservation of probability mass: sum(Delta_P) == 0.0
    - Total Suppressed Probability Mass: sum_{Delta_P < 0} |Delta_P|
    - Total Redistributed Probability Mass: sum_{Delta_P > 0} Delta_P
  - Total Variation Distance (TVD)
  - Jensen-Shannon Divergence (JSD) & Relative Entropy
  - Top displaced adversary techniques (displacement effect)
"""

import math
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from src.forecasting.predict import Forecast, ForecastEngine, ForecastResult
from src.knowledge.d3fend import Defense, DefenseKnowledge
from src.knowledge.attack import AttackKnowledge


@dataclass
class ProbabilityShift:
    """A probability shift for a single technique."""
    technique_id: str
    technique_name: str
    tactic: str
    baseline_probability: float
    counterfactual_probability: float
    shift: float  # counterfactual - baseline
    direction: str  # "DECREASED", "INCREASED", "UNCHANGED"
    rank_before: int
    rank_after: int


@dataclass
class DefenseResponseFingerprint:
    """
    The Defense Response Fingerprint (DRF) — a CHANAKYA research contribution.

    Calculated over the entire 175-technique distribution:
    - Conservation of probability: total_decrease == total_increase
    - Information-theoretic divergence (Jensen-Shannon Divergence)
    """
    defense_id: str
    defense_name: str
    shifts: List[ProbabilityShift]  # All shifts sorted by magnitude
    top_suppressed: List[ProbabilityShift]  # Top suppressed techniques
    top_displaced: List[ProbabilityShift]  # Top displaced techniques
    total_decrease: float  # Sum of negative shifts (suppression mass)
    total_increase: float  # Sum of positive shifts (redistribution mass)
    net_probability_sum: float  # sum(Delta P) == 0.0 (mathematical conservation)
    total_variation_distance: float  # 0.5 * sum |Delta P|
    jensen_shannon_divergence: float  # JSD in [0, 1]
    effectiveness_score: float  # Internal distribution-shift statistic; not empirical effectiveness

    @property
    def net_effect(self) -> float:
        """Alias for net_probability_sum ensuring conservation of probability."""
        return self.net_probability_sum

    def to_dict(self) -> Dict[str, Any]:
        return {
            "defense_id": self.defense_id,
            "defense_name": self.defense_name,
            "total_suppressed_mass": round(self.total_decrease, 4),
            "total_redistributed_probability_mass": round(self.total_increase, 4),
            "net_probability_sum": round(self.net_probability_sum, 6),
            "total_variation_distance": round(self.total_variation_distance, 4),
            "jensen_shannon_divergence": round(self.jensen_shannon_divergence, 4),
            "intervention_sensitivity": round(self.effectiveness_score, 4),
            "intervention_sensitivity_definition": "fraction of suppressed probability mass on catalog-listed mitigated techniques",
            "interpretation": "forecast distribution change only; not empirical defense effectiveness",
            "top_suppressed_techniques": [
                {"id": s.technique_id, "name": s.technique_name, "delta": round(s.shift, 4)}
                for s in self.top_suppressed
            ],
            "top_displaced_techniques": [
                {"id": s.technique_id, "name": s.technique_name, "delta": round(s.shift, 4)}
                for s in self.top_displaced
            ],
        }


@dataclass
class CounterfactualResult:
    """Complete counterfactual analysis result."""
    baseline: Forecast
    counterfactual: Forecast
    fingerprint: DefenseResponseFingerprint
    defense: Defense


def compute_jsd(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Computes Jensen-Shannon Divergence between two normalized distributions.
    JSD(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M), where M = 0.5 * (P + Q).
    Bounded between 0.0 and 1.0 (with base-2 log) or ln(2) = 0.693 (with nat log).
    """
    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    p = p / p.sum()
    q = q / q.sum()

    m = 0.5 * (p + q)
    kl_p_m = torch.sum(p * torch.log2(p / m)).item()
    kl_q_m = torch.sum(q * torch.log2(q / m)).item()

    jsd = 0.5 * kl_p_m + 0.5 * kl_q_m
    return float(max(0.0, min(1.0, jsd)))


class CounterfactualEngine:
    """
    Computes defense-conditioned adversary forecasting using the specialist ML model.

    Evaluates both:
      1. Baseline: P(T | sequence, defense=0)
      2. Counterfactual: P(T | sequence, defense=defense_idx)
    directly through the neural network.
    """

    def __init__(
        self,
        forecast_engine: ForecastEngine,
        defense_knowledge: DefenseKnowledge,
        attack_knowledge: AttackKnowledge,
    ):
        self.forecast_engine = forecast_engine
        self.defense = defense_knowledge
        self.attack = attack_knowledge
        if self.forecast_engine is not None:
            self.forecast_engine.validate_defense_vocabulary(
                self.defense.get_all_defense_ids()
            )

    def is_available(self) -> bool:
        """Check if underlying forecast engine is ready."""
        return self.forecast_engine is not None and self.forecast_engine.is_available()

    def simulate_defense(
        self,
        technique_ids: Optional[List[str]] = None,
        defense: Optional[Any] = None,
        baseline: Optional[Forecast] = None,
        top_k: int = 5,
        temperature: Optional[float] = None,
        defense_id: Optional[str] = None,
        observed_techniques: Optional[List[str]] = None,
    ) -> CounterfactualResult:
        """
        Simulate a defensive intervention and compare with baseline using the ML model.
        """
        techs = technique_ids or observed_techniques or []

        # Resolve defense object
        resolved_defense = None
        if isinstance(defense, Defense):
            resolved_defense = defense
        elif isinstance(defense, str):
            resolved_defense = self.defense.get_defense(defense)
            if not resolved_defense:
                matches = self.defense.search_defenses(defense)
                if matches:
                    resolved_defense = matches[0]
        elif defense_id:
            resolved_defense = self.defense.get_defense(defense_id)
            if not resolved_defense:
                matches = self.defense.search_defenses(defense_id)
                if matches:
                    resolved_defense = matches[0]

        if not resolved_defense:
            raise ValueError(f"Could not resolve defense: {defense or defense_id}")

        # Resolve the exact training-time defense index for the neural model.
        # Index 0 is the baseline and any other fallback would silently simulate
        # a different defense while presenting this defense's catalog metadata.
        if resolved_defense.defense_id not in self.forecast_engine.defense_to_idx:
            raise ValueError(
                "Defense vocabulary mismatch: "
                f"'{resolved_defense.defense_id}' exists in the defense catalog but "
                "is absent from the loaded model checkpoint. Retrain or load a model "
                "with the same defense vocabulary before simulating this intervention."
            )
        defense_int_idx = self.forecast_engine.defense_to_idx[resolved_defense.defense_id]
        if defense_int_idx <= 0:
            raise ValueError(
                f"Invalid defense index {defense_int_idx!r} for "
                f"'{resolved_defense.defense_id}'; index 0 is reserved for baseline."
            )

        # Step 1: Reuse the caller's baseline vector when supplied. This keeps
        # the forecast display, DRF, and counterfactual table numerically aligned.
        if baseline is not None and baseline.full_probabilities:
            p_base = torch.tensor(
                baseline.full_probabilities,
                dtype=torch.float32,
                device=self.forecast_engine.device,
            )
        else:
            p_base = self.forecast_engine.predict_distribution(techs, defense_id=0, temperature=temperature)

        # Step 2: Counterfactual distribution from model (defense_id = defense_int_idx)
        p_cf = self.forecast_engine.predict_distribution(techs, defense_id=defense_int_idx, temperature=temperature)

        # Build baseline forecast object
        if baseline is None:
            baseline = self.forecast_engine.forecast(
                techs, top_k=top_k, temperature=temperature, defense_id=0
            )

        # Build counterfactual forecast object directly from model output
        top_probs, top_indices = torch.topk(p_cf, min(top_k, len(p_cf)))
        counterfactual_predictions = []
        for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
            idx_val = idx.item()
            tid = self.forecast_engine.idx_to_technique.get(idx_val, f"T_UNK_{idx_val}")
            tech_obj = self.attack.get_technique(tid)
            tactic = self.attack.get_tactic_name(tid) if tech_obj else "Unknown"
            counterfactual_predictions.append(ForecastResult(
                rank=rank,
                technique_id=tid,
                technique_name=tech_obj.name if tech_obj else "Unknown",
                probability=float(prob.item()),
                tactic=tactic,
            ))

        counterfactual = Forecast(
            predictions=counterfactual_predictions,
            confidence=baseline.confidence,
            support=baseline.support,
            input_techniques=techs,
            temperature=baseline.temperature,
            is_counterfactual=True,
            defense_applied=resolved_defense.name,
            full_probabilities=p_cf.tolist(),
        )

        # Step 3: Compute mathematically precise Defense Response Fingerprint
        fingerprint = self._compute_full_fingerprint(
            p_base=p_base,
            p_cf=p_cf,
            defense=resolved_defense,
            top_display=top_k,
        )

        return CounterfactualResult(
            baseline=baseline,
            counterfactual=counterfactual,
            fingerprint=fingerprint,
            defense=resolved_defense,
        )

    def _compute_full_fingerprint(
        self,
        p_base: torch.Tensor,
        p_cf: torch.Tensor,
        defense: Defense,
        top_display: int = 5,
    ) -> DefenseResponseFingerprint:
        """
        Computes the Defense Response Fingerprint across all 175 techniques.
        """
        num_techs = len(p_base)
        delta = p_cf - p_base  # Delta P across all 175 techniques

        # Mathematical verification: sum(delta) must equal 0 (conservation of probability)
        net_prob_sum = float(torch.sum(delta).item())

        # Suppressed versus redistributed probability mass
        neg_mask = delta < 0
        pos_mask = delta > 0

        total_decrease = float(torch.sum(torch.abs(delta[neg_mask])).item())
        total_increase = float(torch.sum(delta[pos_mask]).item())
        tvd = 0.5 * float(torch.sum(torch.abs(delta)).item())
        jsd = compute_jsd(p_base, p_cf)

        # Rank all techniques in baseline and counterfactual
        base_ranks = {
            self.forecast_engine.idx_to_technique[idx.item()]: r
            for r, idx in enumerate(torch.argsort(p_base, descending=True), 1)
        }
        cf_ranks = {
            self.forecast_engine.idx_to_technique[idx.item()]: r
            for r, idx in enumerate(torch.argsort(p_cf, descending=True), 1)
        }

        # Build complete shift records
        all_shifts: List[ProbabilityShift] = []
        for idx in range(num_techs):
            tid = self.forecast_engine.idx_to_technique.get(idx, f"T_UNK_{idx}")
            tech_obj = self.attack.get_technique(tid)
            tech_name = tech_obj.name if tech_obj else "Unknown"
            tactic = self.attack.get_tactic_name(tid) if tech_obj else "Unknown"

            b_prob = float(p_base[idx].item())
            c_prob = float(p_cf[idx].item())
            shift_val = float(delta[idx].item())

            if abs(shift_val) < 0.0005:
                direction = "UNCHANGED"
            elif shift_val < 0:
                direction = "DECREASED"
            else:
                direction = "INCREASED"

            all_shifts.append(ProbabilityShift(
                technique_id=tid,
                technique_name=tech_name,
                tactic=tactic,
                baseline_probability=b_prob,
                counterfactual_probability=c_prob,
                shift=shift_val,
                direction=direction,
                rank_before=base_ranks.get(tid, 999),
                rank_after=cf_ranks.get(tid, 999),
            ))

        # Sort: most suppressed first, most displaced last
        all_shifts.sort(key=lambda s: s.shift)
        top_suppressed = [s for s in all_shifts if s.shift < -0.001][:top_display]
        top_displaced = sorted([s for s in all_shifts if s.shift > 0.001], key=lambda s: s.shift, reverse=True)[:top_display]

        # Intervention Sensitivity (IS) — formal definition:
        #
        #   IS = (Σ |ΔP_i| for i ∈ M where ΔP_i < 0)
        #        ────────────────────────────────────────
        #        (Σ |ΔP_i| for all i where ΔP_i < 0)
        #
        # where M = defense.mitigates_techniques (the set of ATT&CK technique IDs
        # that the defense catalog claims this defense mitigates).
        #
        # IS = 0 is valid when TV/JSD > 0: it means the defense conditioning
        # shifted the forecast distribution, but none of the suppressed mass
        # fell on techniques the catalog claims this defense mitigates.
        # The defense may still be operationally useful — it affected techniques
        # outside the catalog mapping.
        target_mitigation_mass = sum(
            abs(s.shift) for s in all_shifts
            if s.technique_id in defense.mitigates_techniques and s.shift < 0
        )
        effectiveness = (target_mitigation_mass / max(total_decrease, 1e-6)) if total_decrease > 0 else 0.5
        effectiveness = min(1.0, max(0.0, effectiveness))

        # Select representative shifts for terminal display: top suppressed + top displaced
        display_shifts = top_suppressed + top_displaced
        display_shifts.sort(key=lambda s: s.shift)

        return DefenseResponseFingerprint(
            defense_id=defense.defense_id,
            defense_name=defense.name,
            shifts=display_shifts,
            top_suppressed=top_suppressed,
            top_displaced=top_displaced,
            total_decrease=total_decrease,
            total_increase=total_increase,
            net_probability_sum=net_prob_sum,
            total_variation_distance=tvd,
            jensen_shannon_divergence=jsd,
            effectiveness_score=effectiveness,
        )
