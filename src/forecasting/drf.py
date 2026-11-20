"""
CHANAKYA Defense Response Fingerprint (research artifact)

The existing fingerprint in `counterfactual.py` establishes the conservation
property over the full technique distribution. This module composes that with
multi-step path analysis into a single measurable research artifact.

A fingerprint now reports:

  * per-technique delta probability, sorted
  * Jensen-Shannon divergence and total variation distance
  * top suppressed and top redistributed techniques
  * explicit rank displacements (which techniques changed position, and by how much)
  * path-level probability deltas over the beam-search candidate set
  * whether the single most likely path was displaced by the intervention

Rank displacement is reported separately from probability delta because a
technique can become more probable overall while sliding down the ranking, and an
analyst reading a ranked shortlist cares about the second effect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.forecasting.counterfactual import DefenseResponseFingerprint
from src.forecasting.paths import PathForecastResult, compare_path_distributions

__all__ = ["ExtendedDRF", "build_extended_drf"]


@dataclass
class ExtendedDRF:
    """Defense Response Fingerprint including rank and path effects."""

    fingerprint: DefenseResponseFingerprint
    rank_displacements: List[Dict[str, Any]] = field(default_factory=list)
    path_comparison: Optional[Dict[str, Any]] = None
    horizon: Optional[int] = None
    metrics_conserved: bool = False
    conservation_residual: float = 0.0

    def to_dict(self, include_all_shifts: bool = False) -> Dict[str, Any]:
        base = self.fingerprint.to_dict()
        out: Dict[str, Any] = {
            "defense_id": base["defense_id"],
            "defense_name": base["defense_name"],
            "conservation": {
                "sum_delta_p": round(self.fingerprint.net_probability_sum, 8),
                "suppressed_mass": base["total_suppressed_mass"],
                "redistributed_probability_mass": base["total_redistributed_probability_mass"],
                "mass_conserved": self.metrics_conserved,
                "conservation_residual": round(self.conservation_residual, 8),
            },
            "distribution_change": {
                "jensen_shannon_divergence": base["jensen_shannon_divergence"],
                "total_variation_distance": base["total_variation_distance"],
                "intervention_sensitivity": base["intervention_sensitivity"],
                "interpretation": "forecast distribution change only; not empirical defense effectiveness",
            },
            "suppressed": base["top_suppressed_techniques"],
            "redistributed": base["top_displaced_techniques"],
            "rank_displacements": self.rank_displacements,
            "path_horizon": self.horizon,
            "path_effects": self.path_comparison,
        }
        if include_all_shifts:
            out["all_technique_shifts"] = [
                {
                    "technique_id": s.technique_id,
                    "name": s.technique_name,
                    "tactic": s.tactic,
                    "baseline_probability": round(s.baseline_probability, 6),
                    "counterfactual_probability": round(s.counterfactual_probability, 6),
                    "delta_probability": round(s.shift, 6),
                    "direction": s.direction,
                    "rank_before": s.rank_before,
                    "rank_after": s.rank_after,
                    "rank_change": s.rank_after - s.rank_before,
                }
                for s in self.fingerprint.shifts
            ]
        return out

    def render(self, top_n: int = 5) -> str:
        """Human-readable fingerprint, as shown to an analyst."""
        d = self.to_dict()
        lines = [
            "DEFENSE RESPONSE FINGERPRINT",
            f"Intervention: {self.fingerprint.defense_name}",
            "",
            f"Suppressed (top {top_n}):",
        ]
        for s in d["suppressed"][:top_n]:
            lines.append(f"  {s['id']:<12s} {s['delta']:+.4f}  {s['name']}")
        lines.append("")
        lines.append(f"Redistributed (top {top_n}):")
        for s in d["redistributed"][:top_n]:
            lines.append(f"  {s['id']:<12s} {s['delta']:+.4f}  {s['name']}")
        lines.append("")
        lines.append(
            f"Distribution change: JSD={d['distribution_change']['jensen_shannon_divergence']:.4f} "
            f"TVD={d['distribution_change']['total_variation_distance']:.4f}"
        )
        lines.append(
            f"Conservation: sum(dP)={d['conservation']['sum_delta_p']:.2e} "
            f"(conserved={d['conservation']['mass_conserved']})"
        )
        if d["rank_displacements"]:
            lines.append("")
            lines.append("Largest rank displacements:")
            for r in d["rank_displacements"][:top_n]:
                lines.append(
                    f"  {r['technique_id']:<12s} rank {r['rank_before']:>3d} -> {r['rank_after']:>3d} "
                    f"({r['rank_change']:+d})  {r['name']}"
                )
        if self.path_comparison:
            lines.append("")
            lines.append(
                f"Path effects (horizon={self.horizon}): "
                f"top path displaced={self.path_comparison['top_path_displaced']}, "
                f"{self.path_comparison['num_paths_decreased']} paths less likely, "
                f"{self.path_comparison['num_paths_increased']} more likely"
            )
        return "\n".join(lines)


def build_extended_drf(
    fingerprint: DefenseResponseFingerprint,
    baseline_paths: Optional[PathForecastResult] = None,
    counterfactual_paths: Optional[PathForecastResult] = None,
    rank_top_n: int = 12,
) -> ExtendedDRF:
    """
    Compose the one-step fingerprint with rank and path effects.

    Conservation is verified numerically rather than asserted: the residual
    between suppressed and redistributed mass must be ~0.
    """
    conservation_residual = abs(
        fingerprint.total_decrease - fingerprint.total_increase
    )
    # Sum of deltas is the strict conservation statement.
    net_residual = abs(fingerprint.net_probability_sum)

    shifts = fingerprint.shifts
    rank_movements = sorted(
        (
            {
                "technique_id": s.technique_id,
                "name": s.technique_name,
                "tactic": s.tactic,
                "rank_before": s.rank_before,
                "rank_after": s.rank_after,
                "rank_change": s.rank_after - s.rank_before,
                "delta_probability": round(s.shift, 6),
            }
            for s in shifts
            if s.rank_before <= 50 and s.rank_after <= 50 and s.rank_before != s.rank_after
        ),
        key=lambda r: -abs(r["rank_change"]),
    )

    path_cmp = None
    if baseline_paths is not None and counterfactual_paths is not None:
        path_cmp = compare_path_distributions(baseline_paths, counterfactual_paths)

    return ExtendedDRF(
        fingerprint=fingerprint,
        rank_displacements=rank_movements[:rank_top_n],
        path_comparison=path_cmp,
        horizon=baseline_paths.horizon if baseline_paths else None,
        metrics_conserved=bool(net_residual < 1e-6 and conservation_residual < 1e-6),
        conservation_residual=conservation_residual,
    )
