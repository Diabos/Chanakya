"""
CHANAKYA Multi-Step Attack-Path Forecasting

Extends the system from "what is the next technique?" to "what are the plausible
attack paths from here?", using beam search over the same specialist model.

    Current state  ->  Next 1  ->  Next 2  ->  Next 3

A path's probability is the product of its step probabilities, so path mass is a
proper probability over length-H sequences rather than a list of independent
scores. Beam search prunes to the `beam_width` highest-scoring partial paths at
each step.

Two properties matter for an analyst and are both implemented rather than
asserted:

  * Path probabilities are renormalized across the retained beam, so they
    describe the distribution over the reported candidate set.
  * Distinct techniques are not re-selected within a single path, because an
    adversary repeating a technique mid-chain is not a meaningful new path.

Counterfactual path forecasting applies the same expansion with a defense
conditioning token, which is what makes the defense response measurable at path
level rather than only one step ahead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

__all__ = ["AttackPath", "PathForecastResult", "forecast_paths", "compare_path_distributions"]


@dataclass
class AttackPath:
    """One candidate attack path."""

    techniques: List[str]
    technique_names: List[str]
    tactics: List[str]
    probabilities: List[float]
    probability: float
    cumulative_probability: float
    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "probability": round(self.probability, 6),
            "cumulative_probability": round(self.cumulative_probability, 6),
            "techniques": list(self.techniques),
            "technique_names": list(self.technique_names),
            "tactics": list(self.tactics),
            "step_probabilities": [round(p, 6) for p in self.probabilities],
        }


@dataclass
class PathForecastResult:
    """Beam-search output, with mass accounting made explicit."""

    paths: List[AttackPath]
    horizon: int
    beam_width: int
    total_retained_mass: float
    residual_mass: float
    input_techniques: List[str]
    defense_applied: Optional[str] = None
    is_counterfactual: bool = False
    step_entropy: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "interpretation": "modelled plausible future sequence; not an observed attacker path",
            "input_techniques": list(self.input_techniques),
            "horizon": self.horizon,
            "beam_width": self.beam_width,
            "defense_applied": self.defense_applied,
            "is_counterfactual": self.is_counterfactual,
            "total_retained_mass": round(self.total_retained_mass, 6),
            "residual_mass_pruned": round(self.residual_mass, 6),
            "mean_step_entropy": round(
                sum(self.step_entropy) / len(self.step_entropy), 4
            ) if self.step_entropy else None,
            "paths": [p.to_dict() for p in self.paths],
        }


def _encode_context(
    technique_ids: Sequence[str], technique_to_idx: Dict[str, int], max_len: int
) -> List[int]:
    ctx = [technique_to_idx[t] + 1 for t in technique_ids if t in technique_to_idx]
    if len(ctx) > max_len:
        ctx = ctx[-max_len:]
    return ctx


def forecast_paths(
    engine,
    technique_ids: Sequence[str],
    horizon: int = 3,
    beam_width: int = 4,
    defense_id: Optional[int] = None,
    defense_name: Optional[str] = None,
    max_context: int = 20,
    top_k_prune: int = 12,
    allow_repeats: bool = False,
    renormalize: bool = True,
) -> PathForecastResult:
    """
    Beam-search over `horizon` future techniques.

    `engine` must expose `technique_to_idx`, `idx_to_technique`, `config`,
    `optimal_temperature`, `model`, `device` and `attack` (an AttackKnowledge) —
    i.e. a ForecastEngine.

    The greedy one-step distribution returned by the model is deliberately NOT
    used here: expanding a path requires re-encoding the extended context at every
    step, otherwise the model would see a context it was never trained on.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if not engine.is_available():
        raise RuntimeError("forecast engine is not available")

    t2i = engine.technique_to_idx
    i2t = engine.idx_to_technique
    temp = engine.optimal_temperature
    device = engine.device

    observed = list(technique_ids)
    # (technique indices, names, tactics, step probs, log prob)
    beams: List[Tuple[List[int], List[float], float]] = [([], [], 0.0)]
    step_entropies: List[float] = []
    original = _encode_context(observed, t2i, max_context)

    with torch.no_grad():
        for step in range(horizon):
            candidates: List[Tuple[List[int], List[float], float]] = []
            step_entropy_accum: List[float] = []

            for tech_idx, step_probs, logp in beams:
                context = original + tech_idx
                ctx = context[-max_context:]
                padded = [0] * (max_context - len(ctx)) + ctx

                defense_tensor = (
                    torch.tensor([defense_id], dtype=torch.long, device=device)
                    if defense_id is not None
                    else None
                )
                logits = engine.model(
                    torch.tensor([padded], dtype=torch.long, device=device), defense_tensor
                )
                probs = F.softmax(logits / temp, dim=-1).squeeze(0)

                step_entropy_accum.append(
                    float(-(probs * torch.log(probs + 1e-10)).sum())
                )

                k = min(top_k_prune, probs.numel())
                top_probs, top_idx = torch.topk(probs, k)

                for p, idx in zip(top_probs.tolist(), top_idx.tolist()):
                    if not allow_repeats and idx in tech_idx:
                        continue
                    candidates.append((
                        tech_idx + [idx],
                        step_probs + [p],
                        logp + torch.log(torch.tensor(p + 1e-12)).item(),
                    ))

            if not candidates:
                break

            # Mean predictive entropy across the surviving beams at this depth.
            step_entropies.append(sum(step_entropy_accum) / len(step_entropy_accum))
            candidates.sort(key=lambda c: c[2], reverse=True)
            beams = candidates[:beam_width]

    if not beams or not beams[0][0]:
        return PathForecastResult(
            paths=[], horizon=horizon, beam_width=beam_width,
            total_retained_mass=0.0, residual_mass=1.0,
            input_techniques=observed, defense_applied=defense_name,
            is_counterfactual=defense_id is not None, step_entropy=step_entropies,
        )

    raw = [(tech_idx, probs, float(np_logp)) for tech_idx, probs, np_logp in beams]
    total = sum(torch.exp(torch.tensor(lp)).item() for _, _, lp in raw)

    paths: List[AttackPath] = []
    for rank, (tech_idx, step_probs, lp) in enumerate(raw, 1):
        tids = [i2t.get(i, f"T_UNK_{i}") for i in tech_idx]
        names, tactics = [], []
        for tid in tids:
            tech = engine.attack.get_technique(tid)
            names.append(tech.name if tech else "Unknown")
            tactics.append(engine.attack.get_tactic_name(tid) if tech else "Unknown")
        raw_p = float(torch.exp(torch.tensor(lp)).item())
        paths.append(AttackPath(
            techniques=tids, technique_names=names, tactics=tactics,
            probabilities=step_probs, probability=raw_p,
            cumulative_probability=(raw_p / total if (renormalize and total > 0) else raw_p),
            rank=rank,
        ))

    total_retained = sum(p.probability for p in paths)
    return PathForecastResult(
        paths=paths,
        horizon=horizon,
        beam_width=beam_width,
        total_retained_mass=total_retained,
        residual_mass=max(0.0, 1.0 - total_retained),
        input_techniques=observed,
        defense_applied=defense_name,
        is_counterfactual=defense_id is not None,
        step_entropy=step_entropies,
    )


def compare_path_distributions(
    baseline: PathForecastResult,
    counterfactual: PathForecastResult,
    top_n: int = 10,
) -> Dict[str, Any]:
    """
    Compare baseline and counterfactual path distributions.

    Extends the Defense Response Fingerprint from one step to H steps: it reports
    which paths the defense made more or less likely, how rank order changed, and
    whether the top path was displaced at all.
    """
    base_keys = {tuple(p.techniques): p for p in baseline.paths}
    cf_keys = {tuple(p.techniques): p for p in counterfactual.paths}

    increased, decreased, appeared, vanished = [], [], [], []

    for key, p in base_keys.items():
        if key in cf_keys:
            delta = cf_keys[key].cumulative_probability - p.cumulative_probability
            entry = {
                "techniques": list(key),
                "baseline_probability": round(p.cumulative_probability, 6),
                "counterfactual_probability": round(cf_keys[key].cumulative_probability, 6),
                "delta_probability": round(delta, 6),
                "baseline_rank": p.rank,
                "counterfactual_rank": cf_keys[key].rank,
                "rank_change": p.rank - cf_keys[key].rank,
            }
            if delta > 1e-6:
                increased.append(entry)
            elif delta < -1e-6:
                decreased.append(entry)
        else:
            vanished.append({"techniques": list(key), "baseline_probability": round(p.cumulative_probability, 6)})

    for key, p in cf_keys.items():
        if key not in base_keys:
            appeared.append({"techniques": list(key), "counterfactual_probability": round(p.cumulative_probability, 6)})

    increased.sort(key=lambda e: -e["delta_probability"])
    decreased.sort(key=lambda e: e["delta_probability"])

    top_base = baseline.paths[0].techniques if baseline.paths else None
    top_cf = counterfactual.paths[0].techniques if counterfactual.paths else None

    return {
        "baseline_top_path": list(top_base) if top_base else None,
        "counterfactual_top_path": list(top_cf) if top_cf else None,
        "top_path_displaced": bool(top_base != top_cf),
        "num_paths_increased": len(increased),
        "num_paths_decreased": len(decreased),
        "num_paths_appeared_under_defense": len(appeared),
        "num_paths_vanished_under_defense": len(vanished),
        "top_increased_paths": increased[:top_n],
        "top_decreased_paths": decreased[:top_n],
        "paths_appeared_under_defense": sorted(
            appeared, key=lambda e: -e["counterfactual_probability"]
        )[:top_n],
        "paths_vanished_under_defense": sorted(
            vanished, key=lambda e: -e["baseline_probability"]
        )[:top_n],
    }
