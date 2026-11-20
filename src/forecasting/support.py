"""
CHANAKYA Historical Sequence Support Engine

Calculates empirical transition frequencies and sequence rarity across the training corpus.
Replaces naive vocabulary coverage with true historical evidence estimation:
- Bigram and trigram transition matrices
- Empirical transition likelihood P_empirical(T_next | T_prev)
- Sequence novelty and Out-Of-Distribution (OOD) detection
"""

import json
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass


@dataclass
class SequenceSupportReport:
    """Historical support evidence for an observed technique sequence."""
    support_level: str  # "STRONG", "MODERATE", "WEAK", "OUT-OF-DISTRIBUTION"
    latest_transition: str
    transition_count: int
    empirical_probability: float
    sequence_rarity_score: float  # 0.0 (very common) to 1.0 (novel/rare)
    is_ood: bool
    evidence_summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "support_level": self.support_level,
            "latest_transition": self.latest_transition,
            "transition_count": self.transition_count,
            "empirical_probability": round(self.empirical_probability, 4),
            "sequence_rarity_score": round(self.sequence_rarity_score, 4),
            "is_ood": self.is_ood,
            "evidence_summary": self.evidence_summary,
        }


class HistoricalSupportEngine:
    """
    Computes statistical sequence support based on observed transitions
    in the CHANAKYA-DCF dataset.
    """

    def __init__(self, data_path: Optional[Any] = None):
        self.bigram_counts: Dict[str, Counter] = defaultdict(Counter)
        self.trigram_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        self.technique_counts: Counter = Counter()
        self.total_transitions = 0
        self.loaded = False

        if isinstance(data_path, list):
            self.build_from_samples(data_path)
        elif data_path and Path(data_path).exists():
            self.build_index(str(data_path))

    def build_from_samples(self, samples: List[Dict[str, Any]]):
        """Index transitions directly from in-memory sample records."""
        for item in samples:
            seq = item.get("sequence", []) or item.get("input_sequence", [])
            target = item.get("next_technique") or item.get("target_technique")
            full_path = list(seq)
            if target:
                full_path.append(target)

            for i in range(len(full_path)):
                self.technique_counts[full_path[i]] += 1
                if i > 0:
                    src, dst = full_path[i - 1], full_path[i]
                    self.bigram_counts[src][dst] += 1
                    self.total_transitions += 1
                if i > 1:
                    src1, src2, dst = full_path[i - 2], full_path[i - 1], full_path[i]
                    self.trigram_counts[(src1, src2)][dst] += 1

        self.loaded = True

    def build_index(self, data_path: str):
        """Index all transitions from dataset JSON."""
        with open(data_path, "r", encoding="utf-8") as f:
            samples = json.load(f)
        self.build_from_samples(samples)

    def get_transition_count(self, src: str, dst: str) -> int:
        """Get occurrence count of transition src -> dst."""
        return self.bigram_counts.get(src, {}).get(dst, 0)

    def evaluate_support(self, technique_ids: List[str]) -> SequenceSupportReport:
        """
        Evaluate empirical historical support for an observed technique sequence.
        """
        if not self.loaded or not technique_ids:
            return SequenceSupportReport(
                support_level="MODERATE",
                latest_transition="None",
                transition_count=0,
                empirical_probability=0.0,
                sequence_rarity_score=0.5,
                is_ood=False,
                evidence_summary="Support engine uninitialized or empty sequence.",
            )

        if len(technique_ids) == 1:
            tech = technique_ids[0]
            cnt = self.technique_counts.get(tech, 0)
            is_ood = cnt == 0
            level = "STRONG" if cnt > 100 else ("MODERATE" if cnt > 20 else ("WEAK" if cnt > 0 else "OUT-OF-DISTRIBUTION"))
            return SequenceSupportReport(
                support_level=level,
                latest_transition=f"Initial({tech})",
                transition_count=cnt,
                empirical_probability=1.0 if not is_ood else 0.0,
                sequence_rarity_score=0.2 if level == "STRONG" else (0.5 if level == "MODERATE" else 0.9),
                is_ood=is_ood,
                evidence_summary=f"Technique {tech} appeared {cnt} times in training corpus.",
            )

        # Evaluate last transition
        prev_t, curr_t = technique_ids[-2], technique_ids[-1]
        transition_str = f"{prev_t} -> {curr_t}"

        transitions_from_prev = self.bigram_counts.get(prev_t, Counter())
        total_from_prev = sum(transitions_from_prev.values())
        curr_trans_count = transitions_from_prev.get(curr_t, 0)

        empirical_prob = (curr_trans_count / total_from_prev) if total_from_prev > 0 else 0.0

        # Check trigram if 3+ techniques
        trigram_bonus = 0.0
        if len(technique_ids) >= 3:
            p2, p1 = technique_ids[-3], technique_ids[-2]
            tri_counts = self.trigram_counts.get((p2, p1), Counter())
            if curr_t in tri_counts:
                trigram_bonus = 0.15

        adjusted_score = min(1.0, empirical_prob + trigram_bonus)

        # Rarity score: 0 = extremely common, 1 = unobserved
        rarity = max(0.0, min(1.0, 1.0 - adjusted_score))

        # Categorize
        if curr_trans_count == 0:
            support_level = "OUT-OF-DISTRIBUTION"
            is_ood = True
            summary = f"Transition [{transition_str}] was never observed in the training corpus (Novel pattern)."
        elif curr_trans_count >= 15 and empirical_prob >= 0.15:
            support_level = "STRONG"
            is_ood = False
            summary = f"Frequent playbook transition: [{transition_str}] seen {curr_trans_count} times ({empirical_prob*100:.1f}% transition share)."
        elif curr_trans_count >= 4:
            support_level = "MODERATE"
            is_ood = False
            summary = f"Moderate empirical evidence: [{transition_str}] seen {curr_trans_count} times ({empirical_prob*100:.1f}% transition share)."
        else:
            support_level = "WEAK"
            is_ood = False
            summary = f"Infrequent sequence: [{transition_str}] appeared only {curr_trans_count} times."

        return SequenceSupportReport(
            support_level=support_level,
            latest_transition=transition_str,
            transition_count=curr_trans_count,
            empirical_probability=empirical_prob,
            sequence_rarity_score=rarity,
            is_ood=is_ood,
            evidence_summary=summary,
        )
