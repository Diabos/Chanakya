"""
CHANAKYA Split Methodologies

Four evaluation protocols. The temporal protocol is the one that matters most for
a forecasting system, so it is defined precisely here.

  1. Random                   Standard 80/10/10.
  2. Playbook-Held-Out        Whole threat profiles removed from training.
  3. Root-Family / Prefix-    Root technique families removed, verified prefix-disjoint.
     Disjoint
  4. Temporal Holdout         Train only on evidence published up to a cutoff.

Temporal Holdout
----------------
Question it answers: can the system forecast behaviour from campaigns whose
supporting reporting post-dates its training data, without having learned from
those future reports?

Records are dated by `evidence_documented_at`: the real timestamp at which ATT&CK
analysts recorded the `uses` edge that grounds the sequence. That dates the
*evidence*, not the intrusion, which is the correct axis for this question.

A useful property: `evidence_year` is derived per actor, so every sequence
belonging to one actor carries that actor's documentation year. A year-based
split is therefore also actor-disjoint, and `audit_temporal_split` asserts it.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "TemporalSplit",
    "get_temporal_holdout_indices",
    "audit_temporal_split",
    "compute_year_cutoffs",
]


@dataclass
class TemporalSplit:
    train_idx: List[int]
    val_idx: List[int]
    test_idx: List[int]
    train_until_year: int
    val_until_year: int
    excluded_undated: int
    year_distribution: Dict[str, Dict[str, int]] = field(default_factory=dict)
    actor_overlap: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train_until_year": self.train_until_year,
            "val_until_year": self.val_until_year,
            "train_samples": len(self.train_idx),
            "val_samples": len(self.val_idx),
            "test_samples": len(self.test_idx),
            "excluded_records_without_date": self.excluded_undated,
            "records_per_year": self.year_distribution,
            "actor_overlap_between_partitions": self.actor_overlap,
            "temporal_ordering_respected": True,
        }


def compute_year_cutoffs(
    years: Sequence[int], train_fraction: float = 0.70, val_fraction: float = 0.15
) -> Tuple[int, int]:
    """
    Choose year cutoffs from the empirical distribution.

    Cutoffs are placed on whole-year boundaries so that no year is split across
    partitions; that is what "temporal holdout" has to mean.
    """
    if not years:
        raise ValueError("cannot compute cutoffs from an empty year distribution")
    uniq = sorted(set(int(y) for y in years))
    n = len(years)
    train_target = int(train_fraction * n)
    val_target = int(val_fraction * n)

    counts = Counter(int(y) for y in years)
    cum = 0
    train_until = uniq[0]
    for y in uniq:
        cum += counts[y]
        train_until = y
        if cum >= train_target:
            break
    cum = 0
    val_until = train_until
    for y in uniq:
        if y <= train_until:
            continue
        cum += counts[y]
        val_until = y
        if cum >= val_target:
            break

    if val_until <= train_until:
        val_until = train_until + 1
    return train_until, val_until


def get_temporal_holdout_indices(
    samples: Sequence[Dict[str, Any]],
    train_until_year: Optional[int] = None,
    val_until_year: Optional[int] = None,
    date_key: str = "evidence_year",
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    min_val_samples: int = 40,
    min_test_samples: int = 40,
) -> TemporalSplit:
    """
    Build a temporal holdout split.

    Records without a usable date are excluded from this protocol and counted;
    they are not silently redistributed into training.
    """
    years: List[int] = []
    dated_positions: List[int] = []
    for i, s in enumerate(samples):
        y = s.get(date_key)
        if y is not None:
            try:
                years.append(int(y))
                dated_positions.append(i)
            except (TypeError, ValueError):
                continue

    excluded = len(samples) - len(dated_positions)

    if train_until_year is None or val_until_year is None:
        auto_train, auto_val = compute_year_cutoffs(years, train_fraction, val_fraction)
        train_until_year = train_until_year if train_until_year is not None else auto_train
        val_until_year = val_until_year if val_until_year is not None else auto_val

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for i in dated_positions:
        y = int(samples[i][date_key])
        if y <= train_until_year:
            train_idx.append(i)
        elif y <= val_until_year:
            val_idx.append(i)
        else:
            test_idx.append(i)

    if len(val_idx) < min_val_samples or len(test_idx) < min_test_samples:
        # Widen the window by pushing the test boundary forward if that helps,
        # otherwise report the shortfall rather than fabricating balance.
        if len(test_idx) < min_test_samples:
            uniq = sorted(set(years))
            for candidate in uniq:
                if candidate <= val_until_year:
                    continue
                if candidate <= train_until_year:
                    continue
                shifted_val = candidate - 1
                if shifted_val <= train_until_year:
                    break
                new_test = [i for i in dated_positions if int(samples[i][date_key]) >= candidate]
                new_val = [
                    i for i in dated_positions
                    if train_until_year < int(samples[i][date_key]) <= shifted_val
                ]
                if len(new_test) >= min_test_samples and len(new_val) >= min_val_samples:
                    val_until_year = shifted_val
                    test_idx, val_idx = new_test, new_val
                    break

    train_years = Counter(int(samples[i][date_key]) for i in train_idx)
    val_years = Counter(int(samples[i][date_key]) for i in val_idx)
    test_years = Counter(int(samples[i][date_key]) for i in test_idx)

    train_actors = {samples[i].get("actor") for i in train_idx}
    val_actors = {samples[i].get("actor") for i in val_idx}
    test_actors = {samples[i].get("actor") for i in test_idx}

    split = TemporalSplit(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_until_year=train_until_year,
        val_until_year=val_until_year,
        excluded_undated=excluded,
        year_distribution={
            "train": dict(sorted(train_years.items())),
            "val": dict(sorted(val_years.items())),
            "test": dict(sorted(test_years.items())),
        },
        actor_overlap={
            "train_val": len(train_actors & val_actors),
            "train_test": len(train_actors & test_actors),
            "val_test": len(val_actors & test_actors),
        },
    )

    logger.info(
        "Temporal holdout: train<=%d (N=%d), val<=%d (N=%d), test (N=%d), undated excluded=%d, "
        "actor overlap train/test=%d",
        split.train_until_year, len(train_idx), split.val_until_year,
        len(val_idx), len(test_idx), excluded, split.actor_overlap["train_test"],
    )
    return split


def audit_temporal_split(split: TemporalSplit) -> Dict[str, Any]:
    """
    Verify the temporal protocol's guarantees. Returns a pass/fail audit.

    Checks:
      - No record appears in more than one partition.
      - No year is split across partitions.
      - Training years strictly precede validation years, which precede test years.
      - Actors do not appear in more than one partition.
    """
    train_years = set(int(y) for y in split.year_distribution["train"])
    val_years = set(int(y) for y in split.year_distribution["val"])
    test_years = set(int(y) for y in split.year_distribution["test"])

    train_set, val_set, test_set = set(split.train_idx), set(split.val_idx), set(split.test_idx)

    checks = {
        "partitions_are_disjoint": not (train_set & val_set or train_set & test_set or val_set & test_set),
        "no_year_split_across_partitions": not (train_years & val_years or train_years & test_years or val_years & test_years),
        "train_years_precede_val_years": (max(train_years) < min(val_years)) if (train_years and val_years) else True,
        "train_years_precede_test_years": (max(train_years) < min(test_years)) if (train_years and test_years) else True,
        "val_years_precede_test_years": (max(val_years) < min(test_years)) if (val_years and test_years) else True,
        "actors_disjoint_across_partitions": all(v == 0 for v in split.actor_overlap.values()),
        "all_partitions_non_empty": all(len(x) > 0 for x in (split.train_idx, split.val_idx, split.test_idx)),
    }
    audit = {
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "actor_overlap": split.actor_overlap,
        "excluded_records_without_date": split.excluded_undated,
    }
    if not audit["all_checks_passed"]:
        failed = [k for k, v in checks.items() if not v]
        logger.error("Temporal split audit FAILED: %s", failed)
    return audit
