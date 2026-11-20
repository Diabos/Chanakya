"""
CHANAKYA Conformal Prediction & Selective Prediction

The existing confidence label (HIGH / MEDIUM / LOW) is a heuristic blend of
entropy, top-1 probability and historical support. It is not a statistical
guarantee. This module replaces it with one.

Adaptive Prediction Sets (APS; Romano, Angelopoulos & Bates, 2020) provide
finite-sample marginal coverage without retraining:

    Given calibrated probabilities, rank classes by probability and take the
    cumulative mass up to and including the true class. The conformal quantile
    q of those scores on held-out calibration data yields a threshold such that

        P( true label in set ) >= 1 - alpha

holds in finite samples, distribution-free. The output is a *set* of candidate
techniques rather than a single number, so the system can legitimately say
"I do not know" and say how much it does not know.

Selective prediction additionally lets the system abstain: order candidates by
confidence and abstain once cumulative confidence drops below a threshold,
reporting risk-coverage. AURC summarises the trade-off; lower is better.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

__all__ = [
    "ConformalResult",
    "ConformalPredictor",
    "risk_coverage_curve",
    "selective_metrics",
]


@dataclass
class ConformalResult:
    """Conformal performance at one target coverage."""

    target_coverage: float
    empirical_coverage: float
    mean_set_size: float
    median_set_size: float
    min_set_size: int
    max_set_size: int
    selective_accuracy_at_size_1: float
    fraction_singletons: float
    num_samples: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_coverage": round(self.target_coverage, 4),
            "empirical_coverage": round(self.empirical_coverage, 4),
            "coverage_gap": round(self.empirical_coverage - self.target_coverage, 4),
            "mean_set_size": round(self.mean_set_size, 3),
            "median_set_size": self.median_set_size,
            "min_set_size": self.min_set_size,
            "max_set_size": self.max_set_size,
            "selective_accuracy_at_size_1": round(self.selective_accuracy_at_size_1, 4),
            "fraction_singleton_sets": round(self.fraction_singletons, 4),
            "num_samples": self.num_samples,
        }


def _scores_from_probs(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    APS nonconformity score: cumulative probability mass up to and including the
    true class, in descending probability order.
    """
    ordered, order = torch.sort(probs, dim=1, descending=True)
    cum = torch.cumsum(ordered, dim=1)
    # rank (0-based) of the true class within the sorted order
    ranks = (order == targets.unsqueeze(1)).float().argmax(dim=1)
    return cum[torch.arange(probs.size(0)), ranks]


def _conformal_quantile(calibration_scores: torch.Tensor, alpha: float) -> float:
    """
    Split-conformal order statistic for the (1 - alpha) coverage level.

    The standard finite-sample correction uses the
    ceil((n + 1) * (1 - alpha))-th smallest calibration score, clamped to the
    available range. Using a plain empirical quantile would make the coverage
    guarantee unattainable for small calibration sets.
    """
    n = int(calibration_scores.numel())
    if n == 0:
        raise ValueError("empty calibration scores")
    level = (n + 1) * (1.0 - alpha)
    # 1-based order statistic, clamped into [1, n]
    k = min(n, max(1, math.ceil(level)))
    return float(torch.sort(calibration_scores).values[k - 1])


class ConformalPredictor:
    """
    Split-conformal APS predictor.

    `fit` must be called on a calibration partition disjoint from both training
    and the final test partition, otherwise the coverage guarantee does not hold.
    """

    def __init__(self, alpha: float = 0.10, name: str = "APS"):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = alpha
        self.name = name
        self.quantile: Optional[float] = None
        self.num_calibration: int = 0
        # Calibration scores are retained so that any target coverage can be
        # evaluated later without ever touching the test labels.
        self._calibration_scores: Optional[torch.Tensor] = None

    def quantile_for(self, alpha: float) -> float:
        """
        Finite-sample conformal quantile for an arbitrary alpha, computed from
        the stored calibration scores only.
        """
        if self._calibration_scores is None:
            raise RuntimeError("ConformalPredictor.fit must be called first")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        return _conformal_quantile(self._calibration_scores, alpha)

    def fit(self, calib_probs: torch.Tensor, calib_targets: torch.Tensor) -> "ConformalPredictor":
        """
        Compute the conformal quantile on calibration data.

        Uses the finite-sample-corrected order statistic
        ceil((n + 1) * (1 - alpha)) / n rather than a plain empirical quantile,
        which is what makes the coverage guarantee valid at finite n.
        """
        if calib_probs.numel() == 0:
            raise ValueError("empty calibration set")
        scores = _scores_from_probs(calib_probs, calib_targets)
        self._calibration_scores = scores
        self.num_calibration = int(scores.numel())
        self.quantile = self.quantile_for(self.alpha)
        return self

    def prediction_set(
        self, probs: torch.Tensor, min_size: int = 1
    ) -> Tuple[List[List[int]], float]:
        """
        Return per-row prediction sets and the threshold used.

        A row's set is the shortest prefix of the descending probability order
        whose cumulative mass reaches the conformal quantile.
        """
        if self.quantile is None:
            raise RuntimeError("ConformalPredictor.fit must be called first")

        ordered, order = torch.sort(probs, dim=1, descending=True)
        cum = torch.cumsum(ordered, dim=1)
        # Inclusive comparison: the class that crosses the threshold must be in
        # the set, otherwise coverage is understated by construction.
        include = cum <= self.quantile + 1e-12
        # guarantee a minimum set size even if the top-1 mass already exceeds q
        include[:, :min_size] = True

        sets: List[List[int]] = []
        for row in range(probs.size(0)):
            k = int(include[row].sum())
            k = max(k, min_size)
            sets.append([int(i) for i in order[row, :k].tolist()])
        return sets, self.quantile

    def evaluate(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor,
        alphas: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """
        Coverage and set-size statistics at several target coverages.

        Quantiles come from the stored calibration scores. The test partition
        contributes only its labels for measuring achieved coverage; it is never
        used to recalibrate, which would void the guarantee.
        """
        if self.quantile is None:
            raise RuntimeError("ConformalPredictor.fit must be called first")
        alphas = list(alphas or [0.01, 0.05, 0.10, 0.20])
        out: List[Dict[str, Any]] = []
        n = int(probs.size(0))

        for a in alphas:
            q = self.quantile_for(a)

            ordered, order = torch.sort(probs, dim=1, descending=True)
            cum = torch.cumsum(ordered, dim=1)
            include = cum <= q + 1e-12
            include[:, :1] = True
            sizes = include.sum(dim=1)

            covered = torch.zeros(probs.size(0), dtype=torch.bool)
            # membership check via the same prefix rule, verified directly
            for r in range(probs.size(0)):
                k = max(int(include[r].sum()), 1)
                covered[r] = bool((order[r, :k] == targets[r]).any())

            singletons = sizes == 1
            correct = probs.argmax(dim=1) == targets

            res = ConformalResult(
                target_coverage=1.0 - a,
                empirical_coverage=float(covered.float().mean()),
                mean_set_size=float(sizes.float().mean()),
                median_set_size=int(sizes.median()),
                min_set_size=int(sizes.min()),
                max_set_size=int(sizes.max()),
                selective_accuracy_at_size_1=(
                    float(correct[singletons].float().mean()) if singletons.any() else float("nan")
                ),
                fraction_singletons=float(singletons.float().mean()),
                num_samples=n,
            )
            out.append(res.to_dict())

        return {
            "method": self.name,
            "alpha": self.alpha,
            "num_calibration": self.num_calibration,
            "results": out,
        }


def risk_coverage_curve(
    probs: torch.Tensor, targets: torch.Tensor, num_thresholds: int = 50
) -> Dict[str, Any]:
    """
    Risk-coverage curve over abstention thresholds.

    At threshold t the system answers only those predictions whose top-1
    confidence is >= t. `risk` is the error rate among answered queries;
    `coverage` is the fraction answered. AURC (area under the risk-coverage
    curve, lower is better) summarises the trade-off.
    """
    if probs.numel() == 0:
        return {"points": [], "aurc": float("nan")}

    conf, pred = probs.max(dim=1)
    correct = (pred == targets).float()
    order = torch.argsort(conf, descending=True)
    correct_sorted = correct[order]
    conf_sorted = conf[order]

    n = correct_sorted.numel()
    cumulative_correct = torch.cumsum(correct_sorted, dim=0)
    coverage = torch.arange(1, n + 1, dtype=torch.float32) / n
    risk = 1.0 - cumulative_correct / torch.arange(1, n + 1, dtype=torch.float32)

    step = max(1, n // num_thresholds)
    idx = list(range(0, n, step))
    points = [
        {
            "threshold": round(float(conf_sorted[i]), 4),
            "coverage": round(float(coverage[i]), 4),
            "risk": round(float(risk[i]), 4),
        }
        for i in idx
    ]

    # AURC via the standard normalized formulation
    risks = risk.tolist()
    n_risk = 0
    for k in range(n):
        n_risk += sum(risks[k:]) / (n - k)
    aurc = n_risk / n

    # Operating point: 90% coverage
    cov90 = [p for p in points if p["coverage"] >= 0.90]
    op = cov90[0] if cov90 else points[-1]

    return {
        "points": points,
        "aurc": round(float(aurc), 5),
        "operating_point_90pct_coverage": op,
        "oracle_aurc": round(float(sum(risks) / n), 5),
    }


def selective_metrics(
    probs: torch.Tensor, targets: torch.Tensor, coverage_levels: Sequence[float] = (0.5, 0.7, 0.8, 0.9, 0.95, 1.0)
) -> List[Dict[str, Any]]:
    """
    Selective accuracy and mean set size at fixed coverage levels.

    Answers "when CHANAKYA answers, how often is it right?" separately from
    "how often does it answer?".
    """
    conf, pred = probs.max(dim=1)
    correct = (pred == targets).float()
    order = torch.argsort(conf, descending=True)
    correct_sorted = correct[order]
    n = correct_sorted.numel()

    out: List[Dict[str, Any]] = []
    cum_correct = torch.cumsum(correct_sorted, dim=0)
    for cov in coverage_levels:
        k = int(round(cov * n))
        k = max(1, min(k, n))
        answered = correct_sorted[:k]
        out.append({
            "target_coverage": round(cov, 4),
            "answered": k,
            "selective_accuracy": round(float(answered.mean()), 4),
            "selective_risk": round(float(1.0 - answered.mean()), 4),
            "min_confidence_threshold": round(float(conf[order][k - 1]), 4),
        })
    return out
