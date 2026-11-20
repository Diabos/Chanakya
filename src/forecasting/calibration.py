"""
CHANAKYA Model Calibration Engine

Implements post-hoc temperature scaling (Guo et al., 2017) to produce
strictly calibrated probability distributions for adversary technique predictions.
Computes Expected Calibration Error (ECE) and Multi-Class Brier Score.
"""

import math
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np


@dataclass
class CalibrationMetrics:
    """Metrics quantifying prediction calibration quality."""
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    optimal_temperature: float
    bin_accuracies: List[float]
    bin_confidences: List[float]
    bin_counts: List[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ece_before": round(self.ece_before, 4),
            "ece_after": round(self.ece_after, 4),
            "ece_reduction_pct": round(((self.ece_before - self.ece_after) / max(self.ece_before, 1e-8)) * 100, 2),
            "brier_before": round(self.brier_before, 4),
            "brier_after": round(self.brier_after, 4),
            "optimal_temperature": round(self.optimal_temperature, 4),
            "num_bins": len(self.bin_accuracies),
        }


def compute_ece(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 10) -> Tuple[float, List[float], List[float], List[int]]:
    """
    Computes Expected Calibration Error (ECE) across confidence bins.

    ECE = sum_m (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(targets)

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    bin_accs = []
    bin_confs = []
    bin_sizes = []

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
        prop_in_bin = in_bin.float().mean().item()

        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean().item()
            avg_confidence_in_bin = confidences[in_bin].mean().item()
            ece += abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

            bin_accs.append(round(accuracy_in_bin, 4))
            bin_confs.append(round(avg_confidence_in_bin, 4))
            bin_sizes.append(int(in_bin.sum().item()))
        else:
            bin_accs.append(0.0)
            bin_confs.append(round((bin_lower.item() + bin_upper.item()) / 2, 4))
            bin_sizes.append(0)

    return ece, bin_accs, bin_confs, bin_sizes


def compute_brier_score(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Computes multi-class Brier score:
    Brier = (1/N) * sum_n sum_k (probs_nk - y_nk)^2
    """
    num_classes = probs.size(1)
    one_hot = F.one_hot(targets, num_classes=num_classes).float()
    brier = torch.mean(torch.sum((probs - one_hot) ** 2, dim=1)).item()
    return float(brier)


class TemperatureScaler(nn.Module):
    """
    Learns optimal temperature T > 0 on validation set logits using NLL loss.
    Calibrated probabilities are given by: Softmax(Logits / T).
    """

    def __init__(self, initial_temp: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * initial_temp)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scales logits by temperature."""
        temp = self.temperature.clamp(min=0.05, max=10.0)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_targets: torch.Tensor, max_iter: int = 50) -> CalibrationMetrics:
        """
        Optimizes temperature parameter using L-BFGS optimizer.
        """
        device = val_logits.device
        self.to(device)

        # Baseline metrics (T=1.0)
        probs_before = F.softmax(val_logits, dim=1)
        ece_before, _, _, _ = compute_ece(probs_before, val_targets)
        brier_before = compute_brier_score(probs_before, val_targets)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.LBFGS([self.temperature], lr=0.01, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            loss = criterion(self.forward(val_logits), val_targets)
            loss.backward()
            return loss

        optimizer.step(closure)

        # Metrics after calibration
        with torch.no_grad():
            scaled_logits = self.forward(val_logits)
            probs_after = F.softmax(scaled_logits, dim=1)
            ece_after, bin_accs, bin_confs, bin_sizes = compute_ece(probs_after, val_targets)
            brier_after = compute_brier_score(probs_after, val_targets)

        optimal_temp = float(self.temperature.item())

        return CalibrationMetrics(
            ece_before=float(ece_before),
            ece_after=float(ece_after),
            brier_before=float(brier_before),
            brier_after=float(brier_after),
            optimal_temperature=optimal_temp,
            bin_accuracies=bin_accs,
            bin_confidences=bin_confs,
            bin_counts=bin_sizes,
        )
