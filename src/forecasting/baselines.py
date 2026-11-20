"""
CHANAKYA Baselines

Reference models for the comparative study. A single model's accuracy answers
"does CHANAKYA work?"; a comparison answers the question that actually matters:
"does the defense-conditioned formulation buy anything over simpler sequence
predictors?"

All baselines expose the same interface and return a full probability
distribution over the technique vocabulary, so every model is scored on
identical metrics (Top-1, Top-3, Top-5, NLL, Brier, ECE) through identical code.

  1. MostFrequentBaseline  Global marginal of the target technique. The floor:
                          ignores the sequence entirely.
  2. MarkovBaseline       N-gram chain with stupid-backoff. Conditions on the
                          observed sequence but assumes no long-range memory.
  3. GRUBaseline          Unidirectional GRU + softmax, no defense conditioning.
                          Isolates the contribution of the defense term and of
                          bidirectionality.
  4. TIEBaseline          Threat-based Inductive Estimation (Thompson & Katz,
                          CCS 1997): independent per-technique binary experts
                          combined through a Bayesian prior with a noise gate.
                          The non-sequential learned baseline.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.forecasting.calibration import compute_ece

logger = logging.getLogger(__name__)

__all__ = [
    "BaselineModel",
    "MostFrequentBaseline",
    "MarkovBaseline",
    "GRUBaseline",
    "TIEBaseline",
    "build_baselines",
    "evaluate_baseline",
]


class BaselineModel(ABC):
    """Common interface: fit on training records, emit a full distribution."""

    name: str = "baseline"
    description: str = ""
    family: str = "baseline"

    @abstractmethod
    def fit(
        self,
        samples: Sequence[Dict[str, Any]],
        technique_to_idx: Dict[str, int],
        technique_encoder=None,
    ) -> None:
        ...

    @abstractmethod
    def predict_proba(self, encoded_context: List[int]) -> np.ndarray:
        """`encoded_context` is a list of vocabulary indices (padding = 0)."""

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description, "family": self.family}


# --------------------------------------------------------------------------- 1


class MostFrequentBaseline(BaselineModel):
    """
    Predicts the globally most frequent next technique regardless of context.

    Deliberately ignores the sequence: it establishes how much of any reported
    accuracy is explained by the dataset's prior marginal alone.
    """

    name = "Most-Frequent"
    family = "non-sequential, non-learned"

    def __init__(self, num_techniques: int, smoothing: float = 1.0):
        self.num_techniques = num_techniques
        self.smoothing = smoothing
        self.description = (
            "Global marginal of the target technique; ignores the observed sequence."
        )
        self.distribution = np.full(num_techniques, 1.0 / num_techniques)

    def fit(self, samples, technique_to_idx, technique_encoder=None):
        counts = np.full(self.num_techniques, self.smoothing, dtype=np.float64)
        for s in samples:
            idx = technique_to_idx.get(s.get("next_technique"))
            if idx is not None:
                counts[idx] += 1.0
        self.distribution = counts / counts.sum()

    def predict_proba(self, encoded_context):
        return self.distribution.copy()


# --------------------------------------------------------------------------- 2


class MarkovBaseline(BaselineModel):
    """
    Variable-order Markov chain with stupid-backoff smoothing.

    Estimates P(next | last k techniques) for k = n..1, backing off to lower order
    when the higher-order context is unseen and to the unigram marginal beyond
    that. An unseen transition yields the backoff distribution rather than an
    error, so the model always returns a valid distribution.
    """

    name = "Markov (n-gram + backoff)"
    family = "sequential, statistical"

    def __init__(
        self,
        num_techniques: int,
        max_order: int = 3,
        alpha: float = 0.4,
        floor: float = 1e-6,
    ):
        self.num_techniques = num_techniques
        self.max_order = max_order
        self.alpha = alpha
        self.floor = floor
        self.description = (
            f"Variable-order Markov chain up to {max_order}-gram with stupid-backoff "
            f"(alpha={alpha}); conditions on recent context only."
        )
        self.unigram = np.full(num_techniques, 1.0 / max(num_techniques, 1))

    def fit(self, samples, technique_to_idx, technique_encoder=None):
        unigram = np.full(self.num_techniques, self.floor, dtype=np.float64)
        global_counts = np.full(self.num_techniques, 1.0, dtype=np.float64)
        # order_tables[k] maps a k-length context tuple -> conditional distribution
        self.tables: List[Dict[Tuple[int, ...], np.ndarray]] = [dict() for _ in range(self.max_order)]

        for s in samples:
            tgt = technique_to_idx.get(s.get("next_technique"))
            if tgt is None:
                continue
            global_counts[tgt] += 1.0
            unigram[tgt] += 1.0

            if technique_encoder is not None:
                ctx = technique_encoder(s.get("sequence", []))
            else:
                ctx = [technique_to_idx[t] + 1 for t in s.get("sequence", []) if t in technique_to_idx]
            ctx = [c for c in ctx if c != 0]
            if not ctx:
                continue
            for k in range(1, self.max_order + 1):
                if len(ctx) >= k:
                    key = tuple(ctx[-k:])
                    vec = self.tables[k - 1].get(key)
                    if vec is None:
                        vec = np.zeros(self.num_techniques, dtype=np.float64)
                        self.tables[k - 1][key] = vec
                    vec[tgt] += 1.0

        self.unigram = unigram / unigram.sum()
        self.global_distribution = global_counts / global_counts.sum()

        for order in range(self.max_order):
            for key, vec in self.tables[order].items():
                total = vec.sum()
                if total > 0:
                    self.tables[order][key] = vec / total

    def predict_proba(self, encoded_context):
        ctx = [c for c in encoded_context if c != 0]
        if not ctx:
            return self.global_distribution.copy()

        for k in range(min(self.max_order, len(ctx)), 0, -1):
            vec = self.tables[k - 1].get(tuple(ctx[-k:]))
            if vec is not None:
                blended = (1.0 - self.alpha) * vec + self.alpha * self.unigram
                total = blended.sum()
                return blended / total if total > 0 else vec
        return self.unigram.copy()


# --------------------------------------------------------------------------- 3


class _GRUNet(nn.Module):
    """Minimal unidirectional GRU sequence classifier. No defense conditioning."""

    def __init__(self, num_techniques: int, embedding_dim: int = 64, hidden_dim: int = 128,
                 num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(num_techniques + 1, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0, bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, num_techniques)

    def forward(self, x):
        out, _ = self.gru(self.embedding(x))
        return self.fc(out[:, -1, :])


class GRUBaseline(BaselineModel):
    """
    Single-direction GRU with softmax output and no defense conditioning.

    Compared against CHANAKYA-DCF this isolates two changes at once: bidirectionality
    and the defense-conditioning term. `GRUBaseline` is the honest "simple neural
    sequence model" reference.
    """

    name = "GRU"
    family = "sequential, neural"

    def __init__(
        self,
        num_techniques: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        epochs: int = 15,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
        max_context: int = 20,
    ):
        self.num_techniques = num_techniques
        self.max_context = max_context
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.description = (
            f"Unidirectional GRU (hidden={hidden_dim}, layers=1) + softmax; "
            "no defense conditioning."
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[_GRUNet] = None

    def fit(self, samples, technique_to_idx, technique_encoder=None):
        torch.manual_seed(self.seed)
        encode = technique_encoder or (
            lambda ids: [technique_to_idx[t] + 1 for t in ids if t in technique_to_idx]
        )

        xs, ys = [], []
        for s in samples:
            tgt = technique_to_idx.get(s.get("next_technique"))
            if tgt is None:
                continue
            ctx = list(encode(s.get("sequence", [])))
            if len(ctx) > self.max_context:
                ctx = ctx[-self.max_context:]
            while len(ctx) < self.max_context:
                ctx.insert(0, 0)
            xs.append(ctx)
            ys.append(tgt)

        if not xs:
            raise ValueError("GRU baseline received no usable training records")

        x = torch.tensor(xs, dtype=torch.long)
        y = torch.tensor(ys, dtype=torch.long)

        self.model = _GRUNet(self.num_techniques).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        self.model.train()
        n = len(xs)
        for epoch in range(self.epochs):
            perm = torch.randperm(n)
            total, correct, lsum = 0, 0, 0.0
            for i in range(0, n, self.batch_size):
                bidx = perm[i: i + self.batch_size]
                xb, yb = x.to(self.device)[bidx], y.to(self.device)[bidx]
                opt.zero_grad()
                logits = self.model(xb)
                loss = F.cross_entropy(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                lsum += float(loss.item()) * len(bidx)
                correct += int((logits.argmax(-1) == yb).sum())
                total += len(bidx)
            if epoch % 5 == 0 or epoch == self.epochs - 1:
                logger.info(
                    "[GRU] epoch %02d/%02d loss=%.4f train_top1=%.2f%%",
                    epoch + 1, self.epochs, lsum / max(total, 1), 100.0 * correct / max(total, 1),
                )
        self.model.eval()

    def predict_proba(self, encoded_context):
        if self.model is None:
            raise RuntimeError("GRU baseline is not fitted")
        ctx = list(encoded_context)[-self.max_context:]
        while len(ctx) < self.max_context:
            ctx.insert(0, 0)
        with torch.no_grad():
            logits = self.model(torch.tensor([ctx], dtype=torch.long, device=self.device))
            probs = F.softmax(logits, dim=-1).squeeze(0)
        return probs.detach().cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------- 4


class TIEBaseline(BaselineModel):
    """
    Threat-based Inductive Estimation (Thompson & Katz, ACM CCS 1997), adapted to
    next-technique forecasting.

    The original formulation trains independent per-vulnerability binary experts
    and combines them with a prior and a noise gate. The adaptation preserves
    that structure:

      * one linear expert per technique, scored from the context summary
        (bag-of-techniques), each producing an independent P(technique is next)
      * the experts are combined through the empirical prior
      * a noise gate suppresses experts whose signal is below the context's
        mean activity, preventing an arbitrary technique from winning by default

    Crucially it is *non-sequential*: it has no recurrence and no memory of order,
    which is precisely the property being tested against CHANAKYA's BiLSTM.
    """

    name = "TIE-style (non-sequential experts)"
    family = "non-sequential, learned"

    def __init__(
        self,
        num_techniques: int,
        embedding_dim: int = 32,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 1e-2,
        weight_decay: float = 1e-3,
        seed: int = 42,
        noise_gate: bool = True,
    ):
        self.num_techniques = num_techniques
        self.embedding_dim = embedding_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.noise_gate = noise_gate
        self.description = (
            "Independent per-technique binary experts over a bag-of-techniques "
            "context summary, combined with the empirical prior and a noise gate; "
            "non-sequential."
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.expert: Optional[nn.Linear] = None
        self.prior: Optional[np.ndarray] = None

    def fit(self, samples, technique_to_idx, technique_encoder=None):
        torch.manual_seed(self.seed)
        encode = technique_encoder or (
            lambda ids: [technique_to_idx[t] + 1 for t in ids if t in technique_to_idx]
        )
        k = self.num_techniques + 1

        bags, ys = [], []
        prior = np.full(self.num_techniques, 1.0, dtype=np.float64)
        for s in samples:
            tgt = technique_to_idx.get(s.get("next_technique"))
            if tgt is None:
                continue
            ctx = [c for c in encode(s.get("sequence", [])) if c != 0]
            # bag-of-techniques summary: binary presence vector
            bag = np.zeros(k, dtype=np.float32)
            for c in set(ctx):
                bag[c] = 1.0
            bags.append(bag)
            ys.append(tgt)
            prior[tgt] += 1.0

        if not bags:
            raise ValueError("TIE baseline received no usable training records")

        self.prior = prior / prior.sum()
        x = torch.tensor(np.stack(bags), dtype=torch.float32, device=self.device)
        y = torch.tensor(ys, dtype=torch.long, device=self.device)

        # Independent binary experts: output dimension = num_techniques, each unit
        # is a separate (logitically) independent one-vs-rest threat expert.
        self.expert = nn.Linear(k, self.num_techniques).to(self.device)
        opt = torch.optim.AdamW(self.expert.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        lossfn = nn.BCEWithLogitsLoss()

        self.expert.train()
        n = len(ys)
        for epoch in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            total, lsum = 0, 0.0
            for i in range(0, n, self.batch_size):
                bidx = perm[i: i + self.batch_size]
                xb, yb = x[bidx], y[bidx]
                # Multi-label target: only the observed next technique is active.
                tgt = F.one_hot(yb, num_classes=self.num_techniques).float()
                opt.zero_grad()
                logits = self.expert(xb)
                loss = lossfn(logits, tgt)
                loss.backward()
                opt.step()
                lsum += float(loss.item()) * len(bidx)
                total += len(bidx)
            if epoch % 10 == 0 or epoch == self.epochs - 1:
                logger.info("[TIE] epoch %02d/%02d loss=%.4f", epoch + 1, self.epochs, lsum / max(total, 1))
        self.expert.eval()

    def predict_proba(self, encoded_context):
        if self.expert is None or self.prior is None:
            raise RuntimeError("TIE baseline is not fitted")
        ctx = [c for c in encoded_context if c != 0]
        bag = np.zeros(self.num_techniques + 1, dtype=np.float32)
        for c in set(ctx):
            if 0 <= c < len(bag):
                bag[c] = 1.0
        with torch.no_grad():
            logits = self.expert(
                torch.tensor(bag, dtype=torch.float32, device=self.device).unsqueeze(0)
            ).squeeze(0)
        expert_p = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)

        if self.noise_gate:
            # Noise gate: experts that fire on an empty/low-signal context are
            # arbitrary, so suppress them toward the prior.
            if len(ctx) == 0:
                return self.prior.copy()
            mean_signal = float(expert_p.mean())
            gate = expert_p > mean_signal
            if gate.sum() == 0:
                return self.prior.copy()
            mixed = np.where(gate, expert_p, self.prior)
        else:
            mixed = expert_p

        total = mixed.sum()
        if total <= 0:
            return self.prior.copy()
        mixed = mixed / total
        # Blend with the prior so the combination is a proper Bayesian mix.
        out = 0.7 * mixed + 0.3 * self.prior
        return out / out.sum()


# --------------------------------------------------------------------------- registry


def build_baselines(
    num_techniques: int,
    include_gru: bool = True,
    include_tie: bool = True,
    gru_epochs: int = 15,
    tie_epochs: int = 30,
    seed: int = 42,
    max_context: int = 20,
) -> List[BaselineModel]:
    """Instantiate the baseline suite."""
    models: List[BaselineModel] = [
        MostFrequentBaseline(num_techniques),
        MarkovBaseline(num_techniques),
    ]
    if include_gru:
        models.append(GRUBaseline(num_techniques, epochs=gru_epochs, seed=seed, max_context=max_context))
    if include_tie:
        models.append(TIEBaseline(num_techniques, epochs=tie_epochs, seed=seed))
    return models


@torch.no_grad()
def _noop():
    return None


def evaluate_baseline(
    model: BaselineModel,
    samples: Sequence[Dict[str, Any]],
    indices: Sequence[int],
    technique_to_idx: Dict[str, int],
    max_context: int = 20,
) -> Dict[str, Any]:
    """
    Score a baseline on a held-out index set using the same metrics as the main model.
    """
    def encode(ids: Sequence[str]) -> List[int]:
        ctx = [technique_to_idx[t] + 1 for t in ids if t in technique_to_idx]
        if len(ctx) > max_context:
            ctx = ctx[-max_context:]
        return ctx

    n = len(indices)
    if n == 0:
        return {"num_samples": 0}

    probs = np.zeros((n, len(technique_to_idx)), dtype=np.float64)
    targets = np.zeros(n, dtype=np.int64)
    ok = 0
    for row, i in enumerate(indices):
        s = samples[i]
        tgt = technique_to_idx.get(s.get("next_technique"))
        if tgt is None:
            continue
        targets[row] = tgt
        probs[row] = model.predict_proba(encode(s.get("sequence", [])))
        ok += 1

    if ok == 0:
        return {"num_samples": 0}

    probs = np.clip(probs[:ok], 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    targets_t = torch.tensor(targets[:ok], dtype=torch.long)
    probs_t = torch.tensor(probs, dtype=torch.float32)

    top1 = float((probs_t.argmax(dim=1) == targets_t).float().mean())
    k3 = min(3, probs_t.shape[1])
    k5 = min(5, probs_t.shape[1])
    top3 = float(probs_t.topk(k3, dim=1).indices.eq(targets_t.unsqueeze(1)).any(dim=1).float().mean())
    top5 = float(probs_t.topk(k5, dim=1).indices.eq(targets_t.unsqueeze(1)).any(dim=1).float().mean())
    nll = float(F.nll_loss(torch.log(probs_t), targets_t))
    brier = float(((probs_t - F.one_hot(targets_t, num_classes=probs_t.shape[1]).float()) ** 2).sum(dim=1).mean())
    ece, _, _, _ = compute_ece(probs_t, targets_t)

    return {
        "model": model.name,
        "family": model.family,
        "num_samples": ok,
        "top_1_accuracy": round(100.0 * top1, 2),
        "top_3_accuracy": round(100.0 * top3, 2),
        "top_5_accuracy": round(100.0 * top5, 2),
        "nll": round(nll, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
    }
