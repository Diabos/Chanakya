"""
CHANAKYA-DCF Prediction Engine

Wraps the trained Bidirectional LSTM model for inference.
Produces structured forecast results with:
- Calibrated probability distributions via optimal temperature scaling
- Complete 175-element probability vectors for full-distribution counterfactuals
- Empirical transition support & OOD detection via HistoricalSupportEngine
- Confidence rankings and Shannon entropy
"""

import math
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.config import PROJECT_ROOT
from src.forecasting.model import ChanakyaDCFModel, ModelConfig, build_forecasting_model
from src.forecasting.support import HistoricalSupportEngine, SequenceSupportReport
from src.knowledge.attack import AttackKnowledge

logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    """A single technique prediction."""
    rank: int
    technique_id: str
    technique_name: str
    probability: float
    tactic: str


@dataclass
class Forecast:
    """Complete forecast output."""
    predictions: List[ForecastResult]
    confidence: str  # "HIGH", "MEDIUM", "LOW", "INSUFFICIENT_EVIDENCE"
    support: str  # "STRONG", "MODERATE", "WEAK", "OUT-OF-DISTRIBUTION"
    input_techniques: List[str]
    temperature: float
    is_counterfactual: bool
    defense_applied: Optional[str]
    full_probabilities: Optional[List[float]] = None  # Complete 175-element distribution
    raw_logits: Optional[List[float]] = None
    support_report: Optional[SequenceSupportReport] = None

    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Convert predictions to list of dicts for storage."""
        return [
            {
                "rank": p.rank,
                "technique_id": p.technique_id,
                "technique_name": p.technique_name,
                "probability": round(p.probability, 4),
                "tactic": p.tactic,
            }
            for p in self.predictions
        ]


class ForecastEngine:
    """
    The CHANAKYA forecasting engine.
    Loads the trained model and provides inference capabilities.
    """

    def __init__(
        self,
        model_path: str,
        attack_knowledge: AttackKnowledge,
        data_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.attack = attack_knowledge
        self.model_path = Path(model_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model: Optional[ChanakyaDCFModel] = None
        self.config: Optional[ModelConfig] = None
        self.technique_to_idx: Dict[str, int] = {}
        self.idx_to_technique: Dict[int, str] = {}
        self.defense_to_idx: Dict[str, int] = {}
        self.optimal_temperature: float = 1.0
        self.preprocessing_version: str = "legacy_left_pad_v1"
        self.checkpoint_version: int = 1
        self.loaded = False

        # Historical transition support engine
        resolved_data_path = data_path
        if resolved_data_path is None:
            # Enforce training-only corpus to prevent test data leakage
            train_corpus = PROJECT_ROOT / "data" / "chanakya_dcf_train.json"
            if train_corpus.exists():
                resolved_data_path = str(train_corpus)
            else:
                default_data = PROJECT_ROOT / "data" / "chanakya_dcf_8318.json"
                if default_data.exists():
                    resolved_data_path = str(default_data)
        self.support_engine = HistoricalSupportEngine(resolved_data_path)

        self._load_model()

    def _verify_checkpoint(self):
        """Verify checkpoint integrity before loading.

        Loads the associated manifest (model_path + '.manifest.json') if present
        and verifies the SHA-256 hash of the checkpoint file. This prevents
        loading tampered or corrupted checkpoints.

        In high-assurance mode (CHANAKYA_SECURITY_MODE=high_assurance), missing
        or invalid manifests cause a hard failure rather than a warning.
        """
        import os
        high_assurance = os.environ.get("CHANAKYA_SECURITY_MODE", "standard") == "high_assurance"

        manifest_path = self.model_path.with_suffix(self.model_path.suffix + '.manifest.json')
        if not manifest_path.exists():
            if high_assurance:
                raise RuntimeError(
                    f"High-assurance mode requires manifest for {self.model_path}. "
                    "Run 'python -m src.forecasting.train' to generate a manifest, "
                    "or set CHANAKYA_SECURITY_MODE=standard to allow unverified loads."
                )
            logger.warning(
                f"No manifest found for {self.model_path}. "
                "Skipping hash verification. Run 'python -m src.forecasting.train' "
                "to generate a manifest with the current checkpoint."
            )
            return

        import hashlib
        import json
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        expected_hash = manifest.get("checkpoint_sha256")
        if not expected_hash:
            logger.warning("Manifest missing 'checkpoint_sha256'; skipping verification")
            return

        # Compute actual hash
        sha256 = hashlib.sha256()
        with open(self.model_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                sha256.update(chunk)
        actual_hash = sha256.hexdigest()

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Checkpoint hash mismatch! Expected {expected_hash[:16]}..., "
                f"got {actual_hash[:16]}... Checkpoint may be corrupted or tampered."
            )
        logger.info(f"Checkpoint verified: {actual_hash[:16]}...")

    def _load_model(self):
        """Load the trained model from disk."""
        if not self.model_path.exists():
            logger.warning(
                f"Model file not found: {self.model_path}. "
                "Forecasting will be unavailable until model is trained."
            )
            return

        try:
            # Verify checkpoint integrity before loading
            self._verify_checkpoint()
            
            checkpoint = torch.load(
                self.model_path, map_location=self.device, weights_only=True
            )

            self.config = ModelConfig.from_dict(checkpoint["config"])
            self.technique_to_idx = checkpoint["technique_to_idx"]
            self._validate_checkpoint_vocabulary()
            self.idx_to_technique = {v: k for k, v in self.technique_to_idx.items()}
            self.defense_to_idx = checkpoint.get("defense_to_idx", {})
            self.optimal_temperature = float(checkpoint.get("optimal_temperature", 1.0))
            self.preprocessing_version = checkpoint.get("preprocessing_version", "legacy_left_pad_v1")
            self.checkpoint_version = int(checkpoint.get("checkpoint_version", 1))
            if self.preprocessing_version not in {"legacy_left_pad_v1", "right_pad_packed_v2"}:
                raise RuntimeError(f"Unsupported checkpoint preprocessing version: {self.preprocessing_version}")

            # Legacy checkpoints omit architecture and resolve to the original
            # BiLSTM via ModelConfig's backwards-compatible default.
            self.model = build_forecasting_model(self.config)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self.device)
            self.model.eval()
            self.loaded = True
            logger.info(f"Model loaded from {self.model_path} (Calibrated Temp: {self.optimal_temperature:.3f})")
        except Exception as e:
            if os.environ.get("CHANAKYA_SECURITY_MODE", "standard") == "high_assurance":
                raise
            logger.error(f"Failed to load model: {e}", exc_info=True)
            self.loaded = False

    def is_available(self) -> bool:
        """Check if the forecasting engine is ready."""
        return self.loaded and self.model is not None

    def _validate_checkpoint_vocabulary(self) -> None:
        """Reject a checkpoint whose class order differs from the active catalog."""
        expected_mapping = self.attack.get_technique_id_to_index()
        if self.technique_to_idx != expected_mapping:
            missing = sorted(set(expected_mapping) - set(self.technique_to_idx))
            extra = sorted(set(self.technique_to_idx) - set(expected_mapping))
            raise RuntimeError(
                "Checkpoint ATT&CK vocabulary mismatch with active catalog: "
                f"missing={missing[:5]}, extra={extra[:5]}."
            )
        if self.config is None or self.config.num_techniques != len(expected_mapping):
            raise RuntimeError(
                "Checkpoint technique-class count does not match the active ATT&CK "
                f"catalog ({len(expected_mapping)})."
            )

    def validate_defense_vocabulary(self, defense_ids: List[str]) -> None:
        """Reject a model/catalog defense mismatch before any simulation runs."""
        if not self.is_available():
            return
        catalog_ids = set(defense_ids)
        model_ids = set(self.defense_to_idx)
        if catalog_ids != model_ids:
            raise RuntimeError(
                "Checkpoint defense vocabulary mismatch with active catalog: "
                f"missing={sorted(catalog_ids - model_ids)}, "
                f"extra={sorted(model_ids - catalog_ids)}."
            )
        if any(index <= 0 for index in self.defense_to_idx.values()):
            raise RuntimeError("Checkpoint defense vocabulary uses reserved baseline index 0.")

    def _encode_sequence(self, technique_ids: List[str]) -> torch.Tensor:
        """Convert technique IDs to model input tensor."""
        unknown_ids = [tid for tid in technique_ids if tid not in self.technique_to_idx]
        if unknown_ids:
            raise ValueError(
                "Cannot forecast with technique IDs outside the model vocabulary: "
                f"{unknown_ids}."
            )
        indices = []
        for tid in technique_ids:
            indices.append(self.technique_to_idx[tid] + 1)  # +1 for padding offset

        if not indices:
            raise ValueError("Cannot forecast from an empty technique sequence.")

        max_len = self.config.max_seq_length if self.config else 20
        if len(indices) > max_len:
            indices = indices[-max_len:]
        if self.preprocessing_version == "legacy_left_pad_v1":
            indices = [0] * (max_len - len(indices)) + indices
        else:
            indices.extend([0] * (max_len - len(indices)))

        return torch.tensor([indices], dtype=torch.long, device=self.device)

    def predict_distribution(
        self,
        technique_ids: List[str],
        defense_id: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Produce complete, calibrated probability distribution across ALL techniques.
        Shape: (num_techniques,)
        """
        if not self.is_available():
            raise RuntimeError("Forecasting model is not loaded")

        temp = temperature if temperature is not None else self.optimal_temperature
        seq_tensor = self._encode_sequence(technique_ids)
        seq_lengths = seq_tensor.ne(0).sum(dim=1) if self.preprocessing_version == "right_pad_packed_v2" else None

        defense_tensor = None
        if defense_id is not None:
            defense_tensor = torch.tensor([defense_id], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(seq_tensor, defense_tensor, seq_lengths)
            probs = F.softmax(logits / temp, dim=-1).squeeze(0)

        return probs

    def forecast(
        self,
        technique_ids: List[str],
        top_k: int = 5,
        temperature: Optional[float] = None,
        defense_id: Optional[int] = None,
        is_counterfactual: bool = False,
        defense_name: Optional[str] = None,
    ) -> Forecast:
        """
        Produce a forecast given observed techniques.
        """
        if not self.is_available():
            raise RuntimeError("Forecasting model is not loaded")

        temp = temperature if temperature is not None else self.optimal_temperature
        probs = self.predict_distribution(technique_ids, defense_id=defense_id, temperature=temp)

        # Get top-k predictions
        top_probs, top_indices = torch.topk(probs, min(top_k, len(probs)))

        predictions = []
        for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
            idx_val = idx.item()
            tid = self.idx_to_technique.get(idx_val, f"T_UNK_{idx_val}")
            tech = self.attack.get_technique(tid)
            tactic = self.attack.get_tactic_name(tid) if tech else "Unknown"

            predictions.append(ForecastResult(
                rank=rank,
                technique_id=tid,
                technique_name=tech.name if tech else "Unknown",
                probability=float(prob.item()),
                tactic=tactic,
            ))

        # Real historical support evidence
        support_rep = self.support_engine.evaluate_support(technique_ids)
        confidence = self._assess_confidence(probs, technique_ids, support_rep)

        return Forecast(
            predictions=predictions,
            confidence=confidence,
            support=support_rep.support_level,
            input_techniques=technique_ids,
            temperature=temp,
            is_counterfactual=is_counterfactual,
            defense_applied=defense_name,
            full_probabilities=probs.tolist(),
            support_report=support_rep,
        )

    def _assess_confidence(
        self,
        probs: torch.Tensor,
        technique_ids: List[str],
        support_rep: SequenceSupportReport,
    ) -> str:
        """
        Assess forecast confidence based on:
        - Distribution entropy
        - Top probability magnitude
        - Empirical historical support / OOD status
        - Minimum evidence threshold (abstain if insufficient)
        """
        # INSUFFICIENT_EVIDENCE: too few techniques to form a meaningful sequence
        if len(technique_ids) < 2:
            return "INSUFFICIENT_EVIDENCE"

        # INSUFFICIENT_EVIDENCE: all techniques are unmapped/unknown
        mapped_count = sum(1 for t in technique_ids if t in self.technique_to_idx)
        if mapped_count == 0:
            return "INSUFFICIENT_EVIDENCE"

        # INSUFFICIENT_EVIDENCE: extremely flat distribution (model has no opinion)
        entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
        max_entropy = math.log(len(probs)) if len(probs) > 0 else 1.0
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 1.0
        if normalized_entropy > 0.95:
            return "INSUFFICIENT_EVIDENCE"

        if support_rep.is_ood:
            return "LOW"

        top_prob = probs.max().item()

        # Score incorporating empirical support
        support_score = 0.8 if support_rep.support_level == "STRONG" else (0.5 if support_rep.support_level == "MODERATE" else 0.2)
        score = (1 - normalized_entropy) * 0.35 + top_prob * 0.35 + support_score * 0.30

        if score > 0.60:
            return "HIGH"
        elif score > 0.35:
            return "MEDIUM"
        else:
            return "LOW"

    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata."""
        if not self.loaded:
            return {"status": "not_loaded", "path": str(self.model_path)}
        return {
            "status": "loaded",
            "path": str(self.model_path),
            "device": str(self.device),
            "num_techniques": self.config.num_techniques if self.config else 0,
            "hidden_dim": self.config.hidden_dim if self.config else 0,
            "num_layers": self.config.num_layers if self.config else 0,
            "vocabulary_size": len(self.technique_to_idx),
            "optimal_temperature": round(self.optimal_temperature, 4),
            "checkpoint_version": self.checkpoint_version,
            "preprocessing_version": self.preprocessing_version,
            "num_defenses": len(self.defense_to_idx),
        }
