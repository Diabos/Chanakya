"""
CHANAKYA-DCF Forecasting Model

LSTM-based sequence model for predicting next adversary techniques
given a sequence of observed MITRE ATT&CK technique IDs.

This is the SPECIALIST ML MODEL — it produces numerical probabilities.
The LLM MUST NOT invent these numbers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from typing import Dict, List, Optional, Tuple


class ChanakyaDCFModel(nn.Module):
    """
    CHANAKYA Defense-Conditioned Forecasting Model

    Architecture:
      - Technique embedding layer
      - Bidirectional LSTM for sequence encoding
      - Optional defense conditioning (concatenated to hidden state)
      - Fully connected output layer producing technique probabilities

    Input: Sequence of technique indices [t1, t2, ..., tn]
    Output: Probability distribution over all known techniques
    """

    def __init__(
        self,
        num_techniques: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_defenses: int = 0,
        defense_dim: int = 16,
    ):
        super().__init__()
        self.num_techniques = num_techniques
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_defenses = num_defenses

        # Technique embedding
        self.technique_embedding = nn.Embedding(
            num_techniques + 1,  # +1 for padding
            embedding_dim,
            padding_idx=0,
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )

        # Defense conditioning (optional)
        fc_input_dim = hidden_dim * 2  # bidirectional
        if num_defenses > 0:
            self.defense_embedding = nn.Embedding(num_defenses + 1, defense_dim)
            fc_input_dim += defense_dim

        # Output layers
        self.fc1 = nn.Linear(fc_input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_techniques)

        # Layer normalization for stability
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        technique_seq: torch.Tensor,
        defense_id: Optional[torch.Tensor] = None,
        seq_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            technique_seq: (batch_size, seq_len) - indices of observed techniques
            defense_id: (batch_size,) - optional defense condition index
            seq_lengths: (batch_size,) - actual sequence lengths

        Returns:
            logits: (batch_size, num_techniques) - raw scores (pre-softmax)
        """
        # Embed techniques
        embedded = self.technique_embedding(technique_seq)  # (B, L, E)

        # Right-padded batches use packed sequences so padding never changes the
        # recurrent state. Legacy callers may omit lengths; derive them safely.
        if seq_lengths is None:
            # Kept solely for explicitly-versioned legacy checkpoints trained
            # with left padding and un-packed recurrent inference.
            _, (h_n, _) = self.lstm(embedded)
        else:
            seq_lengths = seq_lengths.to(technique_seq.device).clamp(min=1, max=technique_seq.size(1))
            packed = pack_padded_sequence(
                embedded, seq_lengths.detach().cpu(), batch_first=True, enforce_sorted=False
            )
            _, (h_n, _) = self.lstm(packed)

        # Use the final hidden states from both directions
        # h_n shape: (num_layers * 2, B, H)
        h_forward = h_n[-2]  # Last forward layer
        h_backward = h_n[-1]  # Last backward layer
        h_combined = torch.cat([h_forward, h_backward], dim=1)  # (B, 2*H)

        # Defense conditioning: if model has defense conditioning, always concatenate (0 = baseline / no defense)
        if self.num_defenses > 0:
            if defense_id is None:
                defense_id = torch.zeros(technique_seq.size(0), dtype=torch.long, device=technique_seq.device)
            defense_emb = self.defense_embedding(defense_id)  # (B, D)
            h_combined = torch.cat([h_combined, defense_emb], dim=1)

        # Output layers
        out = self.fc1(h_combined)
        out = self.layer_norm(out)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.fc2(out)

        return logits

    def predict_proba(
        self,
        technique_seq: torch.Tensor,
        defense_id: Optional[torch.Tensor] = None,
        seq_lengths: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Predict probability distribution over next techniques.

        Args:
            technique_seq: Input sequence
            defense_id: Optional defense condition
            temperature: Softmax temperature (higher = more uniform)

        Returns:
            probabilities: (batch_size, num_techniques)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(technique_seq, defense_id, seq_lengths)
            probabilities = F.softmax(logits / temperature, dim=-1)
        return probabilities


class ChanakyaGRUModel(nn.Module):
    """Defense-conditioned GRU with the same inference contract as the BiLSTM."""

    def __init__(self, num_techniques: int, embedding_dim: int = 64,
                 hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.3,
                 num_defenses: int = 0, defense_dim: int = 16, **_: object):
        super().__init__()
        self.num_techniques, self.num_defenses = num_techniques, num_defenses
        self.technique_embedding = nn.Embedding(num_techniques + 1, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0)
        self.defense_embedding = nn.Embedding(num_defenses + 1, defense_dim) if num_defenses > 0 else None
        input_dim = hidden_dim + (defense_dim if self.defense_embedding else 0)
        self.fc1, self.layer_norm = nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        self.dropout, self.fc2 = nn.Dropout(dropout), nn.Linear(hidden_dim, num_techniques)

    def forward(self, technique_seq: torch.Tensor, defense_id: Optional[torch.Tensor] = None,
                seq_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if seq_lengths is None:
            seq_lengths = technique_seq.ne(0).sum(dim=1)
        lengths = seq_lengths.to(technique_seq.device).clamp(min=1, max=technique_seq.size(1))
        embedded = self.technique_embedding(technique_seq)
        packed = pack_padded_sequence(embedded, lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        representation = h_n[-1]
        if self.defense_embedding is not None:
            if defense_id is None:
                defense_id = torch.zeros(technique_seq.size(0), dtype=torch.long, device=technique_seq.device)
            representation = torch.cat([representation, self.defense_embedding(defense_id)], dim=1)
        return self.fc2(self.dropout(F.relu(self.layer_norm(self.fc1(representation)))))

    def predict_proba(self, technique_seq: torch.Tensor, defense_id: Optional[torch.Tensor] = None,
                      seq_lengths: Optional[torch.Tensor] = None, temperature: float = 1.0) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return F.softmax(self(technique_seq, defense_id, seq_lengths) / temperature, dim=-1)


class ChanakyaTransformerModel(nn.Module):
    """Native PyTorch Transformer encoder that masks right-padding tokens."""

    def __init__(self, num_techniques: int, embedding_dim: int = 64,
                 hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.3,
                 num_defenses: int = 0, defense_dim: int = 16, max_seq_length: int = 20,
                 num_heads: int = 4, feedforward_dim: Optional[int] = None, **_: object):
        super().__init__()
        if embedding_dim % num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.num_techniques, self.num_defenses = num_techniques, num_defenses
        self.technique_embedding = nn.Embedding(num_techniques + 1, embedding_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_length, embedding_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=num_heads,
            dim_feedforward=feedforward_dim or hidden_dim * 2,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.defense_embedding = nn.Embedding(num_defenses + 1, defense_dim) if num_defenses > 0 else None
        input_dim = embedding_dim + (defense_dim if self.defense_embedding else 0)
        self.fc1, self.layer_norm = nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        self.dropout, self.fc2 = nn.Dropout(dropout), nn.Linear(hidden_dim, num_techniques)

    def forward(self, technique_seq: torch.Tensor, defense_id: Optional[torch.Tensor] = None,
                seq_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch, width = technique_seq.shape
        if seq_lengths is None:
            seq_lengths = technique_seq.ne(0).sum(dim=1)
        lengths = seq_lengths.to(technique_seq.device).clamp(min=1, max=width)
        positions = torch.arange(width, device=technique_seq.device).unsqueeze(0).expand(batch, -1)
        padding_mask = technique_seq.eq(0)
        encoded = self.transformer(
            self.technique_embedding(technique_seq) + self.position_embedding(positions),
            src_key_padding_mask=padding_mask,
        )
        # Select the final valid token for each independently right-padded row.
        representation = encoded[torch.arange(batch, device=technique_seq.device), lengths - 1]
        if self.defense_embedding is not None:
            if defense_id is None:
                defense_id = torch.zeros(batch, dtype=torch.long, device=technique_seq.device)
            representation = torch.cat([representation, self.defense_embedding(defense_id)], dim=1)
        return self.fc2(self.dropout(F.relu(self.layer_norm(self.fc1(representation)))))

    def predict_proba(self, technique_seq: torch.Tensor, defense_id: Optional[torch.Tensor] = None,
                      seq_lengths: Optional[torch.Tensor] = None, temperature: float = 1.0) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return F.softmax(self(technique_seq, defense_id, seq_lengths) / temperature, dim=-1)


class ModelConfig:
    """Configuration for the CHANAKYA-DCF model."""

    def __init__(
        self,
        num_techniques: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_defenses: int = 12,
        defense_dim: int = 16,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        max_seq_length: int = 20,
        epochs: int = 50,
        architecture: str = "bilstm",
        num_heads: int = 4,
        feedforward_dim: Optional[int] = None,
        checkpoint_version: int = 2,
        preprocessing_version: str = "right_pad_packed_v2",
    ):
        self.num_techniques = num_techniques
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.num_defenses = num_defenses
        self.defense_dim = defense_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.epochs = epochs
        self.architecture = architecture
        self.num_heads = num_heads
        self.feedforward_dim = feedforward_dim
        self.checkpoint_version = checkpoint_version
        self.preprocessing_version = preprocessing_version

    def to_dict(self) -> Dict:
        return vars(self)

    @staticmethod
    def from_dict(d: Dict) -> "ModelConfig":
        return ModelConfig(**d)


def build_forecasting_model(config: ModelConfig) -> nn.Module:
    """Build a model from a versioned architecture configuration.

    Missing ``architecture`` in legacy checkpoints resolves to ``bilstm``.
    """
    architecture = getattr(config, "architecture", "bilstm").lower()
    kwargs = {
        "num_techniques": config.num_techniques,
        "embedding_dim": config.embedding_dim,
        "hidden_dim": config.hidden_dim,
        "num_layers": config.num_layers,
        "dropout": config.dropout,
        "num_defenses": config.num_defenses,
        "defense_dim": config.defense_dim,
        "max_seq_length": config.max_seq_length,
        "num_heads": config.num_heads,
        "feedforward_dim": config.feedforward_dim,
    }
    if architecture == "bilstm":
        return ChanakyaDCFModel(**{k: v for k, v in kwargs.items() if k in {
            "num_techniques", "embedding_dim", "hidden_dim", "num_layers", "dropout", "num_defenses", "defense_dim"
        }})
    if architecture == "gru":
        return ChanakyaGRUModel(**kwargs)
    if architecture == "transformer":
        return ChanakyaTransformerModel(**kwargs)
    raise ValueError(f"Unsupported forecasting architecture: {architecture}")
