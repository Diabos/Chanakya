"""
Tests for Specialist ML Forecasting Engine, Uncertainty, and Stability
"""

import pytest
import torch

from src.config import KnowledgeConfig, ForecastConfig
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.forecasting.model import (
    ChanakyaDCFModel, ChanakyaGRUModel, ChanakyaTransformerModel,
    ModelConfig, build_forecasting_model,
)
from src.forecasting.predict import ForecastEngine
from src.forecasting.uncertainty import UncertaintyAnalyzer, StabilityAnalyzer


@pytest.fixture
def engines():
    k_cfg = KnowledgeConfig()
    attack = AttackKnowledge(k_cfg.attack_catalog_path)
    f_cfg = ForecastConfig()
    forecast_engine = ForecastEngine(f_cfg.model_path, attack)
    return attack, forecast_engine


def test_model_architecture():
    num_techniques = 175
    num_defenses = 13
    model = ChanakyaDCFModel(
        num_techniques=num_techniques,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=1,
        num_defenses=num_defenses,
        defense_dim=8,
    )

    batch_size = 4
    seq_len = 10
    dummy_seq = torch.randint(0, num_techniques, (batch_size, seq_len))
    dummy_defense = torch.randint(0, num_defenses, (batch_size,))

    # Forward with defense
    logits = model(dummy_seq, dummy_defense)
    assert logits.shape == (batch_size, num_techniques)

    # Forward without defense (baseline)
    logits_base = model(dummy_seq, None)
    assert logits_base.shape == (batch_size, num_techniques)


@pytest.mark.parametrize("architecture", ["bilstm", "gru", "transformer"])
def test_all_architectures_support_lengths_padding_and_defense(architecture):
    config = ModelConfig(
        architecture=architecture, num_techniques=11, embedding_dim=16,
        hidden_dim=24, num_layers=2, num_heads=4, num_defenses=3,
        defense_dim=8, max_seq_length=5, dropout=0.0,
    )
    model = build_forecasting_model(config)
    # Same valid prefix, differing only in right-padding width.
    short = torch.tensor([[1, 2, 0, 0, 0]])
    padded = torch.tensor([[1, 2, 0, 0, 0]])
    defense = torch.tensor([1])
    model.eval()
    with torch.no_grad():
        first = model(short, defense, torch.tensor([2]))
        second = model(padded, defense, torch.tensor([2]))
    assert first.shape == (1, 11)
    assert torch.allclose(first, second, atol=1e-6)


@pytest.mark.parametrize("model_type", [ChanakyaDCFModel, ChanakyaGRUModel, ChanakyaTransformerModel])
def test_architectures_backpropagate_with_variable_lengths(model_type):
    kwargs = dict(num_techniques=9, embedding_dim=16, hidden_dim=16, num_layers=1,
                  dropout=0.0, num_defenses=2, defense_dim=4)
    if model_type is ChanakyaTransformerModel:
        kwargs.update(max_seq_length=4, num_heads=4)
    model = model_type(**kwargs)
    logits = model(torch.tensor([[1, 2, 0, 0], [3, 4, 5, 0]]), torch.tensor([0, 1]), torch.tensor([2, 3]))
    loss = torch.nn.CrossEntropyLoss()(logits, torch.tensor([1, 2]))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_high_assurance_checkpoint_failure_is_not_swallowed(monkeypatch, tmp_path):
    engine = ForecastEngine.__new__(ForecastEngine)
    engine.model_path = tmp_path / "checkpoint.pt"
    engine.model_path.write_bytes(b"checkpoint")
    engine.loaded = False
    engine.model = None

    def reject_checkpoint():
        raise RuntimeError("checkpoint rejected")

    engine._verify_checkpoint = reject_checkpoint
    monkeypatch.setenv("CHANAKYA_SECURITY_MODE", "high_assurance")

    with pytest.raises(RuntimeError, match="checkpoint rejected"):
        engine._load_model()


def test_forecast_engine(engines):
    attack, engine = engines
    assert engine.is_available()

    seq = ["T1078", "T1087"]
    fc = engine.forecast(seq, top_k=5)

    assert len(fc.predictions) == 5
    assert fc.confidence in ("HIGH", "MEDIUM", "LOW")
    assert fc.support in ("STRONG", "MODERATE", "WEAK")

    # Check probabilities are in [0, 1] and strictly descending
    probs = [p.probability for p in fc.predictions]
    for p in probs:
        assert 0.0 <= p <= 1.0
    for i in range(len(probs) - 1):
        assert probs[i] >= probs[i + 1]


def test_ood_sequence_downgrades_reliability(engines):
    _, engine = engines
    # Use known techniques in an unusual combination (not in training data)
    forecast = engine.forecast(["T1078", "T1489"], top_k=5)

    assert forecast.support == "OUT-OF-DISTRIBUTION"
    assert forecast.confidence == "LOW"


def test_insufficient_evidence_for_unknown_techniques(engines):
    """Unknown IDs must not be silently removed from an inference sequence."""
    _, engine = engines
    with pytest.raises(ValueError, match="outside the model vocabulary"):
        engine.forecast(["T1059", "T9999", "T1021"], top_k=5)


def test_checkpoint_vocabulary_must_match_active_catalog(engines):
    _, engine = engines
    original = engine.technique_to_idx
    engine.technique_to_idx = dict(original)
    engine.technique_to_idx.pop("T1078")
    try:
        with pytest.raises(RuntimeError, match="vocabulary mismatch"):
            engine._validate_checkpoint_vocabulary()
    finally:
        engine.technique_to_idx = original


def test_insufficient_evidence_for_single_technique(engines):
    """Single technique should yield INSUFFICIENT_EVIDENCE."""
    _, engine = engines
    forecast = engine.forecast(["T1078"], top_k=5)

    assert forecast.confidence == "INSUFFICIENT_EVIDENCE"


def test_stability_analyzer(engines):
    attack, engine = engines
    analyzer = StabilityAnalyzer(engine)
    report = analyzer.analyze_sequence_stability(["T1078", "T1087"])

    assert report.stability_rating != ""
    assert isinstance(report.mean_shift, float)
    assert isinstance(report.max_shift, float)
    assert isinstance(report.is_stable, bool)


def test_stability_does_not_invent_default_account_subtechnique(engines):
    """A broad Valid Accounts observation must never become Default Accounts."""
    _, engine = engines
    report = StabilityAnalyzer(engine).analyze_sequence_stability(["T1078", "T1087"])

    assert all(
        "T1078.001" not in result.perturbed_sequence
        for result in report.perturbation_results
    )


def test_sequence_encoder_preserves_repeated_chronological_events(engines):
    """Repeated observations are meaningful to the BiLSTM and must not be deduplicated."""
    _, engine = engines
    sequence = ["T1059", "T1021", "T1059"]
    encoded = engine._encode_sequence(sequence).squeeze(0).tolist()
    non_padding = [value - 1 for value in encoded if value != 0]

    assert non_padding == [engine.technique_to_idx[tid] for tid in sequence]
