"""
Tests for Counterfactual Engine and Defense Response Fingerprint (DRF)
"""

import pytest

from src.config import KnowledgeConfig, ForecastConfig
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.forecasting.predict import ForecastEngine
from src.forecasting.counterfactual import CounterfactualEngine


@pytest.fixture
def setup_cf():
    k_cfg = KnowledgeConfig()
    attack = AttackKnowledge(k_cfg.attack_catalog_path)
    defense = DefenseKnowledge(k_cfg.defense_catalog_path)
    f_cfg = ForecastConfig()
    forecast_engine = ForecastEngine(f_cfg.model_path, attack)
    cf_engine = CounterfactualEngine(forecast_engine, defense, attack)
    return cf_engine, defense


def test_counterfactual_simulation(setup_cf):
    cf_engine, defense = setup_cf
    assert cf_engine.is_available()

    seq = ["T1078", "T1087"]
    res = cf_engine.simulate_defense(seq, defense_id="isolate_host")

    assert res.baseline is not None
    assert res.counterfactual is not None
    assert res.fingerprint is not None
    assert res.defense.defense_id == "isolate_host"

    fp = res.fingerprint
    assert len(fp.shifts) > 0
    assert isinstance(fp.net_effect, float)
    assert isinstance(fp.total_decrease, float)
    assert isinstance(fp.total_increase, float)
    assert 0.0 <= fp.effectiveness_score <= 1.0


def test_multiple_defenses(setup_cf):
    cf_engine, defense = setup_cf
    seq = ["T1566", "T1059"]

    for def_id in ["enable_mfa", "isolate_host", "block_c2_domains"]:
        res = cf_engine.simulate_defense(seq, defense_id=def_id)
        assert res.defense.defense_id == def_id
        assert len(res.counterfactual.predictions) > 0


def test_missing_model_defense_mapping_fails_explicitly(setup_cf):
    cf_engine, _ = setup_cf
    original_mapping = dict(cf_engine.forecast_engine.defense_to_idx)
    cf_engine.forecast_engine.defense_to_idx.pop("isolate_host", None)

    try:
        with pytest.raises(ValueError, match="Defense vocabulary mismatch"):
            cf_engine.simulate_defense(["T1078", "T1087"], defense_id="isolate_host")
    finally:
        cf_engine.forecast_engine.defense_to_idx = original_mapping


def test_counterfactual_initialization_rejects_catalog_model_mismatch(setup_cf):
    cf_engine, defense = setup_cf
    engine = cf_engine.forecast_engine
    original_mapping = dict(engine.defense_to_idx)
    engine.defense_to_idx.pop("isolate_host", None)

    try:
        with pytest.raises(RuntimeError, match="Checkpoint defense vocabulary mismatch"):
            CounterfactualEngine(engine, defense, cf_engine.attack)
    finally:
        engine.defense_to_idx = original_mapping
