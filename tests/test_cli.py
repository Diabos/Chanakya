"""
Tests for CLI Command Handler and Interface Components
"""

import pytest
from pathlib import Path

from src.config import KnowledgeConfig, ForecastConfig
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.forecasting.predict import ForecastEngine
from src.forecasting.counterfactual import CounterfactualEngine
from src.attack.incident_state import IncidentState
from src.cli.commands import CommandHandler


@pytest.fixture
def cli_setup():
    k_cfg = KnowledgeConfig()
    attack = AttackKnowledge(k_cfg.attack_catalog_path)
    defense = DefenseKnowledge(k_cfg.defense_catalog_path)
    f_cfg = ForecastConfig()
    forecast = ForecastEngine(f_cfg.model_path, attack)
    cf = CounterfactualEngine(forecast, defense, attack)
    state = IncidentState()
    handler = CommandHandler(state, attack, defense, forecast, cf)
    return handler, state


def test_command_help(cli_setup):
    handler, _ = cli_setup
    res = handler.execute("/help")
    assert res is True


def test_command_status(cli_setup):
    handler, state = cli_setup
    state.add_observation(raw_text="Test", technique_ids=["T1078"], technique_names=["Valid Accounts"])
    res = handler.execute("/status")
    assert res is True


def test_command_defenses(cli_setup):
    handler, _ = cli_setup
    res = handler.execute("/defenses")
    assert res is True


def test_command_timeline(cli_setup):
    handler, state = cli_setup
    state.add_observation(raw_text="Phishing", technique_ids=["T1566"], technique_names=["Phishing"])
    res = handler.execute("/timeline")
    assert res is True


def test_command_forecast(cli_setup):
    handler, state = cli_setup
    state.add_observation(raw_text="Login", technique_ids=["T1078"], technique_names=["Valid Accounts"])
    res = handler.execute("/forecast 3")
    assert res is True


def test_command_counterfactual(cli_setup):
    handler, state = cli_setup
    state.add_observation(raw_text="Login", technique_ids=["T1078"], technique_names=["Valid Accounts"])
    res = handler.execute("/counterfactual isolate_host")
    assert res is True


def test_command_brief(cli_setup):
    handler, state = cli_setup
    state.add_observation(raw_text="Login", technique_ids=["T1078"], technique_names=["Valid Accounts"])
    res = handler.execute("/brief")
    assert res is True


def test_command_reset(cli_setup):
    handler, state = cli_setup
    state.add_observation(raw_text="Login", technique_ids=["T1078"], technique_names=["Valid Accounts"])
    assert len(state.observed_techniques) == 1
    res = handler.execute("/reset")
    assert res is True
    assert len(state.observed_techniques) == 0


def test_command_exit(cli_setup):
    handler, _ = cli_setup
    res = handler.execute("/exit")
    assert res is False
