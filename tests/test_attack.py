"""
Tests for ATT&CK Knowledge, D3FEND Defenses, and Incident State Management
"""

import pytest
from pathlib import Path

from src.config import PROJECT_ROOT, KnowledgeConfig
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.attack.attck_validator import AttackValidator
from src.attack.parser import AttackParser
from src.attack.incident_state import IncidentState, Observation, ForecastRecord


@pytest.fixture
def knowledge():
    k_cfg = KnowledgeConfig()
    attack = AttackKnowledge(k_cfg.attack_catalog_path)
    defense = DefenseKnowledge(k_cfg.defense_catalog_path)
    return attack, defense


def test_attack_catalog_loading(knowledge):
    attack, _ = knowledge
    assert len(attack.techniques) >= 150
    assert attack.is_valid_technique("T1078")
    assert attack.is_valid_technique("T1087")
    assert not attack.is_valid_technique("T9999")

    tech = attack.get_technique("T1078")
    assert tech is not None
    assert tech.name == "Valid Accounts"


def test_defense_catalog_loading(knowledge):
    _, defense = knowledge
    assert len(defense.defenses) >= 10
    mfa = defense.get_defense("enable_mfa")
    assert mfa is not None
    assert "T1078" in mfa.mitigates_techniques

    revoke = defense.get_defense("revoke_tokens")
    assert revoke is not None
    assert revoke.d3fend_id == "D3-ANCI"
    assert revoke.d3fend_name == "Authentication Cache Invalidation"


def test_attack_validator(knowledge):
    attack, _ = knowledge
    validator = AttackValidator(attack)

    text = "The attacker used compromised employee credentials and ran whoami."
    results = validator.extract_all(text)
    tech_ids = [r.technique_id for r in results]

    assert "T1078" in tech_ids or "T1033" in tech_ids
    for r in results:
        assert attack.is_valid_technique(r.technique_id)
        assert r.verified is True


def test_security_event_extraction_keeps_multiple_events_at_one_timestamp(knowledge):
    attack, _ = knowledge
    parser = AttackParser(attack)
    events = parser.extract_security_events(
        "At 08:42, a privileged domain account authenticated and PowerShell executed an encoded command."
    )

    assert {event["event_type"] for event in events} == {
        "privileged_account_authentication",
        "encoded_powershell_execution",
    }


def test_incident_state():
    state = IncidentState()
    assert state.incident_id != ""

    obs = state.add_observation(
        raw_text="Found web shell",
        technique_ids=["T1505"],
        technique_names=["Server Software Component"],
    )
    assert "T1505" in state.observed_techniques
    assert len(state.observations) == 1

    state.add_forecast(
        input_techniques=["T1505"],
        predictions=[{"technique_id": "T1059", "technique_name": "Command Line", "probability": 0.65}],
        confidence="HIGH",
        support="STRONG",
    )
    assert len(state.forecasts) == 1

    summary = state.get_status_summary()
    assert summary["observed_techniques_count"] == 1
    assert "T1505" in summary["observed_techniques"]

    brief = state.generate_brief()
    assert "CHANAKYA INCIDENT BRIEF" in brief
    assert "T1505" in brief
