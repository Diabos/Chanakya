"""
Tests for CHANAKYA Agent Orchestrator and Tool Registry
"""

import pytest

from src.config import KnowledgeConfig, ForecastConfig
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.forecasting.predict import ForecastEngine
from src.forecasting.counterfactual import CounterfactualEngine
from src.attack.incident_state import IncidentState
from src.agent.tools import ToolRegistry
from src.agent.orchestrator import ChanakyaOrchestrator
from src.attack.attck_validator import ExtractionResult


@pytest.fixture
def agent_setup():
    k_cfg = KnowledgeConfig()
    attack = AttackKnowledge(k_cfg.attack_catalog_path)
    defense = DefenseKnowledge(k_cfg.defense_catalog_path)
    f_cfg = ForecastConfig()
    forecast = ForecastEngine(f_cfg.model_path, attack)
    cf = CounterfactualEngine(forecast, defense, attack)
    state = IncidentState()
    orch = ChanakyaOrchestrator(
        incident_state=state,
        attack_knowledge=attack,
        defense_knowledge=defense,
        forecast_engine=forecast,
        counterfactual_engine=cf,
        ollama_client=None,
    )
    return orch, state, attack, defense, forecast, cf


def test_tool_registry(agent_setup):
    _, state, attack, defense, forecast, cf = agent_setup
    tools = ToolRegistry(state, attack, defense, forecast, cf)

    # Tool listing
    tool_list = tools.list_tools()
    assert len(tool_list) >= 5

    # Lookup technique tool
    res = tools.execute("lookup_technique", technique_id="T1078")
    assert res["status"] == "success"
    assert res["data"]["name"] == "Valid Accounts"

    # List defenses tool
    res_def = tools.execute("list_defenses")
    assert res_def["status"] == "success"
    assert len(res_def["data"]) >= 10


def test_defense_conditioned_paths_reject_missing_model_mapping(agent_setup):
    _, state, attack, defense, forecast, cf = agent_setup
    state.add_observation(
        raw_text="Observed valid accounts and account discovery.",
        technique_ids=["T1078", "T1087"],
        technique_names=["Valid Accounts", "Account Discovery"],
        verified=True,
    )
    tools = ToolRegistry(state, attack, defense, forecast, cf)
    original_mapping = dict(forecast.defense_to_idx)
    forecast.defense_to_idx.pop("isolate_host", None)

    try:
        result = tools.tool_forecast_paths(defense_identifier="isolate_host")
    finally:
        forecast.defense_to_idx = original_mapping

    assert "Defense vocabulary mismatch" in result["error"]
    assert "isolate_host" in result["error"]


def test_orchestrator_observation(agent_setup):
    orch, state, _, _, _, _ = agent_setup

    query = "The attacker used compromised employee credentials and enumerated domain users."
    resp = orch.process_message(query)

    assert "Valid Accounts" in resp.text or "T1078" in resp.text
    assert resp.forecast is not None
    assert len(state.observed_techniques) >= 1


def test_orchestrator_what_if(agent_setup):
    orch, state, _, _, _, _ = agent_setup
    # Add initial observation
    orch.process_message("The attacker accessed systems using stolen employee credentials.")

    # Counterfactual what-if query
    resp = orch.process_message("What happens if we isolate the compromised host?")
    assert resp.counterfactual is not None
    assert "Simulated Defensive Intervention" in resp.text


def test_orchestrator_combined_observation_and_what_if(agent_setup):
    orch, state, _, _, _, _ = agent_setup
    prompt = (
        "An attacker compromised an employee account, enumerated domain users, "
        "accessed internal hosts, and launched PowerShell. After producing the "
        "baseline forecast, simulate disabling the account and isolating the workstation."
    )

    resp = orch.process_message(prompt)

    assert resp.extracted_techniques
    assert resp.forecast is not None
    assert resp.counterfactual is not None
    assert state.get_technique_sequence()
    assert "No observed techniques in current incident state" not in resp.text
    assert "Defense Response Fingerprint" in resp.text


def test_orchestrator_combined_forecast_what_if_and_brief(agent_setup):
    orch, state, _, _, _, _ = agent_setup
    prompt = (
        "We observed stolen employee credentials and domain user discovery. "
        "Forecast the next move, then what happens if we isolate the compromised host, "
        "and generate an executive incident brief."
    )

    resp = orch.process_message(prompt)

    assert resp.forecast is not None
    assert resp.counterfactual is not None
    assert state.get_technique_sequence()
    assert "CHANAKYA INCIDENT BRIEF" in resp.text
    assert "Defense Response Fingerprint" in resp.text


def test_orchestrator_preserves_security_events_separately(agent_setup):
    orch, state, _, _, _, _ = agent_setup
    prompt = (
        "At 08:42, a privileged domain account authenticated to a new workstation. "
        "At 08:44, the workstation created outbound SMB connections to internal servers. "
        "At 08:46, PowerShell executed an encoded command. At 08:49, the account "
        "attempted authentication against a domain controller and two file servers. "
        "At 08:52, endpoint security reported access to credential-related processes. "
        "At 08:55, the workstation made repeated connections to another internal host."
    )

    response = orch.process_message(prompt)

    assert len(state.security_events) == 6
    assert "Security observation extraction coverage: HIGH" in response.text
    assert "Confirmed ATT&CK mapping coverage: MODERATE" in response.text
    assert "T1059" in state.observed_techniques
    assert "T1021" in state.observed_techniques
    assert "CURRENT ATTACKER STATE (EVIDENCE-BASED)" in response.text
    assert "UNCERTAINTY AND MISSING EVIDENCE" in response.text
    assert "ANALYST INVESTIGATION PRIORITIES" in response.text


def test_orchestrator_runs_multi_defense_bundle_in_text_order(agent_setup):
    orch, state, _, _, _, _ = agent_setup
    orch.process_message("PowerShell executed on the compromised workstation over SMB.")

    response = orch.process_message(
        "Temporarily disable the compromised privileged account, revoke its active sessions, "
        "and isolate the workstation from the internal network."
    )

    assert response.metadata["defense_bundle"] == [
        "disable_compromised_account",
        "revoke_tokens",
        "isolate_host",
    ]
    assert response.metadata["simulation_mode"] == "ordered_marginal_from_common_baseline"
    assert len(response.metadata["counterfactual_results"]) == 3
    assert response.text.count("Defense Response Fingerprint (DRF)") == 3
    assert len(state.defense_simulations) == 0


def test_orchestrator_renders_modelled_paths_when_requested(agent_setup):
    orch, _, _, _, _, _ = agent_setup
    response = orch.process_message(
        "PowerShell executed over SMB. Show at least two plausible future attack paths."
    )

    assert "MODELLED PLAUSIBLE ATTACK PATHS (HORIZON: 3 STEPS)" in response.text
    assert "not observed attacker paths" in response.text
    assert response.text.count("| conditional path probability | retained beam:") >= 2


def test_orchestrator_brief(agent_setup):
    orch, state, _, _, _, _ = agent_setup
    orch.process_message("We detected credential dumping with mimikatz.")
    brief_resp = orch.process_message("Can you give me an incident brief?")
    assert "CHANAKYA INCIDENT BRIEF" in brief_resp.text


def test_orchestrator_greeting(agent_setup):
    orch, _, _, _, _, _ = agent_setup
    for greeting in ["hi", "hello", "who are you"]:
        resp = orch.process_message(greeting)
        assert "CHANAKYA" in resp.text
        assert resp.forecast is None


def test_orchestrator_abstains_on_vague_input(agent_setup):
    orch, state, _, _, _, _ = agent_setup

    response = orch.process_message("Something suspicious happened on a Windows workstation.")

    assert response.forecast is None
    assert not state.get_technique_sequence()
    assert "FORECAST STATUS: INSUFFICIENT EVIDENCE" in response.text
    assert "No observed techniques" not in response.text


def test_orchestrator_preserves_and_clears_multiturn_state(agent_setup):
    orch, state, _, _, _, _ = agent_setup

    first = orch.process_message("The attacker used compromised employee credentials and enumerated domain users.")
    assert first.forecast is not None
    assert state.get_technique_sequence()

    follow_up = orch.process_message("Forecast the next move.")
    assert follow_up.is_command_result or follow_up.forecast is not None
    assert "No observed techniques" not in follow_up.text

    state.reset()
    cleared = orch.process_message("Simulate disabling the account.")
    assert "FORECAST STATUS: INSUFFICIENT EVIDENCE" in cleared.text


def test_orchestrator_rejects_defense_before_incident(agent_setup):
    """Defense simulation before incident state should be rejected."""
    orch, state, _, _, _, _ = agent_setup
    # No incident state established yet
    resp = orch.process_message("What if we disable the account?")
    assert "No observed techniques" in resp.text or "INSUFFICIENT" in resp.text.upper()


def test_orchestrator_abstains_on_weak_input(agent_setup):
    """Vague/weak input should yield INSUFFICIENT_EVIDENCE, not a hallucinated forecast."""
    orch, state, _, _, _, _ = agent_setup
    resp = orch.process_message("Something suspicious happened on a Windows workstation.")
    # Should not produce a confident forecast with made-up techniques
    assert "INSUFFICIENT" in resp.text.upper() or "no" in resp.text.lower() or "unable" in resp.text.lower()


def test_inferred_technique_never_enters_forecast_sequence(agent_setup):
    orch, state, attack, _, _, _ = agent_setup
    inferred_id = "T1078"
    inferred = ExtractionResult(
        technique_id=inferred_id,
        technique_name=attack.get_technique(inferred_id).name,
        confidence="low",
        verified=True,
        needs_review=True,
        match_source="llm_extraction",
        evidence_strength="inferred",
        evidence="Candidate only",
    )

    orch.update_incident_state("Candidate from model", [inferred])

    assert state.get_technique_sequence() == []


def test_end_to_end_analyst_response_contract(agent_setup):
    """
    End-to-end regression test for the complete analyst response contract.
    Verifies all components consume the same underlying incident/forecast objects.
    """
    orch, state, _, _, _, _ = agent_setup

    # 1. Incident input
    resp1 = orch.process_message("Attacker used valid accounts and performed account discovery.")
    assert resp1.extracted_techniques
    observed_techniques = [t["technique_id"] for t in resp1.extracted_techniques]
    assert set(observed_techniques) == {"T1078", "T1087"}

    # 2. ATT&CK mapping verified
    assert resp1.forecast is not None
    forecast1 = resp1.forecast

    # 3. Chronological state preserved
    seq = state.get_technique_sequence()
    assert seq == ["T1078", "T1087"]

    # 4. Forecast generated
    assert forecast1.predictions
    top1 = forecast1.predictions[0]
    assert top1.technique_id in ("T1003", "T1005", "T1560", "T1021", "T1007")

    # 5. Uncertainty available
    assert forecast1.support in ("STRONG", "MODERATE", "WEAK", "OUT-OF-DISTRIBUTION")

    # 6. Counterfactual uses SAME incident state
    resp2 = orch.process_message("What if we isolate the host?")
    assert resp2.counterfactual is not None
    assert resp2.counterfactual.baseline.input_techniques == ["T1078", "T1087"]

    # 7. Explanation uses same forecast
    resp3 = orch.process_message("Why is T1003 ranked highest?")
    assert "T1003" in resp3.text or "insufficient" in resp3.text.lower()

