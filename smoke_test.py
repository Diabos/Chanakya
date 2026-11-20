"""
CHANAKYA Complete System Smoke Test

Validates all subsystems end-to-end:
1. MITRE ATT&CK Knowledge Catalog
2. D3FEND Defensive Interventions Catalog
3. Specialist ML Forecasting Model (PyTorch)
4. Counterfactual Simulation & Defense Response Fingerprint (DRF)
5. Numerical Uncertainty & Stability Quantification
6. Agent Orchestration, Natural Language Parsing, & Brief Generation
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Ensure stdout supports unicode on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.config import PROJECT_ROOT, KnowledgeConfig, ForecastConfig
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.forecasting.predict import ForecastEngine
from src.forecasting.counterfactual import CounterfactualEngine
from src.forecasting.uncertainty import StabilityAnalyzer
from src.attack.incident_state import IncidentState
from src.agent.orchestrator import ChanakyaOrchestrator


def run_smoke_test():
    print("=" * 70)
    print("CHANAKYA SYSTEM SMOKE TEST")
    print("=" * 70)

    # Measured properties that are reported rather than asserted. They must not
    # be folded into the pass banner, but they also must not be hidden.
    findings = []

    # 1. Knowledge Catalogs
    print("[1/6] Loading Knowledge Catalogs...")
    k_cfg = KnowledgeConfig()
    attack_knowledge = AttackKnowledge(k_cfg.attack_catalog_path)
    defense_knowledge = DefenseKnowledge(k_cfg.defense_catalog_path)
    print(f"  ✔ ATT&CK Techniques: {len(attack_knowledge.techniques)}")
    print(f"  ✔ D3FEND Defenses:    {len(defense_knowledge.defenses)}")
    assert len(attack_knowledge.techniques) >= 100, "Attack techniques catalog too small"
    assert len(defense_knowledge.defenses) >= 10, "Defense catalog too small"

    # 2. Forecasting Engine
    print("\n[2/6] Initializing Specialist ML Forecasting Engine...")
    f_cfg = ForecastConfig()
    forecast_engine = ForecastEngine(
        model_path=f_cfg.model_path,
        attack_knowledge=attack_knowledge,
    )
    print(f"  ✔ Model loaded: {forecast_engine.is_available()}")
    assert forecast_engine.is_available(), "Forecasting engine failed to load weights"

    test_seq = ["T1078", "T1087"]
    forecast = forecast_engine.forecast(test_seq, top_k=5)
    print(f"  ✔ Forecast on {test_seq}:")
    for p in forecast.predictions:
        print(f"      • {p.technique_id:<8} {p.technique_name:<28} {p.probability*100:5.1f}% [{p.tactic}]")
    print(f"  ✔ Confidence: {forecast.confidence} | Support: {forecast.support}")
    assert len(forecast.predictions) == 5, "Expected 5 predictions"

    # 3. Counterfactual Engine & DRF
    print("\n[3/6] Testing Counterfactual Simulation & Defense Response Fingerprint...")
    cf_engine = CounterfactualEngine(forecast_engine, defense_knowledge, attack_knowledge)
    cf_result = cf_engine.simulate_defense(test_seq, defense_id="isolate_host")
    fp = cf_result.fingerprint
    print(f"  ✔ Simulated Defense: {cf_result.defense.name}")
    print(f"  ✔ DRF Net Risk Effect:       {fp.net_effect*100:+.2f}%")
    print(f"  ✔ DRF Total Suppressed Mass:          {fp.total_decrease*100:.2f}%")
    print(f"  ✔ DRF Redistributed Probability Mass: {fp.total_increase*100:+.2f}%")
    print(f"  ✔ DRF Intervention Sensitivity:       {fp.effectiveness_score*100:.2f}%")
    assert len(fp.shifts) > 0, "No probability shifts calculated"

    # 4. Uncertainty & Stability Analysis
    #    Reported, not asserted: this is a measured property of the model, not a
    #    functional check. Printing a checkmark beside `is_stable == False` would
    #    read as a pass when the model in fact reported itself as sensitive.
    print("\n[4/6] Running Stability Analysis...")
    stability_analyzer = StabilityAnalyzer(forecast_engine)
    report = stability_analyzer.analyze_sequence_stability(test_seq)
    print(f"  • Stability Rating: {report.stability_rating}")
    print(f"  • Mean Shift:       {report.mean_shift*100:.2f}%")
    print(f"  • Max Shift:        {report.max_shift*100:.2f}%")
    print(f"  • Robust:           {report.is_stable}")
    if not report.is_stable:
        findings.append(
            f"stability analysis rated the forecast unstable on {test_seq} "
            f"(max shift {report.max_shift*100:.2f}%)"
        )
        print(
            "    ^ informational finding: the model is sensitive to this input.\n"
            "      Expected on a short prefix; see MODEL_CARD limitations item 4."
        )

    # 5. Agent Orchestrator & Conversational Understanding
    print("\n[5/6] Testing Agent Orchestration Loop (Natural Language)...")
    incident_state = IncidentState()
    orchestrator = ChanakyaOrchestrator(
        incident_state=incident_state,
        attack_knowledge=attack_knowledge,
        defense_knowledge=defense_knowledge,
        forecast_engine=forecast_engine,
        counterfactual_engine=cf_engine,
        ollama_client=None,  # test standalone mode
    )

    analyst_input = "The attacker compromised an employee account and started enumerating domain users."
    response = orchestrator.process_message(analyst_input)
    print("  ✔ Agent text output:\n" + "-" * 40)
    for line in response.text.splitlines()[:12]:
        print(f"    {line}")
    print("    ...")
    print("-" * 40)
    assert len(response.extracted_techniques) >= 2, "Failed to extract techniques"
    extracted_ids = [t["technique_id"] for t in response.extracted_techniques]
    print(f"  ✔ Extracted Techniques: {extracted_ids}")
    assert "T1078" in extracted_ids, "Expected T1078 (Valid Accounts) in extractions"
    assert "T1087" in extracted_ids, "Expected T1087 (Account Discovery) in extractions"

    # 6. What-if query & Incident Brief
    print("\n[6/6] Testing Conversational Counterfactual Query & Executive Brief...")
    whatif_response = orchestrator.process_message("What happens if we isolate the compromised host?")
    assert whatif_response.counterfactual is not None, "Expected counterfactual in response"
    print("  ✔ What-if handled cleanly.")

    brief_response = orchestrator.process_message("brief")
    assert "CHANAKYA INCIDENT BRIEF" in brief_response.text, "Executive brief format missing"
    print("  ✔ Executive brief generated cleanly.")

    print("\n" + "=" * 70)
    print("ALL 6 SUB-SYSTEM SMOKE TESTS PASSED")
    if findings:
        print("=" * 70)
        print(f"{len(findings)} INFORMATIONAL FINDING(S) - subsystems work, but:")
        for finding in findings:
            print(f"  - {finding}")
    else:
        print("=" * 70)


if __name__ == "__main__":
    run_smoke_test()
