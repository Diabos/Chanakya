"""
CHANAKYA Agent Tools

Provides deterministic tools for the agent to interface with:
1. Forecasting Engine (specialist ML model)
2. Counterfactual Engine (defense simulation & DRF)
3. ATT&CK and D3FEND Knowledge Repositories
4. Incident State Manager
5. Stability Analysis Engine
"""

from typing import Any, Callable, Dict, List, Optional
import json
import logging
from dataclasses import dataclass

from src.attack.incident_state import IncidentState
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.forecasting.predict import ForecastEngine, Forecast
from src.forecasting.counterfactual import CounterfactualEngine, CounterfactualResult
from src.forecasting.uncertainty import StabilityAnalyzer
from src.forecasting.paths import forecast_paths
from src.forecasting.faithfulness import faithfulness_report
from src.forecasting.uncertainty_sets import quantify_forecast_uncertainty
from src.cti.index import ATTckIndex

logger = logging.getLogger(__name__)


@dataclass
class ToolDefinition:
    """Metadata and execution function for an agent tool."""
    name: str
    description: str
    parameters: Dict[str, Any]
    func: Callable[..., Any]


class ToolRegistry:
    """
    Registry for tools available to the CHANAKYA agent.
    Maintains clean boundaries between deterministic operations and the LLM.
    """

    def __init__(
        self,
        incident_state: IncidentState,
        attack_knowledge: AttackKnowledge,
        defense_knowledge: DefenseKnowledge,
        forecast_engine: Optional[ForecastEngine] = None,
        counterfactual_engine: Optional[CounterfactualEngine] = None,
    ):
        self.incident_state = incident_state
        self.attack_knowledge = attack_knowledge
        self.defense_knowledge = defense_knowledge
        self.forecast_engine = forecast_engine
        self.counterfactual_engine = counterfactual_engine
        self.stability_analyzer = StabilityAnalyzer(forecast_engine) if forecast_engine else None
        # Real CTI lookup is optional: a missing corpus must not break the agent.
        self.cti_index = ATTckIndex.lazy_default()

        self._tools: Dict[str, ToolDefinition] = {}
        self._register_default_tools()

    def _register_default_tools(self):
        """Register the built-in system tools."""

        # 1. Forecast Tool
        self.register(
            name="run_forecast",
            description="Run the specialist ML forecasting model on observed techniques to predict next attacker moves.",
            parameters={
                "type": "object",
                "properties": {
                    "top_k": {"type": "integer", "description": "Number of predictions to return", "default": 5, "minimum": 1, "maximum": 20},
                    "temperature": {"type": "number", "description": "Softmax temperature", "default": 1.0, "minimum": 0.1, "maximum": 5.0}
                }
            },
            func=self.tool_run_forecast,
        )

        # 2. Counterfactual Simulation Tool
        self.register(
            name="simulate_defense",
            description="Simulate a defensive intervention and calculate the Defense Response Fingerprint (DRF).",
            parameters={
                "type": "object",
                "properties": {
                    "defense_identifier": {"type": "string", "description": "Defense ID (e.g., DEF-01) or name (e.g., 'Revoke Credentials')"}
                },
                "required": ["defense_identifier"]
            },
            func=self.tool_simulate_defense,
        )

        # 3. ATT&CK Technique Lookup Tool
        self.register(
            name="lookup_technique",
            description="Look up MITRE ATT&CK technique details, tactics, and descriptions.",
            parameters={
                "type": "object",
                "properties": {
                    "technique_id": {"type": "string", "description": "MITRE ATT&CK technique ID (e.g. T1078)"}
                },
                "required": ["technique_id"]
            },
            func=self.tool_lookup_technique,
        )

        # 4. Defense Lookup Tool
        self.register(
            name="lookup_defense",
            description="Look up D3FEND-aligned defensive intervention details and mitigated techniques.",
            parameters={
                "type": "object",
                "properties": {
                    "defense_id": {"type": "string", "description": "Defense ID or keyword (e.g. DEF-01 or MFA)"}
                },
                "required": ["defense_id"]
            },
            func=self.tool_lookup_defense,
        )

        # 5. List Defenses Tool
        self.register(
            name="list_defenses",
            description="List all available defensive interventions in the catalog.",
            parameters={"type": "object", "properties": {}},
            func=self.tool_list_defenses,
        )

        # 6. Stability Analysis Tool
        self.register(
            name="check_stability",
            description="Analyze the numerical stability of the forecast under input perturbations.",
            parameters={"type": "object", "properties": {}},
            func=self.tool_check_stability,
        )

        # 7. Get Incident Status
        self.register(
            name="get_incident_status",
            description="Retrieve the current incident state, observed techniques, and active defenses.",
            parameters={"type": "object", "properties": {}},
            func=self.tool_get_incident_status,
        )

        # 8. Multi-step Attack Path Forecast
        self.register(
            name="forecast_paths",
            description=(
                "Beam-search the specialist model to forecast plausible multi-step "
                "attack paths, not just the single next technique."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "horizon": {"type": "integer", "description": "Steps ahead to forecast (1-5)", "default": 3, "minimum": 1, "maximum": 5},
                    "beam_width": {"type": "integer", "description": "Candidate paths retained per step", "default": 4, "minimum": 1, "maximum": 8},
                    "defense_identifier": {
                        "type": "string",
                        "description": "Optional defense to apply as a counterfactual condition",
                    },
                },
            },
            func=self.tool_forecast_paths,
        )

        # 9. Explanation Faithfulness Audit
        self.register(
            name="audit_explanation",
            description=(
                "Ablate each observed technique and measure which ones actually "
                "influence the forecast, so a claimed explanation can be checked."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "claimed_factors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "ATT&CK IDs the explanation claims are influential",
                    },
                    "target_technique": {
                        "type": "string",
                        "description": "Technique to audit (defaults to the model's top-1 prediction)",
                    },
                    "tolerance": {"type": "number", "description": "Minimum probability change to count as influential", "default": 0.01},
                },
                "required": ["claimed_factors"],
            },
            func=self.tool_audit_explanation,
        )

        # 10. ATT&CK Evidence Actor Profile
        self.register(
            name="lookup_actor",
            description=(
                "Retrieve the ATT&CK-evidence-based profile for a threat actor: "
                "documented techniques, tactic distribution, and evidence years."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "actor": {"type": "string", "description": "Actor name fragment (e.g. 'APT29', 'ransomware')"}
                },
                "required": ["actor"],
            },
            func=self.tool_lookup_actor,
        )

        # 11. Model Uncertainty / Conformal Prediction
        self.register(
            name="quantify_uncertainty",
            description=(
                "Quantify forecast uncertainty with a conformal prediction set and "
                "report whether the top-1 answer is confident enough to act on."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target_coverage": {
                        "type": "number",
                        "description": "Guaranteed coverage level (0.5-0.99)",
                        "default": 0.9,
                        "minimum": 0.5,
                        "maximum": 0.99,
                    }
                },
            },
            func=self.tool_quantify_uncertainty,
        )

        # 12. Forecast Explanation (for "why" questions)
        self.register(
            name="explain_forecast",
            description=(
                "Explain the current forecast: why the model predicts certain techniques "
                "given the observed incident. Includes model sensitivity (faithfulness) "
                "evidence showing which observed factors actually drive the prediction."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target_technique": {
                        "type": "string",
                        "description": "Specific technique to explain (defaults to top-1 prediction)",
                    }
                },
            },
            func=self.tool_explain_forecast,
        )

        # 13. Incident Brief Generation
        self.register(
            name="generate_brief",
            description=(
                "Generate a concise incident brief for the security team including "
                "observed techniques, current forecast, confidence levels, and any "
                "counterfactual analyses performed."
            ),
            parameters={
                "type": "object",
                "properties": {},
            },
            func=self.tool_generate_brief,
        )

    def register(self, name: str, description: str, parameters: Dict[str, Any], func: Callable[..., Any]):
        """Register a new tool."""
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            func=func,
        )

    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        """Get a tool definition by name."""
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        """List all tool signatures for LLM tool calling."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
            }
            for t in self._tools.values()
        ]

    def execute(self, name: str, **kwargs) -> Dict[str, Any]:
        """Execute a tool safely and return structured output."""
        if name not in self._tools:
            return {"status": "error", "message": f"Tool '{name}' not found."}
        try:
            result = self._tools[name].func(**kwargs)
            return {"status": "success", "data": result}
        except Exception as e:
            logger.error(f"Error executing tool '{name}': {e}", exc_info=True)
            return {"status": "error", "message": str(e)}

    # Tool Implementations

    def tool_run_forecast(self, top_k: int = 5, temperature: float = 1.0) -> Dict[str, Any]:
        """Run ML forecast on observed techniques."""
        if not self.forecast_engine or not self.forecast_engine.is_available():
            return {
                "error": "Forecasting model is not loaded. Train or load the model first."
            }

        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            return {
                "error": "No observed techniques registered in current incident state."
            }

        forecast = self.forecast_engine.forecast(
            technique_ids=techniques,
            top_k=top_k,
            temperature=temperature,
        )

        # Record in incident state
        pred_dicts = forecast.to_dict_list()
        self.incident_state.add_forecast(
            input_techniques=techniques,
            predictions=pred_dicts,
            confidence=forecast.confidence,
            support=forecast.support,
            is_counterfactual=False,
        )

        return {
            "predictions": pred_dicts,
            "confidence": forecast.confidence,
            "support": forecast.support,
            "input_techniques": techniques,
            "temperature": temperature,
        }

    def tool_simulate_defense(self, defense_identifier: str) -> Dict[str, Any]:
        """Simulate a defensive intervention."""
        if not self.counterfactual_engine or not self.counterfactual_engine.is_available():
            return {
                "error": "Counterfactual engine is not available (forecasting model not loaded)."
            }

        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            return {
                "error": "No observed techniques in incident state to simulate defenses on."
            }

        # Resolve defense
        defense = self.defense_knowledge.get_defense(defense_identifier)
        if not defense:
            # Search by name
            candidates = self.defense_knowledge.search_defenses(defense_identifier)
            if candidates:
                defense = candidates[0]
            else:
                return {"error": f"Defense '{defense_identifier}' not found in defense catalog."}

        res: CounterfactualResult = self.counterfactual_engine.simulate_defense(
            observed_techniques=techniques,
            defense_id=defense.defense_id,
        )

        # Record in incident state
        self.incident_state.add_forecast(
            input_techniques=techniques,
            predictions=res.counterfactual.to_dict_list(),
            confidence=res.counterfactual.confidence,
            support=res.counterfactual.support,
            is_counterfactual=True,
            defense_applied=defense.defense_id,
            defense_name=defense.name,
        )

        shifts_data = [
            {
                "technique_id": s.technique_id,
                "technique_name": s.technique_name,
                "tactic": s.tactic,
                "baseline_probability": round(s.baseline_probability, 4),
                "counterfactual_probability": round(s.counterfactual_probability, 4),
                "shift": round(s.shift, 4),
                "direction": s.direction,
            }
            for s in res.fingerprint.shifts
        ]

        return {
            "defense": {
                "id": defense.defense_id,
                "name": defense.name,
                "d3fend_id": defense.d3fend_id,
                "d3fend_name": defense.d3fend_name,
                "mitigates": defense.mitigates_techniques,
                "side_effects": defense.side_effects,
            },
            "fingerprint": {
                "total_decrease": round(res.fingerprint.total_decrease, 4),
                "total_increase": round(res.fingerprint.total_increase, 4),
                "net_effect": round(res.fingerprint.net_effect, 4),
                "redistributed_risk": round(res.fingerprint.total_increase, 4),
                "intervention_sensitivity": round(res.fingerprint.effectiveness_score, 4),
                "intervention_sensitivity_definition": "fraction of suppressed probability mass on catalog-listed mitigated techniques",
                "interpretation": "forecast distribution change only; not empirical defense effectiveness",
                "shifts": shifts_data,
            },
            "counterfactual_predictions": res.counterfactual.to_dict_list(),
            "confidence": res.counterfactual.confidence,
        }

    def tool_lookup_technique(self, technique_id: str) -> Dict[str, Any]:
        """Lookup technique details."""
        tech = self.attack_knowledge.get_technique(technique_id)
        if not tech:
            return {"error": f"Technique '{technique_id}' not found in approved catalog."}
        tactics = self.attack_knowledge.get_tactic_for_technique(technique_id)
        return {
            "technique_id": tech.technique_id,
            "name": tech.name,
            "tactics": [t.name for t in tactics],
            "description": tech.description,
            "url": getattr(tech, "url", f"https://attack.mitre.org/techniques/{tech.technique_id.replace('.', '/')}/"),
        }

    def tool_lookup_defense(self, defense_id: str) -> Dict[str, Any]:
        """Lookup defense details."""
        defense = self.defense_knowledge.get_defense(defense_id)
        if not defense:
            matches = self.defense_knowledge.search_defenses(defense_id)
            if matches:
                defense = matches[0]
            else:
                return {"error": f"Defense '{defense_id}' not found in catalog."}

        return {
            "defense_id": defense.defense_id,
            "name": defense.name,
            "d3fend_id": defense.d3fend_id,
            "d3fend_name": defense.d3fend_name,
            "description": defense.description,
            "mitigates_techniques": defense.mitigates_techniques,
            "side_effects": defense.side_effects,
        }

    def tool_list_defenses(self) -> List[Dict[str, Any]]:
        """List all defenses."""
        return [
            {
                "defense_id": d.defense_id,
                "name": d.name,
                "d3fend_id": d.d3fend_id,
                "d3fend_name": d.d3fend_name,
                "mitigates_count": len(d.mitigates_techniques),
            }
            for d in self.defense_knowledge.get_all_defenses()
        ]

    def tool_check_stability(self) -> Dict[str, Any]:
        """Run stability analysis on current incident techniques."""
        if not self.stability_analyzer or not self.forecast_engine.is_available():
            return {"error": "Forecast model is not available for stability evaluation."}

        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            return {"error": "No observed techniques in current incident state."}

        report = self.stability_analyzer.analyze_sequence_stability(techniques)
        return {
            "status": report.stability_rating,
            "mean_shift": round(report.mean_shift, 4),
            "max_shift": round(report.max_shift, 4),
            "is_stable": report.is_stable,
            "warnings": report.warnings,
            "details": report.details,
        }

    def tool_get_incident_status(self) -> Dict[str, Any]:
        """Get structured status summary."""
        return self.incident_state.get_status_summary()

    # ------------------------------------------------------------------
    # Multi-step path forecasting
    # ------------------------------------------------------------------
    def tool_forecast_paths(
        self,
        horizon: int = 3,
        beam_width: int = 4,
        defense_identifier: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Beam-search multi-step attack paths, optionally under a defense."""
        if not self.forecast_engine or not self.forecast_engine.is_available():
            return {"error": "Forecasting model is not loaded."}

        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            return {"error": "No observed techniques in incident state."}

        horizon = max(1, min(int(horizon), 5))
        beam_width = max(1, min(int(beam_width), 8))

        defense_id = None
        if defense_identifier:
            defense = self.defense_knowledge.get_defense(defense_identifier)
            if not defense:
                matches = self.defense_knowledge.search_defenses(defense_identifier)
                defense = matches[0] if matches else None
            if not defense:
                return {"error": f"Defense '{defense_identifier}' not found in catalog."}
            defense_id = self.forecast_engine.defense_to_idx.get(defense.defense_id)
            if defense_id is None:
                return {
                    "error": (
                        f"Defense vocabulary mismatch: '{defense.defense_id}' exists "
                        "in the defense catalog but is absent from the loaded model "
                        "vocabulary."
                    )
                }

        try:
            result = forecast_paths(
                self.forecast_engine,
                techniques,
                horizon=horizon,
                beam_width=beam_width,
                defense_id=defense_id,
                defense_name=defense.name if defense_identifier else None,
            )
        except RuntimeError as exc:
            return {"error": str(exc)}

        return result.to_dict()

    # ------------------------------------------------------------------
    # Explanation faithfulness audit
    # ------------------------------------------------------------------
    def tool_audit_explanation(
        self,
        claimed_factors: List[str],
        target_technique: Optional[str] = None,
        tolerance: float = 0.01,
    ) -> Dict[str, Any]:
        """Measure whether claimed explanation factors actually drive the forecast."""
        if not self.forecast_engine or not self.forecast_engine.is_available():
            return {"error": "Forecasting model is not loaded."}

        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            return {"error": "No observed techniques in incident state to audit."}

        if not claimed_factors:
            return {
                "error": "claimed_factors is required: an explanation must assert at "
                "least one influencing technique before it can be audited."
            }

        try:
            report = faithfulness_report(
                self.forecast_engine,
                techniques,
                claimed_factors=claimed_factors,
                target_technique=target_technique,
                tolerance=float(tolerance),
            )
        except RuntimeError as exc:
            return {"error": str(exc)}

        return report.to_dict()

    # ------------------------------------------------------------------
    # ATT&CK Evidence actor profile
    # ------------------------------------------------------------------
    def tool_lookup_actor(self, actor: str) -> Dict[str, Any]:
        """Look up an ATT&CK-evidence-based profile for a threat actor."""
        index = self.cti_index
        if index is None:
            return {
                "error": "ATT&CK evidence index not loaded. Run the CHANAKYA-ATT&CK build step "
                "(src/cti/extract.py) to create data/chanakya_cti.json."
            }
        if not actor:
            return {"error": "actor is required (e.g. 'APT29')."}

        matches = index.search_actor(actor)
        if not matches:
            return {
                "error": f"No ATT&CK actor matched '{actor}'.",
                "known_actor_count": len(index.actor_names),
                "suggestions": index.suggest_actors(actor),
            }

        return {
            "query": actor,
            "exact_match": actor.strip().lower() in {m["actor"].lower() for m in matches},
            "profiles": [index.actor_profile(m["actor"]) for m in matches[:5]],
        }

    # ------------------------------------------------------------------
    # Conformal uncertainty
    # ------------------------------------------------------------------
    def tool_quantify_uncertainty(self, target_coverage: float = 0.9) -> Dict[str, Any]:
        """Report the conformal prediction set for the current forecast."""
        if not self.forecast_engine or not self.forecast_engine.is_available():
            return {"error": "Forecasting model is not loaded."}

        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            return {"error": "No observed techniques in incident state."}

        target_coverage = min(max(float(target_coverage), 0.5), 0.99)
        try:
            return quantify_forecast_uncertainty(
                self.forecast_engine, techniques, target_coverage=target_coverage
            )
        except (RuntimeError, ValueError) as exc:
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Forecast Explanation (for "why" questions via tool router)
    # ------------------------------------------------------------------
    def tool_explain_forecast(self, target_technique: Optional[str] = None) -> Dict[str, Any]:
        """Explain the current forecast with faithfulness evidence."""
        if not self.forecast_engine or not self.forecast_engine.is_available():
            return {"error": "Forecasting model is not loaded."}

        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            return {"error": "No observed techniques in incident state."}

        latest_fc = self.incident_state.get_latest_forecast(counterfactual=False)
        if not latest_fc or not latest_fc.predictions:
            return {"error": "No forecast available to explain."}

        # Use top-1 prediction if not specified
        if target_technique is None:
            target_technique = latest_fc.predictions[0].technique_id

        # Get faithfulness report for all observed factors
        try:
            report = faithfulness_report(
                self.forecast_engine,
                techniques,
                claimed_factors=techniques,
                target_technique=target_technique,
                tolerance=0.01,
            )
        except RuntimeError as exc:
            return {"error": str(exc)}

        # Format material factors with their influence
        material_factors = []
        for m in report.material_factors:
            delta = 0.0
            for s in report.saliencies:
                if s.observed_technique == m:
                    delta = s.absolute_change
                    break
            material_factors.append({
                "technique": m,
                "delta_probability": round(delta, 4),
                "influential": True,
            })

        unfaithful_factors = [
            {"technique": u, "influential": False}
            for u in report.unfaithful_factors
        ]

        return {
            "target_technique": target_technique,
            "target_name": self.attack_knowledge.get_technique_name(target_technique),
            "faithfulness_score": round(report.faithfulness_score, 3),
            "material_factors": material_factors,
            "negligible_factors": unfaithful_factors,
            "interpretation": report.interpretation,
        }

    # ------------------------------------------------------------------
    # Incident Brief Generation
    # ------------------------------------------------------------------
    def tool_generate_brief(self) -> Dict[str, Any]:
        """Generate a concise incident brief for the security team."""
        brief = self.incident_state.generate_brief()
        return {
            "brief": brief,
            "incident_id": self.incident_state.incident_id,
            "status": "ok",
        }
