"""
CHANAKYA Agent Orchestrator

The central intelligence loop that coordinates:
- Incident State management
- Attack parsing & constrained validation
- Specialist ML forecasting engine
- Counterfactual & Defense Response Fingerprint simulation
- Local LLM grounding & natural language explanation
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from src.attack.incident_state import IncidentState
from src.attack.parser import AttackParser
from src.attack.attck_validator import ExtractionResult
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.knowledge.retrieval import KnowledgeRetriever
from src.forecasting.predict import ForecastEngine, Forecast
from src.forecasting.counterfactual import CounterfactualEngine, CounterfactualResult
from src.forecasting.uncertainty import StabilityAnalyzer
from src.forecasting.paths import forecast_paths
from src.agent.memory import ConversationMemory
from src.agent.tools import ToolRegistry
from src.agent.tool_router import ToolRouter
from src.agent.prompts import (
    SYSTEM_PROMPT,
    EXPLANATION_PROMPT,
    WHATIF_EXPLANATION_PROMPT,
    BRIEF_PROMPT,
)
from src.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


@dataclass
class AgentResponse:
    """Structured response from the CHANAKYA agent."""
    text: str
    extracted_techniques: List[Dict[str, Any]] = field(default_factory=list)
    forecast: Optional[Forecast] = None
    counterfactual: Optional[CounterfactualResult] = None
    incident_stage: str = "Unknown"
    is_command_result: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class ChanakyaOrchestrator:
    """
    Main orchestrator for CHANAKYA.
    Ensures strict separation between numerical forecasting (ML engine)
    and natural language reasoning/explanation (LLM).
    """

    def __init__(
        self,
        incident_state: IncidentState,
        attack_knowledge: AttackKnowledge,
        defense_knowledge: DefenseKnowledge,
        forecast_engine: Optional[ForecastEngine] = None,
        counterfactual_engine: Optional[CounterfactualEngine] = None,
        ollama_client: Optional[OllamaClient] = None,
    ):
        self.incident_state = incident_state
        self.attack_knowledge = attack_knowledge
        self.defense_knowledge = defense_knowledge
        self.forecast_engine = forecast_engine
        self.counterfactual_engine = counterfactual_engine
        self.ollama_client = ollama_client

        self.retriever = KnowledgeRetriever(attack_knowledge, defense_knowledge)
        self.parser = AttackParser(attack_knowledge)
        self.memory = ConversationMemory(max_messages=40, system_prompt=SYSTEM_PROMPT)
        self.tools = ToolRegistry(
            incident_state=incident_state,
            attack_knowledge=attack_knowledge,
            defense_knowledge=defense_knowledge,
            forecast_engine=forecast_engine,
            counterfactual_engine=counterfactual_engine,
        )
        # The LLM chooses *which* deterministic tool to run; it never invents
        # tool arguments or output. This keeps the model out of the numeric path
        # and confines a prompt injection to a tool selection the registry then
        # validates.
        self.router = ToolRouter(
            self.tools,
            llm_client=ollama_client,
            defense_knowledge=defense_knowledge,
        )

    def process_message(self, user_input: str) -> AgentResponse:
        """
        Process user input and orchestrate analysis, forecasting, and response generation.
        """
        clean_input = user_input.strip()
        if not clean_input:
            return AgentResponse(text="Please provide an incident description or command.")

        # Add user message to conversation memory
        self.memory.add_user_message(clean_input)

        is_greeting = self._detect_greeting(clean_input)
        is_what_if = self._detect_what_if_query(clean_input)

        if is_greeting:
            return self._handle_greeting(clean_input)

        # Incident extraction must precede intent short-circuits. A single
        # analyst message may contain observations followed by a what-if request.
        extractions = self.extract_incident(clean_input)

        # Extraction can find an ATT&CK ID in a knowledge question such as
        # "explain T1078". Preserve the lookup path for clearly question-led
        # messages, while incident-led combined prompts continue below.
        question_led = bool(re.match(
            r"\b(what|which|who|whom|whose|how|why|when|where|is|are|does|do|"
            r"did|can|could|would|should|explain|describe|show|tell|list|look\s+up|"
            r"give me|walk me through|brief)\b",
            clean_input,
            re.IGNORECASE,
        ))
        if not is_what_if and self._looks_like_question(clean_input) and (not extractions or question_led):
            routed = self._handle_tool_routed(clean_input)
            if routed is not None:
                return routed

        if extractions:
            return self._handle_observation_workflow(
                clean_input,
                extractions,
                run_counterfactual=is_what_if,
            )

        if is_what_if:
            return self._handle_what_if(clean_input)

        if self._detect_forecast_request(clean_input) and self.incident_state.get_technique_sequence():
            forecast = self.run_baseline_forecast()
            text = self.generate_explanation(
                extractions=[],
                current_techniques=self.incident_state.observed_techniques,
                stage=self.incident_state.attack_stage,
                forecast=forecast,
                user_text=clean_input,
            )
            text = f"{text}\n\n{self._build_analysis_sections(clean_input, forecast)}"
            self.memory.add_assistant_message(text)
            return AgentResponse(
                text=text,
                forecast=forecast,
                incident_stage=self.incident_state.attack_stage,
            )

        # A knowledge question ("what does APT29 typically use?") is not an
        # incident report. Let the tool router answer it before falling back
        # to incident parsing, which would otherwise misread it as telemetry.
        routed = self._handle_tool_routed(clean_input) if self._looks_like_question(clean_input) else None
        if routed is not None:
            return routed
        return self._handle_incident_observation(clean_input)

    @staticmethod
    def _looks_like_question(text: str) -> bool:
        """
        Only route interrogative messages to the knowledge tools.

        Incident reports routinely contain the words the router keys on ("the
        actor used valid accounts"), so routing on keywords alone would answer a
        telemetry drop with a knowledge lookup and silently discard the
        observation the user actually reported.
        """
        stripped = text.strip()
        if stripped.endswith("?"):
            return True
        return bool(re.match(
            r"\b(what|which|who|whom|whose|how|why|when|where|is|are|does|do|"
            r"did|can|could|would|should|explain|describe|show|tell|list|look\s+up|"
            r"give me|walk me through|brief)\b",
            stripped,
            re.IGNORECASE,
        ))

    def _handle_tool_routed(self, user_text: str) -> Optional[AgentResponse]:
        """
        Answer via LLM-selected tools, or return None if the router found nothing.

        Returning None lets the caller fall back to incident parsing, so this can
        only add capability: it never swallows a message the router ignored.
        """
        try:
            plan = self.router.route(user_text)
        except Exception as exc:  # noqa: BLE001 - routing must never break the agent
            logger.warning("Tool routing failed: %s", exc)
            return None

        if not plan.calls or not any(c.status == "success" for c in plan.calls):
            return None

        lines: List[str] = []
        for call in plan.calls:
            if call.status != "success":
                logger.warning("Tool %s failed: %s", call.name, call.error)
                continue
            rendered = self._render_tool_result(call)
            if rendered:
                lines.append(rendered)

        if not lines:
            return None

        text = "\n\n".join(lines)
        if plan.unavailable_reason:
            text = f"_{plan.unavailable_reason}_\n\n{text}"

        self.memory.add_assistant_message(text)
        return AgentResponse(
            text=text,
            is_command_result=True,
            metadata={
                "routing_mode": plan.mode,
                "tools_invoked": [c.name for c in plan.calls if c.status == "success"],
                "tool_errors": {c.name: c.error for c in plan.calls if c.status != "success"},
            },
        )

    @staticmethod
    def _render_tool_result(call: Any) -> str:
        """
        Turn a tool payload into readable text.

        A tool that could not answer returns an `error` field. Rendering that as
        a success would overstate what the system knows, so it is surfaced as a
        limitation instead of a result.
        """
        result = call.result if isinstance(call.result, dict) else {"result": call.result}

        if "error" in result:
            return f"**{call.name}**: {result['error']}"

        lines = [f"**{call.name}**"]
        for key, value in result.items():
            if isinstance(value, (dict, list)):
                lines.append(f"- {key}: `{json.dumps(value, default=str)[:400]}`")
            else:
                lines.append(f"- {key}: {value}")
        return "\n".join(lines)

    def _detect_greeting(self, text: str) -> bool:
        """Detect conversational greetings and introductions."""
        lower = text.lower().strip().rstrip(".!?")
        greetings = {
            "hi", "hello", "hey", "greetings", "good morning", "good afternoon",
            "good evening", "who are you", "what can you do", "what are you", "help",
            "hola", "yo"
        }
        if lower in greetings:
            return True
        tokens = lower.split()
        if len(tokens) <= 3 and any(t in ("hi", "hello", "hey") for t in tokens):
            return True
        return False

    def _handle_greeting(self, user_text: str) -> AgentResponse:
        """Handle greetings and introductions conversationally."""
        if self.ollama_client and self.ollama_client.is_available():
            messages = [
                {
                    "role": "system",
                    "content": (
                        f"{SYSTEM_PROMPT}\n\n"
                        f"Respond warmly and concisely in character as CHANAKYA (AI Cyber-Adversary Forecasting System). "
                        f"Briefly introduce yourself and ask how you can assist their incident investigation."
                    ),
                },
                {"role": "user", "content": user_text},
            ]
            try:
                llm_reply = self.ollama_client.chat(messages, temperature=0.7)
                if llm_reply and len(llm_reply.strip()) > 10:
                    text = llm_reply.strip()
                    self.memory.add_assistant_message(text)
                    return AgentResponse(text=text)
            except Exception as e:
                logger.warning(f"Greeting chat error: {e}")

        text = (
            "Hello Analyst! I am CHANAKYA, an AI-based cyber-adversary forecasting system.\n\n"
            "I assist security teams by:\n"
            "  • Mapping observed incident indicators to MITRE ATT&CK techniques\n"
            "  • Forecasting likely next adversary moves with calibrated ML probabilities\n"
            "  • Simulating D3FEND defensive mitigations and Defense Response Fingerprints (DRF)\n"
            "  • Generating structured executive briefs\n\n"
            "To start an investigation, describe what you observed (e.g., 'Attacker compromised employee credentials and ran net user') "
            "or type /help for commands."
        )
        self.memory.add_assistant_message(text)
        return AgentResponse(text=text)

    def _detect_what_if_query(self, text: str) -> bool:
        """Detect counterfactual / what-if queries."""
        lower = text.lower()
        triggers = [
            "what happens if", "what if", "what-if", "simulate defense", "simulate ", "defensive intervention",
            "evaluate this defensive intervention", "temporarily disable", "if we isolate",
            "if we revoke", "if we block", "if we enable mfa", "counterfactual",
            "what would happen", "if we patch", "if we deploy"
        ]
        return any(t in lower for t in triggers)

    def extract_incident(self, user_text: str) -> List[ExtractionResult]:
        """Extract and validate ATT&CK observations from analyst text."""
        llm_candidate_ids = []
        if self.ollama_client and self.ollama_client.is_available():
            extraction_prompt = self.parser.get_extraction_prompt(user_text)
            llm_raw = self.ollama_client.generate(extraction_prompt, temperature=0.1)
            llm_candidate_ids = self.parser.parse_llm_response(llm_raw)
        return self.parser.parse(user_text, llm_technique_ids=llm_candidate_ids)

    def update_incident_state(
        self,
        user_text: str,
        extractions: List[ExtractionResult],
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Record validated observations and return display data plus stage."""
        security_events = self.parser.extract_security_events(user_text)
        if security_events:
            self.incident_state.add_security_events(security_events)
        extracted_dicts = [
            {
                "technique_id": ext.technique_id,
                "name": ext.technique_name,
                "tactic": ", ".join(
                    tactic.name for tactic in self.attack_knowledge.get_tactic_for_technique(ext.technique_id)
                ),
                "confidence": ext.confidence,
                "verified": ext.verified,
                "match_source": ext.match_source,
                "evidence_strength": ext.evidence_strength,
                "evidence": ext.evidence,
            }
            for ext in extractions
        ]
        supported = [ext for ext in extractions if ext.evidence_strength == "supported"]
        if supported:
            self.incident_state.add_observation(
                raw_text=user_text,
                technique_ids=[ext.technique_id for ext in supported],
                technique_names=[ext.technique_name for ext in supported],
                confidence="high",
                verified=True,
                source="analyst_input",
            )
        current_techniques = self.incident_state.observed_techniques
        stage = self.parser.determine_attack_stage(current_techniques)
        self.incident_state.attack_stage = stage
        return extracted_dicts, stage

    def run_baseline_forecast(self) -> Optional[Forecast]:
        """Forecast from the chronological incident event sequence."""
        sequence = self.incident_state.get_technique_sequence()
        if not sequence or not self.forecast_engine or not self.forecast_engine.is_available():
            return None
        try:
            forecast_obj = self.forecast_engine.forecast(
                technique_ids=sequence,
                top_k=5,
                temperature=1.0,
            )
            self.incident_state.add_forecast(
                input_techniques=sequence,
                predictions=forecast_obj.to_dict_list(),
                confidence=forecast_obj.confidence,
                support=forecast_obj.support,
                is_counterfactual=False,
            )
            return forecast_obj
        except Exception as exc:
            logger.error("Forecasting error: %s", exc, exc_info=True)
            return None

    def _handle_observation_workflow(
        self,
        user_text: str,
        extractions: List[ExtractionResult],
        run_counterfactual: bool = False,
    ) -> AgentResponse:
        """Run observation, forecast, optional defense, and explanation stages."""
        extracted_dicts, stage = self.update_incident_state(user_text, extractions)
        forecast_obj = self.run_baseline_forecast()
        response_text = self.generate_explanation(
            extractions=extractions,
            current_techniques=self.incident_state.observed_techniques,
            stage=stage,
            forecast=forecast_obj,
            user_text=user_text,
        )
        counterfactual = None
        if run_counterfactual:
            defense_response = self._handle_what_if(
                user_text,
                record_message=False,
                baseline_forecast=forecast_obj,
            )
            counterfactual = defense_response.counterfactual
            response_text = f"{response_text}\n\n{defense_response.text}"

        response_text = f"{response_text}\n\n{self._build_analysis_sections(user_text, forecast_obj)}"

        if self._detect_brief_request(user_text):
            response_text = f"{response_text}\n\n{self.incident_state.generate_brief()}"

        self.memory.add_assistant_message(response_text)
        return AgentResponse(
            text=response_text,
            extracted_techniques=extracted_dicts,
            forecast=forecast_obj,
            counterfactual=counterfactual,
            incident_stage=stage,
        )

    @staticmethod
    def _detect_brief_request(text: str) -> bool:
        return bool(re.search(r"\bbrief\b|executive\s+summary|generate\s+report", text, re.IGNORECASE))

    @staticmethod
    def _detect_forecast_request(text: str) -> bool:
        return bool(re.search(r"\bforecast\b|\bpredict\b|next\s+(?:move|step|technique)", text, re.IGNORECASE))

    @staticmethod
    def _detect_path_request(text: str) -> bool:
        return bool(re.search(r"\b(?:attack\s+)?paths?\b|plausible\s+future|future\s+attack", text, re.IGNORECASE))

    def _build_current_attacker_state(self) -> str:
        events = self.incident_state.security_events
        if not events:
            return "CURRENT ATTACKER STATE\nNo timestamped security-event state has been established."
        labels = {
            "privileged_account_authentication": "unusual privileged-account authentication",
            "internal_smb_connections": "internal SMB activity",
            "encoded_powershell_execution": "encoded PowerShell execution with the command undecoded",
            "multi_system_authentication": "authentication attempts across multiple internal systems",
            "credential_process_access": "unusual access to credential-related processes without a confirmed dumping tool",
            "repeated_internal_host_connections": "repeated connections to an atypical internal host",
        }
        sequence = " → ".join(labels.get(event["event_type"], event["event_type"]) for event in events)
        return (
            "CURRENT ATTACKER STATE (EVIDENCE-BASED)\n"
            f"Observed progression: {sequence}\n"
            "Interpretation: the evidence shows expanding privileged-account and internal-network activity with encoded command execution; "
            "the command contents, credential-dumping tool, and attacker intent remain unconfirmed."
        )

    def _build_uncertainty_sections(self) -> str:
        """§6 UNCERTAINTY AND MISSING EVIDENCE + §7 ANALYST INVESTIGATION PRIORITIES"""
        event_types = {event["event_type"] for event in self.incident_state.security_events}
        telemetry = []
        if "encoded_powershell_execution" in event_types:
            telemetry.extend([
                "Decode the PowerShell command and preserve the original command-line hash.",
                "Retrieve the PowerShell parent/child process tree and script-block telemetry.",
            ])
        if "privileged_account_authentication" in event_types or "multi_system_authentication" in event_types:
            telemetry.append("Correlate domain-controller authentication events with source workstation, logon type, and session identifiers.")
        if "internal_smb_connections" in event_types:
            telemetry.append("Collect SMB destinations, shares, operations, access results, and server-side audit records.")
        if "credential_process_access" in event_types:
            telemetry.append("Identify the process accessing credential-related processes and collect endpoint memory-access telemetry.")
        if "repeated_internal_host_connections" in event_types:
            telemetry.append("Retrieve network-flow records for the repeated internal connection, including ports, protocols, and direction.")
        if not telemetry:
            telemetry.append("No event-specific telemetry gap has been recorded yet; provide timestamped endpoint and authentication evidence.")

        priority_lines = [
            "§7  ANALYST INVESTIGATION PRIORITIES",
            "1. Preserve and decode the PowerShell command, including its parent process and script-block logs." if "encoded_powershell_execution" in event_types else "1. Preserve endpoint process and command-line telemetry.",
            "2. Correlate privileged-account authentication across the workstation, domain controller, and file servers." if ({"privileged_account_authentication", "multi_system_authentication"} & event_types) else "2. Correlate authentication telemetry across involved systems.",
            "3. Investigate SMB destinations, shares, operations, and access outcomes." if "internal_smb_connections" in event_types else "3. Establish network destinations and protocols for the observed activity.",
            "4. Identify the process responsible for credential-related process access; do not assume credential dumping." if "credential_process_access" in event_types else "4. Identify any process or tool responsible for unusual endpoint activity.",
        ]
        return (
            "§6  UNCERTAINTY AND MISSING EVIDENCE\n"
            "Highest-value additional telemetry:\n"
            + "\n".join(f"- {item}" for item in telemetry)
            + "\n\n"
            + "\n".join(priority_lines)
        )

    def _build_path_section(self) -> str:
        """Beam-search path section with explicit probability semantics (Items 6, 16)."""
        sequence = self.incident_state.get_technique_sequence()
        if not sequence or not self.forecast_engine or not self.forecast_engine.is_available():
            return "MODELLED PLAUSIBLE ATTACK PATHS\nFORECAST STATUS: INSUFFICIENT EVIDENCE"
        result = forecast_paths(self.forecast_engine, sequence, horizon=3, beam_width=4)
        lines = [
            "MODELLED PLAUSIBLE ATTACK PATHS (HORIZON: 3 STEPS)",
            "These are candidate sequences from beam search, not observed attacker paths.",
            "",
            "Probability semantics:",
            "  • conditional path probability | retained beam: P(path) / Σ P(retained paths)",
            "    = the probability of this path WITHIN the retained beam (sums to ~1 across beam)",
            "  • retained candidate mass: Σ P(raw path) for all paths kept by beam search",
            "    = the fraction of the full path distribution that the beam represents",
            "  • These two numbers answer different questions:",
            "    - 'Which retained path is most likely?'  → conditional probability",
            "    - 'How much of the total path space does the beam cover?'  → retained mass",
            "",
        ]
        for path in result.paths[:2]:
            lines.append(
                f"{path.rank}. {' → '.join(path.techniques)} | conditional path probability | retained beam: "
                f"{path.cumulative_probability:.4f}"
            )
        lines.append(f"Retained candidate mass: {result.total_retained_mass:.4f} | Pruned residual mass: {result.residual_mass:.4f}")
        return "\n".join(lines)

    def _build_analysis_sections(self, user_text: str, forecast: Optional[Forecast]) -> str:
        sections = [self._build_current_attacker_state(), self._build_uncertainty_sections()]
        if self._detect_path_request(user_text):
            sections.append(self._build_path_section())
        return "\n\n".join(sections)

    def _resolve_defense_bundle(self, user_text: str) -> List[Any]:
        """Resolve all explicitly requested defenses in analyst text, in text order."""
        lower = user_text.lower()
        candidates = []
        for defense in self.defense_knowledge.get_all_defenses():
            matched = defense.name.lower() in lower or defense.defense_id.lower() in lower
            if not matched and defense.defense_id == "disable_compromised_account":
                matched = "disable" in lower and "account" in lower
            if not matched and defense.defense_id == "revoke_tokens":
                matched = "revoke" in lower and ("session" in lower or "token" in lower)
            if not matched and defense.defense_id == "isolate_host":
                matched = "isolat" in lower and ("host" in lower or "workstation" in lower or "network" in lower)
            if matched:
                action_terms = {
                    "disable_compromised_account": ["disable", "account"],
                    "revoke_tokens": ["revoke", "session", "token"],
                    "isolate_host": ["isolat", "host", "workstation", "network"],
                }.get(defense.defense_id, [defense.name.lower(), defense.defense_id.lower()])
                position = min(
                    [lower.find(keyword) for keyword in action_terms if keyword in lower]
                    or [len(lower)]
                )
                candidates.append((position, defense))
        return [defense for _, defense in sorted(candidates, key=lambda item: item[0])]

    def _record_counterfactual(self, result: CounterfactualResult, sequence: List[str]) -> None:
        self.incident_state.add_forecast(
            input_techniques=sequence,
            predictions=result.counterfactual.to_dict_list(),
            confidence=result.counterfactual.confidence,
            support=result.counterfactual.support,
            is_counterfactual=True,
            defense_applied=result.defense.defense_id,
            defense_name=result.defense.name,
        )

    def _format_counterfactual_result(self, result: CounterfactualResult, include_table: bool = True) -> List[str]:
        """Render one marginal counterfactual without recalculating model values.

        When *include_table* is True, the full per-technique counterfactual
        probability table is appended, so every defense in a bundle gets
        equal visual detail (Item 4/17).
        """
        defense = result.defense
        fp = result.fingerprint
        lines = [
            f"Simulated Defensive Intervention: {defense.name} [{defense.defense_id}]",
            f"D3FEND Reference: {defense.d3fend_id} ({defense.d3fend_name})",
            f"Catalog mitigation mapping (not a guarantee): {', '.join(defense.mitigates_techniques)}",
            "",
            "Defense Response Fingerprint (DRF):",
            f"  • Total Suppressed Mass: {fp.total_decrease*100:.2f}%",
            f"  • Redistributed Probability Mass: {fp.total_increase*100:+.2f}%",
            f"  • Net Probability Shift: {fp.net_probability_sum*100:+.4f}% (Conserved: sum ΔP ≡ 0)",
            f"  • Total Variation Dist:  {fp.total_variation_distance:.4f}",
            f"  • Jensen-Shannon Div:    {fp.jensen_shannon_divergence:.4f}",
            f"  • Intervention Sensitivity: {fp.effectiveness_score*100:.1f}%",
            "",
            "  Intervention Sensitivity Formula:",
            "    IS = Σ|ΔP_i| for i ∈ catalog-mitigated techniques where ΔP_i < 0",
            "         ÷ Σ|ΔP_i| for all i where ΔP_i < 0",
            "    (share of suppressed probability mass that fell on catalog-listed mitigated techniques)",
            "    IS = 0 means the defense changed the distribution, but none of the suppressed mass",
            "    fell on techniques the catalog claims this defense mitigates. TV/JSD can be non-zero",
            "    while IS = 0 because the defense conditioning shifted techniques outside the catalog mapping.",
            "",
            "Top Probability Shifts:",
        ]
        for shift in fp.shifts[:5]:
            baseline_pct = int(round(shift.baseline_probability * 100))
            cf_pct = int(round(shift.counterfactual_probability * 100))
            delta_str = f"{shift.shift*100:+.1f}%"
            lines.append(f"  • {shift.technique_id:<8} {shift.technique_name:<26} {baseline_pct:>2}% → {cf_pct:>2}% ({delta_str})")
        lines.extend(["", "Analyst Explanation:", self._generate_counterfactual_explanation(result)])

        # Full counterfactual probability table per defense (Items 4, 17)
        if include_table:
            lines.extend(["", f"Counterfactual Forecast & Probability Shifts — Intervention: {defense.name}"])
            lines.append(f"{'Technique':<12} {'Name':<28} {'Baseline':>8}  {'Counter':>8}  {'Delta':>8}  {'Trend':>6}")
            lines.append("─" * 82)
            for shift in fp.shifts:
                base_str = f"{shift.baseline_probability*100:.1f}%"
                cf_str = f"{shift.counterfactual_probability*100:.1f}%"
                delta_str = f"{shift.shift*100:+.1f}%"
                trend = "▼" if shift.direction == "DECREASED" else ("▲" if shift.direction == "INCREASED" else "—")
                lines.append(f"  {shift.technique_id:<10} {shift.technique_name:<28} {base_str:>8}  {cf_str:>8}  {delta_str:>8}  {trend:>4}")

        if defense.side_effects:
            lines.extend([
                "",
                "MODELLED POSSIBLE CONSEQUENCES (SOURCE: DEFENSE CATALOG; VALIDATE):",
                "  These catalog-listed hypotheses are not observed attacker responses; the model does not establish that a destructive payload exists.",
                f"  Catalog-related modeled techniques: {', '.join(defense.increases_techniques) or 'none listed'}",
                "",
                "  Provenance chain (Item 10):",
                f"    Defense: {defense.name} [{defense.defense_id}]",
                f"    → D3FEND mapping: {defense.d3fend_id} ({defense.d3fend_name})",
                f"    → Catalog mitigates: {', '.join(defense.mitigates_techniques)}",
                f"    → Catalog side-effect techniques: {', '.join(defense.increases_techniques) or 'none'}",
                "    → Generated possible consequences (below):",
            ])
            lines.extend(f"  ⚠ {effect}" for effect in defense.side_effects)
        return lines

    def _handle_defense_bundle(
        self,
        defenses: List[Any],
        baseline_forecast: Optional[Forecast] = None,
    ) -> AgentResponse:
        """Run requested defenses as ordered marginal simulations from one baseline."""
        sequence = self.incident_state.get_technique_sequence()
        if not sequence:
            return AgentResponse(text="No observed techniques in current incident state to evaluate defenses against.")
        if not self.counterfactual_engine or not self.counterfactual_engine.is_available():
            return AgentResponse(text="Counterfactual engine is not available (model weights not loaded).")

        results = []
        for defense in defenses:
            result = self.counterfactual_engine.simulate_defense(
                observed_techniques=sequence,
                defense_id=defense.defense_id,
                baseline=baseline_forecast,
            )
            self._record_counterfactual(result, sequence)
            results.append(result)

        lines = [
            "DEFENSE BUNDLE (ORDERED MARGINAL SIMULATIONS)",
            "CHANAKYA currently supports marginal defense-conditioned simulations, not joint-defense",
            "counterfactual forecasting. Each step below is compared with the same baseline because",
            "the neural model accepts one defense condition per forward pass.",
            "",
            "Architecture:",
            "  Baseline → Disable Account   (marginal)",
            "  Baseline → Isolate Host       (marginal)",
            "  Baseline → Revoke Tokens      (marginal)",
            "",
            "NOT:",
            "  Baseline → Disable + Isolate + Revoke → Joint Counterfactual (not implemented)",
            "",
        ]
        for index, result in enumerate(results, 1):
            lines.append(f"═══ Step {index}: {result.defense.name} ═══")
            lines.extend(self._format_counterfactual_result(result, include_table=True))
            lines.append("")

        # Unified comparison table (Option B — Items 4, 17)
        if len(results) > 1:
            lines.append("UNIFIED DEFENSE COMPARISON TABLE")
            header = f"{'Technique':<12} {'Name':<24} {'Baseline':>8}"
            for r in results:
                short = r.defense.name[:12]
                header += f"  {short:>12}"
            lines.append(header)
            lines.append("─" * (48 + 14 * len(results)))

            # Collect all technique IDs that appear in any defense's shifts
            all_tids = []
            seen = set()
            for r in results:
                for s in r.fingerprint.shifts:
                    if s.technique_id not in seen:
                        all_tids.append(s.technique_id)
                        seen.add(s.technique_id)
            for tid in all_tids:
                # Find baseline from first result
                row = f"  {tid:<10}"
                name = ""
                base_pct = ""
                for r in results:
                    for s in r.fingerprint.shifts:
                        if s.technique_id == tid:
                            if not name:
                                name = s.technique_name[:22]
                                base_pct = f"{s.baseline_probability*100:.1f}%"
                            break
                row = f"  {tid:<10} {name:<24} {base_pct:>8}"
                for r in results:
                    found = False
                    for s in r.fingerprint.shifts:
                        if s.technique_id == tid:
                            row += f"  {s.counterfactual_probability*100:>10.1f}%"
                            found = True
                            break
                    if not found:
                        row += f"  {'—':>11}"
                lines.append(row)
            lines.append("")

        response_text = "\n".join(lines).rstrip()
        self.memory.add_assistant_message(response_text)
        return AgentResponse(
            text=response_text,
            counterfactual=results[-1],
            incident_stage=self.incident_state.attack_stage,
            metadata={
                "defense_bundle": [result.defense.defense_id for result in results],
                "simulation_mode": "ordered_marginal_from_common_baseline",
                "counterfactual_results": results,
            },
        )

    def _handle_incident_observation(self, user_text: str) -> AgentResponse:
        """
        Handle a new observation or update to the incident.
        1. Extract & validate ATT&CK techniques
        2. Update incident state
        3. Run specialist forecasting ML model
        4. Produce structured grounded explanation
        """
        extractions = self.extract_incident(user_text)

        # If no ATT&CK techniques detected, handle as a conversational analyst query
        if not extractions:
            return self._handle_conversational_query(user_text)

        return self._handle_observation_workflow(user_text, extractions)

    def _handle_conversational_query(self, user_text: str) -> AgentResponse:
        """
        Handle conversational questions, inquiries about established facts,
        ATT&CK explanations, or general guidance using the LLM with full context history.
        """
        current_techniques = self.incident_state.observed_techniques
        latest_fc = self.incident_state.get_latest_forecast()

        # Build comprehensive incident grounding context for the conversation
        grounding_summary = [
            f"Current Incident ID: {self.incident_state.incident_id}",
            f"Attack Stage: {self.incident_state.attack_stage}",
            f"Observed Techniques ({len(current_techniques)}): {', '.join(current_techniques) if current_techniques else 'None recorded yet'}",
        ]
        if latest_fc and latest_fc.predictions:
            preds_str = ", ".join(f"{p.get('technique_id')} ({round(p.get('probability',0)*100)}%)" for p in latest_fc.predictions[:3])
            grounding_summary.append(f"Latest Forecast: {preds_str} (Confidence: {latest_fc.confidence}, Support: {latest_fc.support})")
        if self.incident_state.defense_simulations or self.incident_state.defenses_applied:
            sims = [d.defense_name for d in self.incident_state.defense_simulations]
            applied = [d.defense_name for d in self.incident_state.defenses_applied]
            if sims:
                grounding_summary.append(f"Simulated Defenses: {', '.join(sims)}")
            if applied:
                grounding_summary.append(f"Applied Defenses: {', '.join(applied)}")

        context_str = "\n".join(grounding_summary)

        if self.ollama_client and self.ollama_client.is_available():
            recent_msgs = self.memory.get_recent_messages(n=10)
            system_msg = {
                "role": "system",
                "content": (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"--- CURRENT INVESTIGATION STATE ---\n"
                    f"{context_str}\n"
                    f"------------------------------------\n"
                    f"Respond directly and conversationally to the analyst. "
                    f"Answer their questions accurately based on the established incident context and conversation history. "
                    f"Maintain a helpful, sharp, senior SOC analyst / defense advisor persona. "
                    f"Do NOT invent new numerical probabilities or fake ATT&CK IDs."
                )
            }
            convo_messages = [system_msg] + [m for m in recent_msgs if m.get("role") != "system"]

            try:
                llm_reply = self.ollama_client.chat(convo_messages, temperature=0.7)
                if llm_reply and len(llm_reply.strip()) > 10:
                    reply_text = llm_reply.strip()
                    self.memory.add_assistant_message(reply_text)
                    return AgentResponse(
                        text=reply_text,
                        incident_stage=self.incident_state.attack_stage,
                    )
            except Exception as e:
                logger.warning(f"Conversational chat error: {e}")

        # Deterministic fallback when LLM is unavailable
        lines = []
        lower = user_text.lower()
        if any(w in lower for w in ["established", "so far", "summary", "status", "what do we know", "recap"]):
            lines.append("Here is what we have established about this incident so far:\n")
            lines.append(f"• Attack Stage: {self.incident_state.attack_stage}")
            if current_techniques:
                lines.append(f"• Observed Techniques ({len(current_techniques)}):")
                for tid in current_techniques:
                    tech = self.attack_knowledge.get_technique(tid)
                    name = tech.name if tech else "Unknown"
                    lines.append(f"    - {tid}: {name}")
            else:
                lines.append("• No techniques have been identified or confirmed yet.")

            if latest_fc and latest_fc.predictions:
                top_p = latest_fc.predictions[0]
                lines.append(f"• Highest Probability Next Step: {top_p.get('technique_id')} ({top_p.get('technique_name')}) at {round(top_p.get('probability',0)*100)}%")
        else:
            lines.append("I noted your message. No new MITRE ATT&CK techniques were extracted from this input.")
            if current_techniques:
                lines.append(f"Current investigation stage is '{self.incident_state.attack_stage}' with {len(current_techniques)} observed techniques.")
                lines.append("You can continue describing observed adversary activity, test a counterfactual (e.g., 'What if we isolate the host?'), or request a `/brief`.")
            else:
                lines.append("To start the forecasting engine, please describe suspicious indicators, host commands, or network logs observed in the incident.")
                lines.append("FORECAST STATUS: INSUFFICIENT EVIDENCE")

        fallback_text = "\n".join(lines)
        self.memory.add_assistant_message(fallback_text)
        return AgentResponse(
            text=fallback_text,
            incident_stage=self.incident_state.attack_stage,
        )

    def _build_observation_response(
        self,
        extractions: List[ExtractionResult],
        current_techniques: List[str],
        stage: str,
        forecast: Optional[Forecast],
        user_text: str,
    ) -> str:
        """Construct the response as eight canonical sections (Item 3).

        Section contract:
          1. OBSERVED EVIDENCE
          2. POTENTIAL / REQUIRES VALIDATION
          3. FORECAST OUTPUT
          4. MODEL INFERENCE
          5. COUNTERFACTUAL EFFECT  (populated when defense simulation follows)
          6. UNCERTAINTY AND MISSING EVIDENCE
          7. ANALYST INVESTIGATION PRIORITIES
          8. HYPOTHETICAL OPERATIONAL SIDE EFFECTS  (populated with defense)

        Sections 5, 6, 7, 8 may be appended later by the workflow methods.
        """
        lines = []

        # ── Section 1: OBSERVED EVIDENCE ──────────────────────────────────
        supported = [ext for ext in extractions if ext.evidence_strength == "supported"] if extractions else []
        inferred = [ext for ext in extractions if ext.evidence_strength == "inferred"] if extractions else []

        if supported:
            lines.append("§1  OBSERVED EVIDENCE")
            for ext in supported:
                lines.append(f"  • {ext.technique_id} — {ext.technique_name}")
                lines.append(f"    Evidence: {ext.evidence}")
            lines.append("")

        if not extractions and not current_techniques:
            lines.append("I didn't detect specific MITRE ATT&CK techniques in your description.")
            lines.append("You can provide more details (e.g., suspicious commands, access logs, persistence mechanisms) or use `/status`.")
            lines.append("FORECAST STATUS: INSUFFICIENT EVIDENCE")
            return "\n".join(lines)

        # ── Section 2: POTENTIAL / REQUIRES VALIDATION ────────────────────
        if inferred:
            lines.append("§2  POTENTIAL / REQUIRES VALIDATION")
            for ext in inferred:
                lines.append(f"  • {ext.technique_id} — {ext.technique_name}")
                lines.append(f"    Candidate technique — insufficient supporting evidence.")
                lines.append(f"    Basis: {ext.evidence}")
            lines.append("")
        elif supported:
            lines.append("§2  POTENTIAL / REQUIRES VALIDATION")
            lines.append("  None — all extracted techniques are directly supported.")
            lines.append("")

        lines.append("Observed ATT&CK tactic coverage (catalog order; not event chronology):")
        lines.append(f"  {stage}")
        lines.append("")

        # Evidence ledger (informational, between sections)
        evidence_ledger = self._build_evidence_ledger(extractions, current_techniques, forecast)
        lines.append("EVIDENCE LEDGER")
        lines.append(evidence_ledger)
        lines.append("")

        # ── Section 3: FORECAST OUTPUT ────────────────────────────────────
        if forecast and forecast.predictions:
            low_reliability = forecast.confidence == "LOW" or forecast.support in ("WEAK", "OUT-OF-DISTRIBUTION")
            reliability = "LOW" if low_reliability else (
                "HIGH" if forecast.confidence == "HIGH" and forecast.support == "STRONG" else "MODERATE"
            )
            supported_count = sum(1 for ext in extractions if ext.evidence_strength == "supported") if extractions else 0
            evidence_coverage = "LOW" if supported_count <= 1 else "MODERATE" if supported_count < 6 else "HIGH"

            lines.append("§3  FORECAST OUTPUT (One Step Ahead)")
            lines.append("  Probabilities are absolute over the complete 175-technique vocabulary; this is a top-k display only.")
            lines.append("")
            for p in forecast.predictions:
                pct = int(round(p.probability * 100))
                bar_len = int(round(p.probability * 20))
                bar = "█" * bar_len + "░" * (20 - bar_len)
                canonical = self.attack_knowledge.get_technique(p.technique_id)
                canonical_tactics = self.attack_knowledge.get_tactic_for_technique(p.technique_id)
                name = canonical.name if canonical else p.technique_name
                tactic = canonical_tactics[0].name if canonical_tactics else p.tactic
                lines.append(f"  • {p.technique_id:<8} {name:<28}")
                lines.append(f"    MODEL PROBABILITY: {pct}%  [{tactic}]")
            lines.append("")

            # Distinct visual labels (Item 7)
            lines.append(f"  ┌─────────────────────────────────────────┐")
            lines.append(f"  │  FORECAST RELIABILITY : {reliability:<16} │")
            lines.append(f"  │  Historical Support   : {forecast.support:<16} │")
            lines.append(f"  │  Model Confidence     : {forecast.confidence:<16} │")
            lines.append(f"  └─────────────────────────────────────────┘")
            lines.append("")

            # Evidence coverage clarification (Item 13)
            lines.append(f"  Security observation extraction coverage: {evidence_coverage} ({supported_count} text-supported observation(s))")
            lines.append(f"    ↳ This measures how many stated security observations were successfully extracted,")
            lines.append(f"      NOT how well the overall attack is understood.")
            mapping_count = sum(1 for ext in (extractions or []) if ext.evidence_strength == "supported")
            mapping_label = "LOW" if mapping_count <= 1 else "MODERATE" if mapping_count < 6 else "HIGH"
            lines.append(f"  Confirmed ATT&CK mapping coverage: {mapping_label} ({mapping_count} directly supported technique mapping(s))")
            lines.append(f"    ↳ This measures how many observations mapped to confirmed ATT&CK techniques.")
            lines.append(f"    These are different dimensions: high event extraction does not imply high ATT&CK coverage.")
            lines.append("")

            if low_reliability:
                basis = "out-of-distribution or weak historical support" if forecast.support in ("WEAK", "OUT-OF-DISTRIBUTION") else "low model confidence"
                lines.append(f"  Reliability basis: {basis}.")
                lines.append(f"  NOTE: Displayed forecast is a research/model output under controlled evaluation,")
                lines.append(f"  not an operationally validated predictor.")
                lines.append("")

            # ── Section 4: MODEL INFERENCE ────────────────────────────────
            lines.append("§4  MODEL INFERENCE")
            explanation = self._generate_forecast_explanation(forecast, stage, evidence_ledger)
            lines.append(explanation)
            lines.append("")

            # Evidence decomposition (Item 8)
            lines.append("  Evidence Supporting Forecast:")
            for p in forecast.predictions[:3]:
                tid = p.technique_id
                direct_match = any(ext.technique_id == tid for ext in supported) if supported else False
                lines.append(f"  {tid}:")
                if direct_match:
                    lines.append(f"    DIRECT INCIDENT EVIDENCE: Yes — observed in current incident")
                else:
                    lines.append(f"    DIRECT INCIDENT EVIDENCE: None for {tid}")
                lines.append(f"    MODEL SUPPORT: Learned sequence patterns from training corpus")
                tech = self.attack_knowledge.get_technique(tid)
                tactics = self.attack_knowledge.get_tactic_for_technique(tid)
                tactic_str = ", ".join(t.name for t in tactics) if tactics else "Unknown"
                lines.append(f"    CATALOG CONTEXT: {tactic_str}" + (f" — {tech.name}" if tech else ""))
        else:
            lines.append("§3  FORECAST OUTPUT")
            if not self.forecast_engine or not self.forecast_engine.is_available():
                lines.append("  (ML Forecasting Model weights not loaded. Run training or load model file.)")
            else:
                lines.append("  FORECAST STATUS: INSUFFICIENT EVIDENCE")

        # Sections 5 (COUNTERFACTUAL EFFECT), 6, 7, 8 are appended by
        # _build_analysis_sections() and _handle_defense_bundle() respectively.

        return "\n".join(lines)

    def _build_evidence_ledger(
        self,
        extractions: List[ExtractionResult],
        current_techniques: List[str],
        forecast: Optional[Forecast],
    ) -> str:
        """Render immutable evidence categories for the explanation layer."""
        lines = ["Confirmed:"]
        security_events = self.incident_state.security_events
        event_coverage = "HIGH" if len(security_events) >= 5 else "MODERATE" if security_events else "LOW"
        lines.insert(0, f"Security observation extraction coverage: {event_coverage} ({len(security_events)} directly stated event(s) parsed)")
        mapping_count = sum(1 for ext in extractions if ext.evidence_strength == "supported")
        mapping_coverage = "LOW" if mapping_count <= 1 else "MODERATE" if mapping_count < 6 else "HIGH"
        lines.insert(1, f"Confirmed ATT&CK mapping coverage: {mapping_coverage} ({mapping_count} directly supported technique mapping(s))")
        if security_events:
            lines.insert(2, "Security observations:")
            lines[3:3] = [f"  - {event['timestamp']} {event['event_type']}: {event['evidence']}" for event in security_events]
            lines.insert(3 + len(security_events), "")
        supported = [ext for ext in extractions if ext.evidence_strength == "supported"]
        if supported:
            lines.extend(f"  - {ext.technique_id} {ext.technique_name}: {ext.evidence}" for ext in supported)
        else:
            lines.append("  - No newly confirmed techniques in this message")

        lines.append("Inferred / requires validation:")
        inferred = [ext for ext in extractions if ext.evidence_strength == "inferred"]
        if inferred:
            lines.extend(f"  - {ext.technique_id} {ext.technique_name}: {ext.evidence}" for ext in inferred)
        else:
            lines.append("  - None")

        lines.append("Unsupported as observed facts:")
        predicted_ids = {p.technique_id for p in forecast.predictions} if forecast else set()
        unsupported_ids = sorted(predicted_ids - set(current_techniques))
        if unsupported_ids:
            names = []
            for tid in unsupported_ids:
                tech = self.attack_knowledge.get_technique(tid)
                names.append(f"{tid} {tech.name if tech else ''}".strip())
            lines.append("  - No direct incident evidence for forecast candidates: " + ", ".join(names))
        else:
            lines.append("  - No additional unsupported forecast claims")
        return "\n".join(lines)

    def generate_explanation(
        self,
        extractions: List[ExtractionResult],
        current_techniques: List[str],
        stage: str,
        forecast: Optional[Forecast],
        user_text: str,
    ) -> str:
        """Generate the grounded response for structured observation results."""
        return self._build_observation_response(
            extractions=extractions,
            current_techniques=current_techniques,
            stage=stage,
            forecast=forecast,
            user_text=user_text,
        )

    def _generate_forecast_explanation(
        self,
        forecast: Forecast,
        stage: str,
        evidence_ledger: str,
    ) -> str:
        """Generate a grounded explanation of the forecast results."""
        if not forecast.predictions:
            return "No predictions available."

        top_pred = forecast.predictions[0]
        # Retrieve ATT&CK knowledge
        top_tech = self.attack_knowledge.get_technique(top_pred.technique_id)
        tactics = self.attack_knowledge.get_tactic_for_technique(top_pred.technique_id)
        tactic_names = ", ".join(t.name for t in tactics) if tactics else top_pred.tactic

        # Try LLM if online
        if self.ollama_client and self.ollama_client.is_available():
            grounding_contexts = self.retriever.retrieve_technique_context([top_pred.technique_id])
            grounding_text = "\n".join(c.content for c in grounding_contexts)

            canonical_records = []
            for tid in forecast.input_techniques:
                tech = self.attack_knowledge.get_technique(tid)
                tactics_for_technique = self.attack_knowledge.get_tactic_for_technique(tid)
                if tech:
                    canonical_records.append(
                        f"{tid} | Name: {tech.name} | Tactic: "
                        f"{', '.join(t.name for t in tactics_for_technique)}"
                    )

            pred_summary = "\n".join(
                f"- {p.technique_id} ({self.attack_knowledge.get_technique(p.technique_id).name if self.attack_knowledge.get_technique(p.technique_id) else p.technique_name}): "
                f"{round(p.probability*100, 1)}% [{', '.join(t.name for t in self.attack_knowledge.get_tactic_for_technique(p.technique_id)) or p.tactic}]"
                for p in forecast.predictions
            )

            # Get faithfulness evidence for the top prediction
            faithfulness_evidence = ""
            try:
                # The top prediction's technique is what we're explaining
                # Audit what observed factors drive this prediction
                observed_techs = forecast.input_techniques
                report = faithfulness_report(
                    self.forecast_engine,
                    observed_techs,
                    claimed_factors=observed_techs,  # audit all observed as claimed factors
                    target_technique=top_pred.technique_id,
                    tolerance=0.01,
                )
                # Summarize the faithfulness findings
                material = report.material_factors
                unfaithful = report.unfaithful_factors
                if material:
                    faithfulness_evidence = f"\nModel sensitivity evidence (ablation):\n"
                    for m in material:
                        s = report.saliencies[material.index(m)] if hasattr(report, 'saliencies') else None
                        delta = getattr(s, 'absolute_change', 0.0) if s else 0.0
                        faithfulness_evidence += f"  {m}: ΔP={delta:.3f} (material)\n"
                    for u in unfaithful:
                        faithfulness_evidence += f"  {u}: negligible influence (<0.01)\n"
            except Exception:
                pass  # Fail silently if faithfulness analysis fails

            prompt = EXPLANATION_PROMPT.format(
                grounding_context=grounding_text,
                observed_techniques=", ".join(forecast.input_techniques),
                canonical_observations="\n".join(canonical_records),
                evidence_ledger=evidence_ledger,
                current_stage=stage,
                forecast_results=pred_summary,
                confidence=forecast.confidence,
                support=forecast.support,
            )
            # Inject faithfulness evidence into the prompt if available
            if faithfulness_evidence:
                prompt = prompt.replace(
                    "Provide a clear, professional explanation.",
                    f"{faithfulness_evidence}\nProvide a clear, professional explanation that references the model sensitivity evidence above."
                )
            llm_explanation = self.ollama_client.generate(prompt, temperature=0.3)
            if llm_explanation and len(llm_explanation.strip()) > 20 and "%" not in llm_explanation:
                return llm_explanation.strip()

        # Deterministic grounded fallback
        observed_str = ", ".join(forecast.input_techniques)
        desc_snippet = top_tech.description[:160] + "..." if top_tech and top_tech.description else ""
        return (
            f"Observed Evidence: [{observed_str}] is recorded in the incident state.\n"
            f"Forecast Output: the specialist model ranks {top_pred.technique_id} "
            f"({top_tech.name if top_tech else top_pred.technique_name}) highest. "
            f"\nModel Inference: no direct evidence of this predicted behavior was supplied; "
            "the ranking comes from learned sequence patterns and should not be read as an observed event. "
            f"Catalog context: {tactic_names}. {desc_snippet}\n"
            "Analyst Interpretation: validate the prediction against additional telemetry before treating it as an operational priority."
        )

    def _handle_what_if(
        self,
        user_text: str,
        record_message: bool = True,
        baseline_forecast: Optional[Forecast] = None,
    ) -> AgentResponse:
        """Simulate a defensive intervention and explain its impact."""
        defenses = self._resolve_defense_bundle(user_text)
        if len(defenses) > 1:
            return self._handle_defense_bundle(defenses, baseline_forecast=baseline_forecast)
        defense = defenses[0] if defenses else None

        if not defense:
            # Fallback search keywords
            tokens = ["isolate", "isolat", "revoke", "mfa", "block", "patch", "segment", "password", "disable", "disabl"]
            for token in tokens:
                if token in user_text.lower():
                    matches = self.defense_knowledge.search_defenses(token)
                    if matches:
                        defense = matches[0]
                        break

        if not defense:
            available = ", ".join(f"`{d.name}` ({d.defense_id})" for d in self.defense_knowledge.get_all_defenses()[:6])
            text = (
                "I couldn't identify the specific defense you'd like to simulate.\n"
                f"Available defenses include:\n{available}\n\n"
                "Try: `What happens if we isolate the compromised host?` or `/counterfactual DEF-01`"
            )
            return AgentResponse(text=text)

        sequence_for_forecast = self.incident_state.get_technique_sequence()
        if not sequence_for_forecast:
            return AgentResponse(
                text=(
                    "FORECAST STATUS: INSUFFICIENT EVIDENCE\n"
                    "Reason: insufficient validated observations / sequence context for defense simulation."
                )
            )

        if not self.counterfactual_engine or not self.counterfactual_engine.is_available():
            return AgentResponse(text="Counterfactual engine is not available (model weights not loaded).")

        if baseline_forecast is None:
            baseline_forecast = self.run_baseline_forecast()

        result: CounterfactualResult = self.counterfactual_engine.simulate_defense(
            observed_techniques=sequence_for_forecast,
            defense_id=defense.defense_id,
            baseline=baseline_forecast,
        )

        # Record counterfactual in state
        self.incident_state.add_forecast(
            input_techniques=sequence_for_forecast,
            predictions=result.counterfactual.to_dict_list(),
            confidence=result.counterfactual.confidence,
            support=result.counterfactual.support,
            is_counterfactual=True,
            defense_applied=defense.defense_id,
            defense_name=defense.name,
        )

        # Build response text — reuse shared formatter for consistency (Items 4, 5, 17)
        lines = [
            "§5  COUNTERFACTUAL EFFECT",
            "",
        ]
        lines.extend(self._format_counterfactual_result(result, include_table=True))

        response_text = "\n".join(lines)
        if record_message:
            self.memory.add_assistant_message(response_text)

        return AgentResponse(
            text=response_text,
            counterfactual=result,
            incident_stage=self.incident_state.attack_stage,
        )

    def _generate_counterfactual_explanation(self, result: CounterfactualResult) -> str:
        """Ask the local LLM to explain only the structured simulation result."""
        if not self.ollama_client or not self.ollama_client.is_available():
            return ""
        prompt = WHATIF_EXPLANATION_PROMPT.format(
            defense_name=result.defense.name,
            defense_description=getattr(result.defense, "description", result.defense.name),
            baseline=json.dumps(result.baseline.to_dict_list(), default=str),
            counterfactual=json.dumps(result.counterfactual.to_dict_list(), default=str),
            fingerprint=json.dumps(result.fingerprint.to_dict(), default=str),
        )
        try:
            reply = self.ollama_client.generate(prompt, temperature=0.3)
            unsafe_claim = re.search(
                r"\b(because|blocks?|prevents?|forces?|pivot|bypass|rel(?:y|ies)|causes?|ensures?)\b"
                r"|attacker\s+(?:may|will|would)",
                reply or "",
                re.IGNORECASE,
            )
            if reply and len(reply.strip()) > 20 and "%" not in reply and not unsafe_claim:
                return reply.strip()
        except Exception as exc:
            logger.warning("Counterfactual explanation error: %s", exc)
        suppressed = [s.technique_id for s in result.fingerprint.shifts if s.shift < 0][:3]
        increased = [s.technique_id for s in result.fingerprint.shifts if s.shift > 0][:3]
        suppressed_text = ", ".join(suppressed) if suppressed else "none identified"
        increased_text = ", ".join(increased) if increased else "none identified"
        return (
            "Model inference: under the simulated defense, the model assigns lower "
            f"probability to {suppressed_text} and redistributes probability toward "
            f"{increased_text}. These are modelled distribution changes, not observed "
            "attacker adaptations or guaranteed defensive effects."
        )
