"""
CHANAKYA LLM Schema Definitions

Defines the structured formats for LLM extraction and tool calling.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class ExtractionSchema:
    """Schema for ATT&CK technique extraction from LLM."""
    technique_ids: List[str] = field(default_factory=list)
    assets_mentioned: List[str] = field(default_factory=list)
    attack_stage: str = ""
    summary: str = ""


@dataclass
class ToolCall:
    """A structured tool call from the LLM."""
    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""


@dataclass
class IntentClassification:
    """Classified user intent."""
    intent: str  # "report_incident", "ask_forecast", "ask_whatif", "ask_explain",
                 # "ask_brief", "ask_status", "ask_paths", "ask_techniques",
                 # "ask_defenses", "general_question", "command"
    confidence: float = 0.0
    entities: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_keyword(user_text: str) -> "IntentClassification":
        """Quick intent classification from keywords (no LLM needed)."""
        text_lower = user_text.lower().strip()

        # Command detection
        if text_lower.startswith("/"):
            return IntentClassification(intent="command", confidence=1.0)

        # What-if detection
        whatif_keywords = [
            "what if", "what happens if", "what would happen",
            "if we", "suppose we", "imagine we", "simulate",
            "what about", "could we", "should we", "let's try",
        ]
        for kw in whatif_keywords:
            if kw in text_lower:
                return IntentClassification(
                    intent="ask_whatif", confidence=0.85,
                    entities={"defense_text": user_text},
                )

        # Forecast request
        forecast_keywords = [
            "forecast", "predict", "what will", "what might",
            "next move", "next step", "what's next", "what could happen",
            "anticipate", "expect",
        ]
        for kw in forecast_keywords:
            if kw in text_lower:
                return IntentClassification(intent="ask_forecast", confidence=0.8)

        # Explanation request
        explain_keywords = [
            "why", "explain", "how come", "reason", "because",
            "what makes", "what drives", "ranked highest",
            "ranked first",
        ]
        for kw in explain_keywords:
            if kw in text_lower:
                return IntentClassification(intent="ask_explain", confidence=0.8)

        # Brief request
        brief_keywords = [
            "brief", "report", "summary", "incident brief",
            "incident report", "summarize", "write up", "writeup",
        ]
        for kw in brief_keywords:
            if kw in text_lower:
                return IntentClassification(intent="ask_brief", confidence=0.85)

        # Status
        status_keywords = [
            "status", "current state", "where are we", "current stage",
        ]
        for kw in status_keywords:
            if kw in text_lower:
                return IntentClassification(intent="ask_status", confidence=0.8)

        # Attack paths
        path_keywords = [
            "path", "paths", "attack path", "alternative", "alternatives",
            "scenarios", "routes",
        ]
        for kw in path_keywords:
            if kw in text_lower:
                return IntentClassification(intent="ask_paths", confidence=0.8)

        # Technique info
        tech_keywords = [
            "technique", "techniques", "what is t", "tell me about t",
        ]
        for kw in tech_keywords:
            if kw in text_lower:
                return IntentClassification(intent="ask_techniques", confidence=0.7)

        # Defense info
        defense_keywords = [
            "defense", "defenses", "mitigation", "mitigations",
            "countermeasure", "available defense",
        ]
        for kw in defense_keywords:
            if kw in text_lower:
                return IntentClassification(intent="ask_defenses", confidence=0.75)

        # Compare
        compare_keywords = [
            "compare", "difference", "comparison", "versus", "vs",
            "baseline", "counterfactual",
        ]
        for kw in compare_keywords:
            if kw in text_lower:
                return IntentClassification(intent="ask_explain", confidence=0.7)

        # Incident description (contains attack-related terms)
        attack_indicators = [
            "attacker", "adversary", "compromise", "attack",
            "breach", "intrusion", "malware", "phishing",
            "exploit", "enumerate", "scan", "dump",
            "credential", "lateral", "escalat", "exfiltrat",
            "authenticated", "accessed", "gained access",
            "discovered", "observed", "detected", "found",
        ]
        for kw in attack_indicators:
            if kw in text_lower:
                return IntentClassification(
                    intent="report_incident", confidence=0.7,
                    entities={"incident_text": user_text},
                )

        # Uncertain observations
        uncertain_keywords = [
            "uncertain", "unverified", "which observations",
            "confidence", "verify",
        ]
        for kw in uncertain_keywords:
            if kw in text_lower:
                return IntentClassification(intent="ask_status", confidence=0.6)

        # Default: general question
        return IntentClassification(intent="general_question", confidence=0.5)
