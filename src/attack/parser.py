"""
CHANAKYA ATT&CK Parser

High-level parser that combines LLM extraction with constrained validation.
The LLM proposes technique IDs, but only validated ones pass through.
"""

import re
from typing import List, Optional, Tuple

from src.attack.attck_validator import AttackValidator, ExtractionResult
from src.knowledge.attack import AttackKnowledge


class AttackParser:
    """
    Parses natural language incident descriptions into ATT&CK technique mappings.

    Pipeline:
      Natural language → keyword extraction → LLM extraction → constrained validation → structured output
    """

    def __init__(self, attack_knowledge: AttackKnowledge):
        self.attack = attack_knowledge
        self.validator = AttackValidator(attack_knowledge)

    def parse(
        self,
        text: str,
        llm_technique_ids: Optional[List[str]] = None,
    ) -> List[ExtractionResult]:
        """
        Parse text and return validated ATT&CK technique extractions.

        Args:
            text: Natural language description of attacker behavior
            llm_technique_ids: Optional list of technique IDs extracted by the LLM

        Returns:
            List of validated ExtractionResult objects
        """
        return self.validator.extract_all(text, llm_ids=llm_technique_ids)

    def get_extraction_prompt(self, user_text: str) -> str:
        """
        Generate the prompt for the LLM to extract technique IDs.
        The LLM's response will be validated against the catalog.
        """
        return (
            "You are a cybersecurity analyst. Extract MITRE ATT&CK technique IDs "
            "from the following incident description. "
            "Return ONLY a JSON list of technique IDs (e.g., [\"T1078\", \"T1087\"]). "
            "Do NOT invent technique IDs. Only use IDs you are confident about.\n\n"
            f"Incident description:\n{user_text}\n\n"
            "Respond with ONLY the JSON list, no other text."
        )

    def parse_llm_response(self, llm_response: str) -> List[str]:
        """
        Parse the LLM's response to extract technique IDs.
        Handles various response formats gracefully.
        """
        # Try to find a JSON array
        match = re.search(r'\[([^\]]*)\]', llm_response)
        if match:
            content = match.group(1)
            # Extract T-IDs from the array content
            ids = re.findall(r'T\d{4}(?:\.\d{3})?', content)
            return ids

        # Fallback: just find all T-IDs in the response
        ids = re.findall(r'T\d{4}(?:\.\d{3})?', llm_response)
        return ids

    def extract_security_events(self, text: str) -> List[dict]:
        """Extract directly stated, timestamped security signals without ATT&CK inference."""
        events = []
        matches = list(re.finditer(r"(?P<timestamp>\b\d{2}:\d{2}\b)(?P<body>.*?)(?=\b\d{2}:\d{2}\b|$)", text, re.IGNORECASE | re.DOTALL))
        segments = []
        for match in matches:
            body = match.group("body").strip()
            body = re.sub(r"^\s*[,;:-]\s*", "", body)
            body = re.sub(r"\s+At\s*$", "", body, flags=re.IGNORECASE).strip()
            segments.append((match.group("timestamp"), body))
        if not segments:
            segments = [("", text.strip())]

        rules = [
            ("multi_system_authentication", r"authenticat\w+.*(?:domain controller|file servers?|internal hosts?)"),
            ("privileged_account_authentication", r"privileged domain account.*authenticat"),
            ("internal_smb_connections", r"outbound SMB connections?|SMB connections?"),
            ("encoded_powershell_execution", r"PowerShell.*encoded command|encoded command.*PowerShell"),
            ("credential_process_access", r"access to several credential-related processes|credential-related processes"),
            ("repeated_internal_host_connections", r"repeated connections?.*internal host|another internal host"),
        ]
        for timestamp, body in segments:
            for event_type, pattern in rules:
                if re.search(pattern, body, re.IGNORECASE | re.DOTALL):
                    events.append({
                        "timestamp": timestamp,
                        "event_type": event_type,
                        "evidence": body,
                        "source": "analyst_input",
                    })
        return events

    def determine_attack_stage(self, technique_ids: List[str]) -> str:
        """Determine the current attack stage from observed techniques."""
        tactic_order = {
            "Reconnaissance": 1, "Resource Development": 2,
            "Initial Access": 3, "Execution": 4,
            "Persistence": 5, "Privilege Escalation": 6,
            "Defense Evasion": 7, "Credential Access": 8,
            "Discovery": 9, "Lateral Movement": 10,
            "Collection": 11, "Command and Control": 12,
            "Exfiltration": 13, "Impact": 14,
        }

        observed_tactics = set()
        for tid in technique_ids:
            tactics = self.attack.get_tactic_for_technique(tid)
            # Use the catalog's primary tactic for display. Including every
            # associated tactic makes one technique look like several observed
            # stages even when those tactics are alternative ATT&CK mappings.
            if tactics:
                observed_tactics.add(tactics[0].name)

        if not observed_tactics:
            return "Unknown"

        # Preserve every observed tactic; collapsing to only the first and last
        # hides discovery/execution evidence in mixed-stage incidents.
        sorted_tactics = sorted(
            observed_tactics,
            key=lambda t: tactic_order.get(t, 99),
        )

        if len(sorted_tactics) == 1:
            return sorted_tactics[0]

        return " → ".join(sorted_tactics)
