"""
CHANAKYA ATT&CK Parser — Constrained Technique Extraction

Extracts ATT&CK technique IDs from natural language descriptions.
Uses the LLM for extraction but constrains results to the approved catalog.
Never allows the LLM to invent arbitrary ATT&CK IDs.
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from src.knowledge.attack import AttackKnowledge


@dataclass
class ExtractionResult:
    """Result of ATT&CK extraction from text."""
    technique_id: str
    technique_name: str
    confidence: str  # "high", "medium", "low"
    verified: bool  # Whether validated against catalog
    needs_review: bool  # Whether analyst should verify
    match_source: str  # "llm_extraction", "keyword_match", "explicit_id"
    evidence_strength: str = "inferred"  # "supported", "inferred", or "unsupported"
    evidence: str = ""


class AttackValidator:
    """
    Validates and constrains ATT&CK technique extraction.
    Ensures only real, catalogued technique IDs are used.
    """

    def __init__(self, attack_knowledge: AttackKnowledge):
        self.attack = attack_knowledge
        # Keyword mapping for common cyber-attack descriptions
        self._keyword_map = self._build_keyword_map()

    def _build_keyword_map(self) -> Dict[str, List[str]]:
        """Build a keyword-to-technique mapping for fast lookup."""
        return {
            # Initial Access
            "phishing": ["T1566"],
            "spear phishing": ["T1566"],
            "spearphishing": ["T1566"],
            "drive-by": ["T1189"],
            "drive by compromise": ["T1189"],
            "exploit public": ["T1190"],
            "web shell": ["T1505"],
            "valid account": ["T1078"],
            "valid accounts": ["T1078"],
            "employee account": ["T1078"],
            "user account": ["T1078"],
            "compromised employee account": ["T1078"],
            "account compromise": ["T1078"],
            "stolen account": ["T1078"],
            "compromised account": ["T1078"],
            "employee credentials": ["T1078"],
            "compromised employee credentials": ["T1078"],
            "stolen employee credentials": ["T1078"],
            "compromised credentials": ["T1078"],
            "stolen credentials": ["T1078"],
            "legitimate credentials": ["T1078"],
            "supply chain": ["T1195"],
            "trusted relationship": ["T1199"],
            "external remote service": ["T1133"],
            "vpn": ["T1133"],
            "rdp": ["T1021"],

            # Execution
            "powershell": ["T1059"],
            "command line": ["T1059"],
            "cmd": ["T1059"],
            "script": ["T1059"],
            "scripting": ["T1059"],
            "bash": ["T1059"],
            "wmi": ["T1047"],
            "windows management instrumentation": ["T1047"],
            "scheduled task": ["T1053"],
            "cron job": ["T1053"],

            # Persistence
            "registry run key": ["T1547"],
            "startup folder": ["T1547"],
            "autostart": ["T1547"],
            "boot": ["T1547"],
            "create account": ["T1136"],
            "new account": ["T1136"],
            "backdoor account": ["T1136"],
            "web shell persistence": ["T1505"],

            # Privilege Escalation
            "privilege escalation": ["T1068"],
            "escalate privileges": ["T1068"],
            "exploit for privilege": ["T1068"],
            "local exploit": ["T1068"],
            "process injection": ["T1055"],
            "dll injection": ["T1055"],
            "token manipulation": ["T1134"],
            "access token": ["T1134"],

            # Defense Evasion
            "obfuscat": ["T1027"],
            "masquerad": ["T1036"],
            "disable antivirus": ["T1562"],
            "disable security": ["T1562"],
            "impair defense": ["T1562"],
            "clear logs": ["T1070"],
            "delete logs": ["T1070"],
            "indicator removal": ["T1070"],
            "modify registry": ["T1112"],

            # Credential Access
            "credential dump": ["T1003"],
            "dumping credentials": ["T1003"],
            "mimikatz": ["T1003"],
            "lsass": ["T1003"],
            "sam database": ["T1003"],
            "ntds": ["T1003"],
            "hashdump": ["T1003"],
            "password hash": ["T1003"],
            "brute force": ["T1110"],
            "password spray": ["T1110"],
            "credential spray": ["T1110"],
            "keylog": ["T1056"],
            "kerberoast": ["T1558"],
            "golden ticket": ["T1558"],
            "silver ticket": ["T1558"],
            "password store": ["T1555"],
            "credential store": ["T1555"],

            # Discovery
            "account discovery": ["T1087"],
            "enumerate user": ["T1087"],
            "enumerate users": ["T1087"],
            "enumerating users": ["T1087"],
            "enumerating domain users": ["T1087"],
            "enumerate account": ["T1087"],
            "enumerate accounts": ["T1087"],
            "enumerating accounts": ["T1087"],
            "enumerate domain": ["T1087"],
            "domain user": ["T1087"],
            "domain users": ["T1087"],
            "user enumeration": ["T1087"],
            "account discovery": ["T1087"],
            "domain group": ["T1087", "T1069"],
            "domain groups": ["T1087", "T1069"],
            "list user": ["T1087"],
            "list users": ["T1087"],
            "whoami": ["T1033"],
            "system owner": ["T1033"],
            "current user": ["T1033"],
            "network scan": ["T1046"],
            "port scan": ["T1046"],
            "service discovery": ["T1046"],
            "network share": ["T1135"],
            "shared drive": ["T1135"],
            "file discovery": ["T1083"],
            "directory listing": ["T1083"],
            "remote system": ["T1018"],
            "host discovery": ["T1018"],
            "system information": ["T1082"],
            "system info": ["T1082"],
            "ipconfig": ["T1016"],
            "ifconfig": ["T1016"],
            "network configuration": ["T1016"],
            "domain trust": ["T1482"],
            "trust relationship": ["T1482"],
            "permission group": ["T1069"],
            "admin group": ["T1069"],
            "process discovery": ["T1057"],
            "process list": ["T1057"],
            "net user": ["T1087"],
            "net group": ["T1069"],

            # Lateral Movement
            "lateral movement": ["T1021"],
            "remote service": ["T1021"],
            "remote desktop": ["T1021"],
            "ssh": ["T1021"],
            "smb": ["T1021"],
            "psexec": ["T1021"],
            "wmic": ["T1047"],
            "pass the hash": ["T1550"],
            "pass the ticket": ["T1550"],
            "internal spearphishing": ["T1534"],
            "tool transfer": ["T1570"],
            "lateral tool": ["T1570"],
            "exploit remote": ["T1210"],

            # Collection
            "screen capture": ["T1113"],
            "screenshot": ["T1113"],
            "keylogger": ["T1056"],
            "clipboard": ["T1115"],
            "email collection": ["T1114"],
            "data staged": ["T1074"],
            "staging data": ["T1074"],
            "archive data": ["T1560"],
            "compress data": ["T1560"],
            "zip data": ["T1560"],

            # Command and Control
            "c2": ["T1071"],
            "c&c": ["T1071"],
            "command and control": ["T1071"],
            "beacon": ["T1071"],
            "cobalt strike": ["T1071"],
            "reverse shell": ["T1059"],
            "encrypted channel": ["T1573"],
            "dns tunnel": ["T1572"],
            "proxy": ["T1090"],
            "remote access tool": ["T1219"],
            "rat": ["T1219"],
            "ingress tool transfer": ["T1105"],
            "download tool": ["T1105"],

            # Exfiltration
            "exfiltrat": ["T1041"],
            "data theft": ["T1041"],
            "steal data": ["T1041"],
            "upload data": ["T1567"],
            "cloud storage exfil": ["T1567"],

            # Impact
            "ransomware": ["T1486"],
            "encrypt files": ["T1486"],
            "data encrypted": ["T1486"],
            "wipe": ["T1561"],
            "destroy data": ["T1485"],
            "data destruction": ["T1485"],
            "defacement": ["T1491"],
            "denial of service": ["T1499"],
            "ddos": ["T1498"],
            "dos": ["T1499"],
            "service stop": ["T1489"],
            "resource hijacking": ["T1496"],
            "cryptomining": ["T1496"],
        }

    def extract_explicit_ids(self, text: str) -> List[str]:
        """Extract explicitly mentioned technique IDs from text (e.g., T1078)."""
        pattern = r'\bT\d{4}(?:\.\d{3})?\b'
        matches = re.findall(pattern, text)
        return [m for m in matches if self.attack.is_valid_technique(m)]

    def extract_from_keywords(self, text: str) -> List[ExtractionResult]:
        """Extract techniques using keyword matching."""
        text_lower = text.lower()
        found: Dict[str, ExtractionResult] = {}

        for keyword, technique_ids in self._keyword_map.items():
            pattern = r'\b' + re.escape(keyword) + r'\b'
            if re.search(pattern, text_lower):
                for tid in technique_ids:
                    if tid not in found and self.attack.is_valid_technique(tid):
                        tech = self.attack.get_technique(tid)
                        if tech:
                            found[tid] = ExtractionResult(
                                technique_id=tid,
                                technique_name=tech.name,
                                confidence="high",
                                verified=True,
                                needs_review=False,
                                match_source="keyword_match",
                                evidence_strength="supported",
                                evidence=f"Matched incident phrase: {keyword}",
                            )
        return list(found.values())

    def validate_llm_extraction(
        self, llm_technique_ids: List[str]
    ) -> Tuple[List[ExtractionResult], List[str]]:
        """
        Validate technique IDs extracted by the LLM.
        Returns (valid_results, invalid_ids).
        """
        valid = []
        invalid = []

        for tid in llm_technique_ids:
            tid = tid.strip().upper()
            if not re.match(r'^T\d{4}(\.\d{3})?$', tid):
                invalid.append(tid)
                continue

            if self.attack.is_valid_technique(tid):
                tech = self.attack.get_technique(tid)
                valid.append(ExtractionResult(
                    technique_id=tid,
                    technique_name=tech.name if tech else "Unknown",
                    confidence="low",
                    verified=True,
                    needs_review=True,
                    match_source="llm_extraction",
                    evidence_strength="inferred",
                    evidence="Candidate technique — insufficient supporting evidence in the incident text",
                ))
            else:
                invalid.append(tid)

        return valid, invalid

    def extract_all(
        self,
        text: str,
        llm_ids: Optional[List[str]] = None,
    ) -> List[ExtractionResult]:
        """
        Combined extraction: explicit IDs + keywords + LLM extraction.
        Deduplicates and validates all results.
        """
        results: Dict[str, ExtractionResult] = {}

        # 1. Explicit IDs in text
        explicit = self.extract_explicit_ids(text)
        for tid in explicit:
            tech = self.attack.get_technique(tid)
            if tech:
                results[tid] = ExtractionResult(
                    technique_id=tid,
                    technique_name=tech.name,
                    confidence="high",
                    verified=True,
                    needs_review=False,
                    match_source="explicit_id",
                    evidence_strength="supported",
                    evidence="Explicit ATT&CK ID in analyst text",
                )

        # 2. Keyword matching
        keyword_results = self.extract_from_keywords(text)
        for r in keyword_results:
            if r.technique_id not in results:
                results[r.technique_id] = r

        # 3. LLM extraction (if provided)
        if llm_ids:
            valid, _ = self.validate_llm_extraction(llm_ids)
            for r in valid:
                if r.technique_id not in results:
                    results[r.technique_id] = r

        return list(results.values())
