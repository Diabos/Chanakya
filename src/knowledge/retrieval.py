"""
CHANAKYA Knowledge — Retrieval Layer

Provides context retrieval for LLM grounding.
All LLM responses about ATT&CK techniques should be grounded
in retrieved knowledge, not invented from the LLM's training data.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass

from src.knowledge.attack import AttackKnowledge, Technique
from src.knowledge.d3fend import DefenseKnowledge, Defense


@dataclass
class RetrievedContext:
    """A piece of retrieved knowledge with provenance."""
    content: str
    source: str  # e.g., "MITRE ATT&CK — T1078 Valid Accounts"
    source_type: str  # "attack_catalog", "defense_catalog", "incident_state", "forecast_model"
    confidence: float = 1.0


class KnowledgeRetriever:
    """
    Retrieval layer that provides grounded context to the LLM.
    Ensures the LLM's responses are anchored in verified knowledge sources.
    """

    def __init__(
        self,
        attack_knowledge: AttackKnowledge,
        defense_knowledge: DefenseKnowledge,
    ):
        self.attack = attack_knowledge
        self.defense = defense_knowledge

    def retrieve_technique_context(self, technique_ids: List[str]) -> List[RetrievedContext]:
        """Retrieve detailed context for a list of technique IDs."""
        contexts = []
        for tid in technique_ids:
            tech = self.attack.get_technique(tid)
            if tech:
                tactics = self.attack.get_tactic_for_technique(tid)
                tactic_names = ", ".join(t.name for t in tactics)
                content = (
                    f"Technique: {tech.technique_id} — {tech.name}\n"
                    f"Tactics: {tactic_names}\n"
                    f"Description: {tech.description}"
                )
                contexts.append(RetrievedContext(
                    content=content,
                    source=f"MITRE ATT&CK — {tech.technique_id} {tech.name}",
                    source_type="attack_catalog",
                ))
        return contexts

    def retrieve_defense_context(self, defense_id: str) -> Optional[RetrievedContext]:
        """Retrieve context for a defense action."""
        defense = self.defense.get_defense(defense_id)
        if not defense:
            return None
        content = (
            f"Defense: {defense.name}\n"
            f"D3FEND: {defense.d3fend_id} — {defense.d3fend_name}\n"
            f"Description: {defense.description}\n"
            f"Mitigates: {', '.join(defense.mitigates_techniques)}\n"
            f"Side Effects: {'; '.join(defense.side_effects)}"
        )
        return RetrievedContext(
            content=content,
            source=f"CHANAKYA Defense Catalog — {defense.name}",
            source_type="defense_catalog",
        )

    def retrieve_defenses_for_techniques(self, technique_ids: List[str]) -> List[RetrievedContext]:
        """Find available defenses for observed techniques."""
        contexts = []
        seen = set()
        for tid in technique_ids:
            defenses = self.defense.get_defenses_for_technique(tid)
            for d in defenses:
                if d.defense_id not in seen:
                    seen.add(d.defense_id)
                    ctx = self.retrieve_defense_context(d.defense_id)
                    if ctx:
                        contexts.append(ctx)
        return contexts

    def build_grounding_context(
        self,
        technique_ids: List[str],
        include_defenses: bool = False,
    ) -> str:
        """
        Build a grounding context string for the LLM.
        This text is prepended to LLM prompts to ground responses.
        """
        parts = []
        tech_contexts = self.retrieve_technique_context(technique_ids)
        if tech_contexts:
            parts.append("=== RETRIEVED ATT&CK KNOWLEDGE ===")
            for ctx in tech_contexts:
                parts.append(f"\n[Source: {ctx.source}]")
                parts.append(ctx.content)

        if include_defenses:
            defense_contexts = self.retrieve_defenses_for_techniques(technique_ids)
            if defense_contexts:
                parts.append("\n=== AVAILABLE DEFENSES ===")
                for ctx in defense_contexts:
                    parts.append(f"\n[Source: {ctx.source}]")
                    parts.append(ctx.content)

        return "\n".join(parts)
