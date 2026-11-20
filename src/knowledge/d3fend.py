"""
CHANAKYA Knowledge — Defense Catalog Loader & Retrieval

Loads the local defense catalog and provides defense matching,
lookup, and probability-modifier retrieval for counterfactual simulation.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from rapidfuzz import fuzz, process


@dataclass
class Defense:
    """A single defensive action with modelled effects."""
    defense_id: str
    name: str
    description: str
    d3fend_id: str
    d3fend_name: str
    mitigates_techniques: List[str]
    reduces_tactics: List[str]
    probability_modifier: float
    side_effects: List[str]
    increases_techniques: List[str]
    increase_modifier: float
    keywords: List[str]


class DefenseKnowledge:
    """
    Local defense knowledge store.
    Provides defense matching from natural-language descriptions
    and retrieves probability modifiers for counterfactual simulation.
    """

    def __init__(self, catalog_path: str):
        self.catalog_path = Path(catalog_path)
        self.defenses: Dict[str, Defense] = {}
        self._keyword_index: Dict[str, List[str]] = {}
        self._load()

    def _load(self):
        """Load the defense catalog from JSON."""
        if not self.catalog_path.exists():
            raise FileNotFoundError(
                f"Defense catalog not found: {self.catalog_path}"
            )

        with open(self.catalog_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for did, ddata in data.get("defenses", {}).items():
            defense = Defense(
                defense_id=did,
                name=ddata["name"],
                description=ddata.get("description", ""),
                d3fend_id=ddata.get("d3fend_id", ""),
                d3fend_name=ddata.get("d3fend_name", ""),
                mitigates_techniques=ddata.get("mitigates_techniques", []),
                reduces_tactics=ddata.get("reduces_tactics", []),
                probability_modifier=ddata.get("probability_modifier", 0.0),
                side_effects=ddata.get("side_effects", []),
                increases_techniques=ddata.get("increases_techniques", []),
                increase_modifier=ddata.get("increase_modifier", 0.0),
                keywords=ddata.get("keywords", []),
            )
            self.defenses[did] = defense

            # Build keyword index
            for kw in defense.keywords:
                kw_lower = kw.lower()
                if kw_lower not in self._keyword_index:
                    self._keyword_index[kw_lower] = []
                self._keyword_index[kw_lower].append(did)

    def get_defense(self, defense_id: str) -> Optional[Defense]:
        """Get defense by ID."""
        return self.defenses.get(defense_id)

    def match_defense(self, user_text: str) -> Optional[Defense]:
        """
        Match a user's natural-language defense description to a catalog entry.
        Uses keyword matching and fuzzy search.
        """
        user_lower = user_text.lower()

        # Direct keyword match
        best_score = 0
        best_did = None

        for did, defense in self.defenses.items():
            score = 0
            for kw in defense.keywords:
                if kw.lower() in user_lower:
                    score += len(kw)  # Longer keyword matches score higher
            if score > best_score:
                best_score = score
                best_did = did

        if best_did and best_score > 5:
            return self.defenses[best_did]

        # Fuzzy match on defense names
        names = {d.name: did for did, d in self.defenses.items()}
        results = process.extract(
            user_text, list(names.keys()), scorer=fuzz.WRatio, limit=1
        )
        if results and results[0][1] > 65:
            return self.defenses[names[results[0][0]]]

        return None

    def match_multiple_defenses(self, user_text: str) -> List[Defense]:
        """Match multiple defenses from a description."""
        user_lower = user_text.lower()
        matched = []

        for did, defense in self.defenses.items():
            for kw in defense.keywords:
                if kw.lower() in user_lower:
                    matched.append(defense)
                    break

        return matched if matched else []

    def get_all_defenses(self) -> List[Defense]:
        """Return all defense objects."""
        return list(self.defenses.values())

    def search_defenses(self, query: str) -> List[Defense]:
        """Search defenses by keyword or partial name match."""
        matched = self.match_multiple_defenses(query)
        if not matched:
            single = self.match_defense(query)
            if single:
                matched = [single]
        return matched

    def get_all_defense_names(self) -> List[str]:
        """Return all defense names for display."""
        return [d.name for d in self.defenses.values()]

    def get_all_defense_ids(self) -> List[str]:
        """Return all defense IDs."""
        return list(self.defenses.keys())

    def get_defenses_for_technique(self, technique_id: str) -> List[Defense]:
        """Find defenses that mitigate a specific technique."""
        return [
            d for d in self.defenses.values()
            if technique_id in d.mitigates_techniques
        ]

    @property
    def num_defenses(self) -> int:
        return len(self.defenses)
