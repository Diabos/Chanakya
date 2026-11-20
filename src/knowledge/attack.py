"""
CHANAKYA Knowledge — ATT&CK Catalog Loader & Retrieval

Loads the local MITRE ATT&CK catalog and provides lookup/search capabilities.
This is the constrained validation layer: the LLM may only reference
technique IDs that exist in this catalog.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from rapidfuzz import fuzz, process


@dataclass
class Technique:
    """A single MITRE ATT&CK technique."""
    technique_id: str
    name: str
    tactic_ids: List[str]
    description: str

    @property
    def display(self) -> str:
        return f"{self.technique_id} — {self.name}"


@dataclass
class Tactic:
    """A single MITRE ATT&CK tactic."""
    tactic_id: str
    name: str
    shortname: str
    order: int


class AttackKnowledge:
    """
    Local ATT&CK knowledge store.
    Provides:
      - Technique validation (is this a real technique ID?)
      - Fuzzy name search
      - Tactic lookup
      - Keyword-based technique matching
    """

    def __init__(self, catalog_path: str):
        self.catalog_path = Path(catalog_path)
        self.techniques: Dict[str, Technique] = {}
        self.tactics: Dict[str, Tactic] = {}
        self._name_index: Dict[str, str] = {}  # lowercase name -> technique_id
        self._keyword_index: Dict[str, List[str]] = {}  # keyword -> [technique_ids]
        self._load()

    def _load(self):
        """Load the ATT&CK catalog from JSON."""
        if not self.catalog_path.exists():
            raise FileNotFoundError(
                f"ATT&CK catalog not found: {self.catalog_path}"
            )

        with open(self.catalog_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Load tactics
        for tid, tdata in data.get("tactics", {}).items():
            self.tactics[tid] = Tactic(
                tactic_id=tid,
                name=tdata["name"],
                shortname=tdata["shortname"],
                order=tdata["order"],
            )

        # Load techniques
        for tid, tdata in data.get("techniques", {}).items():
            tech = Technique(
                technique_id=tid,
                name=tdata["name"],
                tactic_ids=tdata.get("tactic_ids", []),
                description=tdata.get("description", ""),
            )
            self.techniques[tid] = tech
            self._name_index[tdata["name"].lower()] = tid

            # Build keyword index from description and name
            words = set(tdata["name"].lower().split())
            words.update(tdata.get("description", "").lower().split())
            for word in words:
                if len(word) > 3:
                    if word not in self._keyword_index:
                        self._keyword_index[word] = []
                    self._keyword_index[word].append(tid)

    def is_valid_technique(self, technique_id: str) -> bool:
        """Check if a technique ID exists in the catalog."""
        return technique_id in self.techniques

    def get_technique(self, technique_id: str) -> Optional[Technique]:
        """Get technique by ID."""
        return self.techniques.get(technique_id)

    def get_tactic(self, tactic_id: str) -> Optional[Tactic]:
        """Get tactic by ID."""
        return self.tactics.get(tactic_id)

    def get_tactic_for_technique(self, technique_id: str) -> List[Tactic]:
        """Get the tactics associated with a technique."""
        tech = self.techniques.get(technique_id)
        if not tech:
            return []
        return [self.tactics[tid] for tid in tech.tactic_ids if tid in self.tactics]

    def get_tactic_name(self, technique_id: str) -> str:
        """Get the primary tactic name for a technique."""
        tactics = self.get_tactic_for_technique(technique_id)
        if tactics:
            return tactics[0].name
        return "Unknown"

    def search_by_name(self, query: str, limit: int = 5) -> List[Technique]:
        """Fuzzy search techniques by name."""
        if not query:
            return []
        names = list(self._name_index.keys())
        results = process.extract(query.lower(), names, scorer=fuzz.WRatio, limit=limit)
        techniques = []
        for name, score, _ in results:
            if score > 60:
                tid = self._name_index[name]
                techniques.append(self.techniques[tid])
        return techniques

    def search_by_keywords(self, keywords: List[str], limit: int = 10) -> List[Technique]:
        """Search techniques by keywords."""
        scores: Dict[str, int] = {}
        for kw in keywords:
            kw_lower = kw.lower()
            for word, tids in self._keyword_index.items():
                if kw_lower in word or word in kw_lower:
                    for tid in tids:
                        scores[tid] = scores.get(tid, 0) + 1

        sorted_tids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return [self.techniques[tid] for tid in sorted_tids[:limit]]

    def get_techniques_for_tactic(self, tactic_shortname: str) -> List[Technique]:
        """Get all techniques belonging to a tactic (by shortname)."""
        tactic_id = None
        for tid, tactic in self.tactics.items():
            if tactic.shortname == tactic_shortname:
                tactic_id = tid
                break
        if not tactic_id:
            return []
        return [
            t for t in self.techniques.values()
            if tactic_id in t.tactic_ids
        ]

    def get_all_technique_ids(self) -> List[str]:
        """Return all valid technique IDs."""
        return list(self.techniques.keys())

    def get_technique_id_to_index(self) -> Dict[str, int]:
        """Return a stable mapping from technique_id to integer index for the ML model."""
        sorted_ids = sorted(self.techniques.keys())
        return {tid: idx for idx, tid in enumerate(sorted_ids)}

    def get_index_to_technique_id(self) -> Dict[int, str]:
        """Inverse of get_technique_id_to_index."""
        return {idx: tid for tid, idx in self.get_technique_id_to_index().items()}

    def validate_technique_list(self, technique_ids: List[str]) -> Tuple[List[str], List[str]]:
        """
        Validate a list of technique IDs.
        Returns (valid_ids, invalid_ids).
        """
        valid = [t for t in technique_ids if self.is_valid_technique(t)]
        invalid = [t for t in technique_ids if not self.is_valid_technique(t)]
        return valid, invalid

    @property
    def num_techniques(self) -> int:
        return len(self.techniques)

    @property
    def num_tactics(self) -> int:
        return len(self.tactics)
