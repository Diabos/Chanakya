"""
Read-only index over the generated CHANAKYA-ATT&CK corpus.

The agent needs to answer "what does ATT&CK evidence say APT29 uses?" without
loading and re-scanning the full corpus on every question. This module builds
actor -> aggregated profile once, then answers lookups from memory.

The index is derived data only. It never edits the corpus, and it degrades
gracefully when the corpus has not been generated.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

__all__ = ["ATTckIndex"]

DEFAULT_ATTCK_PATH = PROJECT_ROOT / "data" / "chanakya_cti.json"


class ATTckIndex:
    """Aggregated actor profiles from CHANAKYA-ATT&CK."""

    def __init__(self, records: List[Dict[str, Any]], provenance: Dict[str, Any]):
        self._records = records
        self.provenance = provenance

        self._techniques: Dict[str, Counter] = defaultdict(Counter)
        self._tactics: Dict[str, Counter] = defaultdict(Counter)
        self._years: Dict[str, List[int]] = defaultdict(list)
        self._seq_counts: Counter = Counter()
        self._urls: Dict[str, Counter] = defaultdict(Counter)

        for r in records:
            actor = r.get("actor", "")
            if not actor:
                continue
            self._seq_counts[actor] += 1
            for tid in r.get("sequence", []):
                self._techniques[actor][tid] += 1
            for tac in r.get("tactics", []) or []:
                self._tactics[actor][tac] += 1
            year = r.get("evidence_year")
            if isinstance(year, int):
                self._years[actor].append(year)
            for url in r.get("source_urls", []) or []:
                self._urls[actor][url] += 1

        self.actor_names: List[str] = sorted(self._techniques)
        self._lower = {a.lower(): a for a in self.actor_names}

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ATTckIndex":
        p = Path(path) if path else DEFAULT_ATTCK_PATH
        with open(p, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        if isinstance(payload, list):
            # Bare corpus: provenance lives on each record.
            records = payload
            provenance = payload[0].get("provenance", {}) if payload else {}
            provenance.setdefault("dataset_name", records[0].get("dataset") if records else "")
            provenance.setdefault(
                "provenance_class", records[0].get("provenance_class") if records else ""
            )
        else:
            records = payload.get("sequences") or payload.get("records") or []
            provenance = payload.get("provenance", {})
        return cls(records, provenance)

    @classmethod
    def lazy_default(cls, path: Optional[Path] = None) -> Optional["ATTckIndex"]:
        """Load the default corpus if present; return None otherwise."""
        try:
            return cls.load(path)
        except FileNotFoundError:
            logger.info("ATT&CK corpus not found; actor lookup tool will report unavailable.")
            return None
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not load ATT&CK corpus: %s", exc)
            return None

    # ------------------------------------------------------------------
    def search_actor(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Substring + token match against known actor names."""
        q = (query or "").strip()
        if not q:
            return []
        ql = q.lower()
        out: List[Dict[str, Any]] = []

        for actor in self.actor_names:
            al = actor.lower()
            if al == ql:
                score = 0
            elif ql in al:
                score = 1
            elif al in ql:
                score = 2
            elif set(q.split()) & set(al.replace("-", " ").split()):
                score = 3
            else:
                continue
            out.append({"actor": actor, "match_score": score, "sequences": self._seq_counts[actor]})

        out.sort(key=lambda m: (m["match_score"], -m["sequences"]))
        return out[:limit]

    def suggest_actors(self, query: str, limit: int = 5) -> List[str]:
        tokens = [t for t in re.split(r"[^a-z0-9]+", (query or "").lower()) if len(t) > 2]
        if not tokens:
            return []
        scored: List[tuple] = []
        for actor in self.actor_names:
            al = actor.lower()
            hits = sum(1 for t in tokens if t in al)
            if hits:
                scored.append((hits, -self._seq_counts[actor], actor))
        scored.sort(reverse=True)
        return [a for _, _, a in scored[:limit]]

    def actor_profile(self, actor: str) -> Dict[str, Any]:
        techniques = self._techniques.get(actor)
        if techniques is None:
            raise KeyError(actor)

        top = techniques.most_common(20)
        years = self._years.get(actor, [])
        urls = self._urls.get(actor)

        return {
            "actor": actor,
            "dataset": self.provenance.get("dataset_name", "CHANAKYA-ATT&CK"),
            "provenance_class": self.provenance.get("provenance_class"),
            "sequence_count": self._seq_counts[actor],
            "distinct_techniques": len(techniques),
            "evidence_year_range": (
                [min(years), max(years)] if years else None
            ),
            "tactic_histogram": self._tactics[actor].most_common(),
            "top_techniques": [{"technique_id": t, "occurrences": c} for t, c in top],
            "primary_source_urls": urls.most_common(3) if urls else [],
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "dataset": self.provenance.get("dataset_name"),
            "provenance_class": self.provenance.get("provenance_class"),
            "num_sequences": len(self._records),
            "num_actors": len(self.actor_names),
        }