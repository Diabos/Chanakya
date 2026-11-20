"""
ATT&CK STIX Source

Downloads, caches and indexes the published MITRE ATT&CK STIX bundle.

This is the real CTI substrate for CHANAKYA. ATT&CK is analyst-curated from
real incident reporting: every technique object cites the real reports that
document it, every actor object cites real reporting about that actor, and
`mitigates` edges record real analyst judgements about which course of action
addresses which technique.

Nothing here invents data. The parser is a faithful reader of published
metadata, and it records what it found so downstream code can decide what may
be claimed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

__all__ = ["AttackStixBundle", "load_attack_stix", "ATTACK_STIX_URL"]

ATTACK_STIX_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
    "master/enterprise-attack/enterprise-attack.json"
)

DEFAULT_CACHE = PROJECT_ROOT / "data" / "raw" / "enterprise-attack.json"


def _download(url: str, dest: Path, timeout: int = 180) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "chanakya-research/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    logger.info("Downloaded ATT&CK STIX bundle -> %s (%.1f MB)", dest, dest.stat().st_size / 1e6)


@dataclass
class _Object:
    """Lightweight wrapper over a STIX object with convenience accessors."""

    raw: Dict[str, Any]

    @property
    def id(self) -> str:
        return self.raw["id"]

    @property
    def type(self) -> str:
        return self.raw["type"]

    @property
    def name(self) -> str:
        return self.raw.get("name", "")

    @property
    def external_id(self) -> Optional[str]:
        for ref in self.raw.get("external_references", []):
            if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
                return ref["external_id"]
        return None

    @property
    def url(self) -> Optional[str]:
        for ref in self.raw.get("external_references", []):
            if ref.get("source_name") == "mitre-attack" and ref.get("url"):
                return ref["url"]
        return None

    @property
    def is_active(self) -> bool:
        return not self.raw.get("revoked", False) and not self.raw.get("x_mitre_deprecated", False)

    @property
    def phases(self) -> List[str]:
        out = []
        for kc in self.raw.get("kill_chain_phases", []) or []:
            if kc.get("kill_chain_name") == "mitre-attack" and kc.get("phase_name"):
                out.append(kc["phase_name"])
        return out

    @property
    def aliases(self) -> List[str]:
        return list(self.raw.get("aliases", []) or [])

    @property
    def citations(self) -> List[Dict[str, Any]]:
        """External references that are not the canonical ATT&CK pointer."""
        return [
            r
            for r in self.raw.get("external_references", [])
            if r.get("source_name") != "mitre-attack"
        ]

    @property
    def first_seen(self) -> Optional[str]:
        return self.raw.get("first_seen") or self.raw.get("x_mitre_first_seen")

    @property
    def last_seen(self) -> Optional[str]:
        return self.raw.get("last_seen") or self.raw.get("x_mitre_last_seen")


@dataclass
class AttackStixBundle:
    """Indexed view over the ATT&CK enterprise STIX bundle."""

    sha256: str
    objects: Dict[str, Dict[str, Any]]
    techniques: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    groups: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    mitigations: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    tactic_order: List[str] = field(default_factory=list)
    #: object id -> set of attack-pattern ids it uses
    uses: Dict[str, set] = field(default_factory=dict)
    #: course-of-action id -> set of attack-pattern ids it mitigates
    mitigates: Dict[str, set] = field(default_factory=dict)
    #: attack-pattern id -> list of sub-technique ids
    subtechniques: Dict[str, List[str]] = field(default_factory=dict)
    #: actor object id -> earliest STIX `created` date among its `uses` edges.
    #: This is the real date analysts documented the technique usage, and is the
    #: correct key for a temporal holdout ("train only on evidence published
    #: before the cutoff"), distinct from the incident's own date.
    uses_documented_at: Dict[str, str] = field(default_factory=dict)
    raw_count: int = 0

    # -------------------------------------------------------------- accessors

    def technique_name(self, tid: str) -> str:
        return self.techniques.get(tid, {}).get("name", "Unknown")

    def technique_phases(self, tid: str) -> List[str]:
        return list(self.techniques.get(tid, {}).get("_phases", []))

    def phase_rank(self, phase: str) -> int:
        """Position of an ATT&CK tactic in the canonical enterprise kill chain."""
        try:
            return self.tactic_order.index(phase)
        except ValueError:
            return len(self.tactic_order)

    def order_techniques(self, tids: List[str]) -> List[str]:
        """
        Order techniques by ATT&CK kill-chain phase, then by ATT&CK technique ID.

        This is the temporal-ordering step of the CTI pipeline. ATT&CK's
        tactic ordering is the analyst-authored encoding of how an intrusion
        progresses, so it is the most defensible ordering signal available in
        published metadata. It is NOT a claim about intra-tactic chronology.
        """
        def key(tid: str) -> Tuple[int, str]:
            phases = self.technique_phases(tid)
            rank = min((self.phase_rank(p) for p in phases), default=len(self.tactic_order))
            return (rank, tid)

        return sorted(dict.fromkeys(tids), key=key)

    def uses_for(self, group_id: str) -> List[str]:
        return sorted(self.uses.get(group_id, set()))

    def mitigates_for(self, coa_id: str) -> List[str]:
        return sorted(self.mitigates.get(coa_id, set()))

    def parent_technique(self, tid: str) -> Optional[str]:
        """Parent technique for a sub-technique like T1055.011 -> T1055."""
        parts = tid.split(".")
        return parts[0] if len(parts) > 1 else None

    def to_catalog_technique(self, tid: str) -> Optional[Dict[str, Any]]:
        return self.techniques.get(tid)


def _read_bundle(path: Path) -> Tuple[List[Dict[str, Any]], str]:
    with open(path, "rb") as f:
        blob = f.read()
    digest = hashlib.sha256(blob).hexdigest()
    data = json.loads(blob.decode("utf-8"))
    return data.get("objects", []), digest


def load_attack_stix(
    cache_path: Optional[Path] = None,
    allow_download: bool = True,
    url: str = ATTACK_STIX_URL,
) -> AttackStixBundle:
    """
    Load and index the ATT&CK STIX bundle, downloading it if absent.

    `allow_download=False` enforces offline reproducibility against a pinned cache.
    """
    path = Path(cache_path or os.getenv("ATTACK_STIX_CACHE", DEFAULT_CACHE))

    if not path.exists():
        if not allow_download:
            raise FileNotFoundError(
                f"ATT&CK STIX cache missing at {path} and downloads are disabled. "
                "Fetch it once with allow_download=True to populate the cache."
            )
        _download(url, path)
    else:
        logger.info("Using cached ATT&CK STIX bundle at %s", path)

    objects, digest = _read_bundle(path)

    bundle = AttackStixBundle(sha256=digest[:16], objects={}, raw_count=len(objects))

    techniques: Dict[str, Dict[str, Any]] = {}
    groups: Dict[str, Dict[str, Any]] = {}
    mitigations: Dict[str, Dict[str, Any]] = {}
    id_to_name: Dict[str, str] = {}
    id_to_extid: Dict[str, str] = {}
    tactic_refs: List[str] = []

    # ---- objects
    for raw in objects:
        obj = _Object(raw)
        bundle.objects[obj.id] = raw
        if obj.name:
            id_to_name[obj.id] = obj.name
        if obj.external_id:
            id_to_extid[obj.id] = obj.external_id

        if obj.type == "attack-pattern":
            rec = dict(raw)
            rec["_phases"] = obj.phases
            rec["_external_id"] = obj.external_id
            techniques[obj.external_id or obj.id] = rec
        elif obj.type in ("intrusion-set", "campaign"):
            rec = dict(raw)
            rec["_object_type"] = obj.type
            rec["_external_id"] = obj.external_id
            rec["_first_seen"] = obj.first_seen
            rec["_last_seen"] = obj.last_seen
            groups[obj.id] = rec
        elif obj.type == "course-of-action":
            rec = dict(raw)
            rec["_external_id"] = obj.external_id
            mitigations[obj.id] = rec
        elif obj.type == "x-mitre-tactic":
            tactic_refs.append(obj.id)

    bundle.techniques = techniques
    bundle.groups = groups
    bundle.mitigations = mitigations

    # ---- tactic ordering from the enterprise matrix (authoritative, not hardcoded)
    matrixes = [raw for raw in objects if raw.get("type") == "x-mitre-matrix"]
    if matrixes:
        order: List[str] = []
        for m in matrixes:
            for ref in m.get("tactic_refs", []) or []:
                phase = id_to_name.get(ref)
                if phase and phase not in order:
                    order.append(phase)
        bundle.tactic_order = order
    if not bundle.tactic_order:
        bundle.tactic_order = sorted(
            {p for rec in techniques.values() for p in rec.get("_phases", [])}
        )
    logger.info("ATT&CK tactic order (%d): %s", len(bundle.tactic_order), bundle.tactic_order)

    # ---- relationships
    uses: Dict[str, set] = defaultdict(set)
    mitigates: Dict[str, set] = defaultdict(set)
    subs: Dict[str, List[str]] = defaultdict(list)
    id_to_extid_rev = {v: k for k, v in id_to_extid.items()}
    documented_at: Dict[str, str] = {}

    for raw in objects:
        if raw.get("type") != "relationship" or raw.get("revoked"):
            continue
        rtype = raw.get("relationship_type")
        src, tgt = raw.get("source_ref"), raw.get("target_ref")
        src_ext, tgt_ext = id_to_extid.get(src), id_to_extid.get(tgt)

        if rtype == "uses":
            if id_to_extid.get(src) and tgt_ext:
                uses[src].add(tgt_ext)
                created = raw.get("created")
                if created:
                    prev = documented_at.get(src)
                    if prev is None or created < prev:
                        documented_at[src] = created
        elif rtype == "mitigates":
            if id_to_extid.get(src) and tgt_ext:
                mitigates[src].add(tgt_ext)
        elif rtype == "subtechnique-of":
            if src_ext and tgt_ext:
                subs[tgt_ext].append(src_ext)

    bundle.uses = dict(uses)
    bundle.mitigates = dict(mitigates)
    bundle.subtechniques = {k: sorted(v) for k, v in subs.items()}
    bundle.uses_documented_at = documented_at

    logger.info(
        "Indexed ATT&CK: %d techniques, %d actors, %d mitigations, "
        "%d uses-edges, %d mitigates-edges (sha256=%s)",
        len(techniques), len(groups), len(mitigations),
        sum(len(v) for v in uses.values()),
        sum(len(v) for v in mitigates.values()),
        bundle.sha256,
    )
    return bundle
