"""
CHANAKYA-ATT&CK Extraction Pipeline

Builds CHANAKYA-ATT&CK: ATT&CK-derived technique sequences with real membership
provenance and analyst-constructed ordering.

Pipeline stages (each stage is auditable and named in the provenance record):

    1. REPORT INGESTION
       Read the published ATT&CK bundle. Every technique, actor and mitigation
       carries the real external references that document it.

    2. EVENT/TECHNIQUE EXTRACTION
       Select the attack-pattern objects that real analysts associated with each
       actor, via published `uses` edges.

    3. ATT&CK MAPPING
       Restrict to the project's 175-technique enterprise vocabulary, collapsing
       sub-techniques onto their parent technique where necessary.

    4. TEMPORAL ORDERING
       Order each actor's techniques along the ATT&CK kill-chain phase ordering
       (the analyst-authored enterprise tactic order), with technique ID as a
       deterministic tiebreak.

    5. INCIDENT SEQUENCE ASSEMBLY
       Cut each actor's ordered chain into (observed context -> next technique)
       examples.

    6. PROVENANCE BINDING
       For every emitted sequence, compute the set of real reports that document
       the techniques in that sequence, and record them.

Honest scope statement: this is *correlation over published CTI metadata*, not
sentence-level extraction from prose reports. ATT&CK does not publish the
intra-tactic chronological order of an actor's techniques, so step 4 encodes
kill-chain progression and step 5 must not be read as reconstructing a
timestamped incident timeline.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.cti.citations import extract_citations
from src.cti.stix_source import AttackStixBundle, load_attack_stix
from src.data.provenance import Citation, ExtractionMethod, ProvenanceClass, SequenceProvenance

logger = logging.getLogger(__name__)

__all__ = [
    "ExtractionConfig",
    "ExtractionStats",
    "build_chanakya_cti",
    "extract_citation_index",
]


@dataclass
class ExtractionConfig:
    min_techniques_per_actor: int = 5
    max_context: int = 8
    stride: int = 1
    min_confidence: float = 0.0
    include_intrusion_sets: bool = True
    include_campaigns: bool = True
    require_active_techniques: bool = True


@dataclass
class ExtractionStats:
    actors_seen: int = 0
    actors_used: int = 0
    actors_skipped_thin: int = 0
    sequences_emitted: int = 0
    sequences_dropped_low_confidence: int = 0
    sequences_traceable: int = 0
    distinct_techniques: int = 0
    mean_confidence: float = 0.0
    mean_citation_coverage: float = 0.0
    by_actor_type: Dict[str, int] = field(default_factory=dict)
    years_covered: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "actors_seen": self.actors_seen,
            "actors_used": self.actors_used,
            "actors_skipped_thin": self.actors_skipped_thin,
            "sequences_emitted": self.sequences_emitted,
            "sequences_dropped_low_confidence": self.sequences_dropped_low_confidence,
            "sequences_traceable_to_real_report": self.sequences_traceable,
            "traceable_pct": round(
                100.0 * self.sequences_traceable / max(self.sequences_emitted, 1), 2
            ),
            "distinct_techniques": self.distinct_techniques,
            "mean_extraction_confidence": round(self.mean_confidence, 4),
            "mean_citation_coverage": round(self.mean_citation_coverage, 4),
            "actors_by_type": dict(sorted(self.by_actor_type.items())),
            "years_covered": self.years_covered,
        }


def extract_citation_index(
    bundle: AttackStixBundle, vocabulary: Iterable[str]
) -> Dict[str, List[Citation]]:
    """
    Build technique_id -> real citations, from the published ATT&CK bundle.

    This index is what makes a derived sequence traceable: for any window we can
    name the real reports that document the techniques inside it.
    """
    index: Dict[str, List[Citation]] = {}
    for tid in vocabulary:
        rec = bundle.techniques.get(tid)
        if not rec:
            continue
        index[tid] = extract_citations(rec, technique_ids=[tid])
    return index


def _collapse_to_vocabulary(
    tid: str, vocabulary: set, parent_map: Dict[str, str]
) -> Optional[str]:
    """
    Map a technique ID into the project vocabulary.

    Sub-techniques collapse onto their parent when the parent is in the
    vocabulary; otherwise the technique is dropped.
    """
    if tid in vocabulary:
        return tid
    parent = parent_map.get(tid)
    if parent and parent in vocabulary:
        return parent
    return None


def _supporting_citations(
    techniques: Sequence[str], citation_index: Dict[str, List[Citation]]
) -> List[Citation]:
    """
    Citations that document at least one technique in the window.

    Ranked by how many of the window's techniques each citation covers, so the
    single strongest piece of evidence leads the provenance record.
    """
    coverage: Dict[Tuple[Any, ...], Citation] = {}
    counts: Dict[Tuple[Any, ...], int] = defaultdict(int)
    for tid in techniques:
        for cit in citation_index.get(tid, []):
            key = (cit.source_name, cit.url, cit.publisher, cit.publication_date)
            counts[key] += 1
            coverage.setdefault(key, cit)

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][2] or "", kv[0][0]))
    return [coverage[k] for k, _ in ranked]


def _confidence(
    techniques: Sequence[str],
    citations: Sequence[Citation],
    actor_citations: Sequence[Citation],
) -> float:
    """
    Extraction confidence in [0, 1].

    Confidence rewards (a) citations covering many techniques in the window,
    (b) a well-documented actor, and (c) a short, unambiguous context. It is a
    measure of *evidentiary support for the extraction*, not model accuracy.
    """
    if not techniques:
        return 0.0
    covered = len({t for c in citations for t in c.technique_ids} & set(techniques))
    coverage_ratio = covered / len(techniques)
    breadth = min(len(citations), 6) / 6.0
    actor_depth = min(len(actor_citations), 10) / 10.0

    score = 0.45 * coverage_ratio + 0.30 * breadth + 0.25 * actor_depth
    return round(min(1.0, max(0.0, score)), 4)


def build_chanakya_attck(
    vocabulary: Sequence[str],
    output_path: Optional[Path] = None,
    config: Optional[ExtractionConfig] = None,
    stix_cache: Optional[Path] = None,
    allow_download: bool = True,
) -> Tuple[List[Dict[str, Any]], ExtractionStats, AttackStixBundle]:
    """
    Build the CHANAKYA-ATT&CK dataset.

    Returns (records, stats, bundle).
    """
    cfg = config or ExtractionConfig()
    bundle = load_attack_stix(cache_path=stix_cache, allow_download=allow_download)

    vocab_set = set(vocabulary)
    # child technique id -> parent technique id, from published subtechnique-of edges
    parent_map: Dict[str, str] = {}
    for parent, children in bundle.subtechniques.items():
        for child in children:
            parent_map[child] = parent

    citation_index = extract_citation_index(bundle, vocab_set)

    # Active-technique filter
    allowed = {
        tid
        for tid in vocab_set
        if not cfg.require_active_techniques
        or (
            tid in bundle.techniques
            and not bundle.techniques[tid].get("revoked")
        )
    }
    dropped_vocab = sorted(vocab_set - allowed)
    if dropped_vocab:
        logger.warning(
            "Techniques in vocabulary but revoked in ATT&CK (excluded from CTI): %s",
            dropped_vocab,
        )

    stats = ExtractionStats()
    records: List[Dict[str, Any]] = []
    seen_ids: set = set()
    years: set = set()

    for group_id, group in sorted(bundle.groups.items()):
        actor_type = group.get("_object_type", "intrusion-set")
        if actor_type == "campaign" and not cfg.include_campaigns:
            continue
        if actor_type != "campaign" and not cfg.include_intrusion_sets:
            continue

        stats.actors_seen += 1

        raw_techniques = bundle.uses_for(group_id)
        mapped = [
            m
            for m in (_collapse_to_vocabulary(t, allowed, parent_map) for t in raw_techniques)
            if m
        ]
        mapped = list(dict.fromkeys(mapped))

        if len(mapped) < cfg.min_techniques_per_actor:
            stats.actors_skipped_thin += 1
            continue

        stats.actors_used += 1
        stats.by_actor_type[actor_type] = stats.by_actor_type.get(actor_type, 0) + 1

        actor_name = group.get("name", "unknown")
        actor_url = None
        for ref in group.get("external_references", []) or []:
            if ref.get("source_name") == "mitre-attack" and ref.get("url"):
                actor_url = ref["url"]
                break
        actor_citations = extract_citations(group)
        ordered = bundle.order_techniques(mapped)

        first_seen = group.get("_first_seen")
        last_seen = group.get("_last_seen")
        if first_seen:
            years.add(int(str(first_seen)[:4]))

        # Real documentation date: when ATT&CK analysts first recorded these
        # `uses` edges. Available for every actor (unlike incident first_seen,
        # which only campaigns carry) and is the correct key for a temporal
        # holdout, because it dates the *evidence* rather than the intrusion.
        documented_at = bundle.uses_documented_at.get(group_id)
        doc_year = int(str(documented_at)[:4]) if documented_at else None
        if doc_year:
            years.add(doc_year)

        for pos in range(1, len(ordered)):
            if (pos - 1) % cfg.stride != 0:
                continue
            ctx_start = max(0, pos - cfg.max_context)
            context = ordered[ctx_start:pos]
            target = ordered[pos]

            window_techniques = list(context) + [target]
            citations = _supporting_citations(window_techniques, citation_index)
            conf = _confidence(window_techniques, citations, actor_citations)
            if conf < cfg.min_confidence:
                stats.sequences_dropped_low_confidence += 1
                continue

            lead = citations[0] if citations else None
            report_id = (
                (lead.reference_id or lead.source_name)
                if lead
                else (group.get("_external_id") or actor_name)
            )
            source = (lead.publisher if lead and lead.publisher != "unspecified" else "MITRE ATT&CK")
            publication_date = (
                lead.publication_date
                if lead and lead.publication_date
                else (str(first_seen)[:10] if first_seen else str(group.get("created", ""))[:10] or "unknown")
            )
            source_urls = [u for u in [lead.url if lead else None, actor_url] if u]

            provenance = SequenceProvenance(
                report_id=str(report_id),
                source=source,
                publication_date=publication_date,
                actor=actor_name,
                techniques=window_techniques,
                extraction_method=ExtractionMethod.ATTACK_STIX_CITATION_WINDOW.value,
                extraction_confidence=conf,
                # The individual `uses` edges are documented by real ATT&CK
                # analysts, but *this sequence* is not an observation: the
                # actor genuinely uses each technique, yet the ordering is
                # constructed by us from kill-chain phase. Claiming
                # REAL_OBSERVED would let a reader mistake our construction for
                # a documented intrusion, so the honest class is
                # CONTROLLED_SIMULATION.
                provenance_class=ProvenanceClass.CONTROLLED_SIMULATION,
                source_urls=list(dict.fromkeys(source_urls)),
                citations=citations[:8],
                supporting_report_count=len(citations),
                object_refs=[group_id],
                notes=(
                    "Sequence constructed by correlating published ATT&CK `uses` "
                    "edges for this actor (membership is real and cited) and then "
                    "ordering the window by ATT&CK kill-chain phase (ordering is "
                    "analyst-constructed, not observed). Controlled simulation, "
                    "not a documented intrusion timeline."
                ),
            ).validate()

            dedup_key = (actor_name, tuple(context), target)
            if dedup_key in seen_ids:
                continue
            seen_ids.add(dedup_key)

            record = {
                # --- model-facing fields (ChanakyaDataset contract)
                "sequence": context,
                "next_technique": target,
                "defense_id": 0,
                # --- identity
                "dataset": "CHANAKYA-ATT&CK",
                "actor": actor_name,
                "actor_type": actor_type,
                "sequence_id": f"ATT&CK-{len(records):06d}",
                # --- real provenance, duplicated at top level for easy auditing
                "report_id": provenance.report_id,
                "source": provenance.source,
                "publication_date": provenance.publication_date,
                "extraction_method": provenance.extraction_method,
                "extraction_confidence": provenance.extraction_confidence,
                "provenance_class": provenance.provenance_class.value,
                # Membership (this actor genuinely uses each technique) is
                # backed by real, cited ATT&CK `uses` edges. Only the ordering
                # is ours. Keeping both facts explicit stops the sequence-level
                # class from erasing the real underlying evidence.
                "membership_provenance": "REAL_OBSERVED",
                "ordering_provenance": "ANALYST_CONSTRUCTED",
                "source_urls": provenance.source_urls,
                "supporting_report_count": provenance.supporting_report_count,
                # --- real temporal context
                "incident_first_seen": first_seen,
                "incident_last_seen": last_seen,
                "incident_year": int(str(first_seen)[:4]) if first_seen else None,
                "evidence_documented_at": documented_at,
                "evidence_year": doc_year,
                # --- full audit record
                "provenance": provenance.to_dict(),
            }
            records.append(record)
            stats.sequences_emitted += 1
            if provenance.is_traceable():
                stats.sequences_traceable += 1

    # Aggregate statistics
    all_techs = {t for r in records for t in (r["sequence"] + [r["next_technique"]])}
    stats.distinct_techniques = len(all_techs)
    if records:
        stats.mean_confidence = sum(r["extraction_confidence"] for r in records) / len(records)
        stats.mean_citation_coverage = sum(
            r["provenance"]["citation_coverage"] for r in records
        ) / len(records)
    stats.years_covered = sorted(years)

    logger.info(
        "CHANAKYA-ATT&CK built: %d sequences from %d/%d actors (%d traceable, %.1f%%)",
        stats.sequences_emitted, stats.actors_used, stats.actors_seen,
        stats.sequences_traceable, stats.to_dict()["traceable_pct"],
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        logger.info("Wrote CHANAKYA-ATT&CK -> %s", output_path)

    return records, stats, bundle


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from src.config import KnowledgeConfig
    from src.knowledge.attack import AttackKnowledge

    parser = argparse.ArgumentParser(description="Build CHANAKYA-ATT&CK from real ATT&CK STIX")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--min-techniques", type=int, default=5)
    parser.add_argument("--max-context", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--offline", action="store_true", help="Require a pinned STIX cache")
    args = parser.parse_args()

    kc = KnowledgeConfig()
    attack = AttackKnowledge(kc.attack_catalog_path)
    vocabulary = sorted(attack.techniques.keys())

    cfg = ExtractionConfig(
        min_techniques_per_actor=args.min_techniques,
        max_context=args.max_context,
        stride=args.stride,
    )
    records, stats, bundle = build_chanakya_cti(
        vocabulary=vocabulary,
        output_path=Path(args.output) if args.output else None,
        config=cfg,
        allow_download=not args.offline,
    )
    print(json.dumps(stats.to_dict(), indent=2))


if __name__ == "__main__":
    main()
