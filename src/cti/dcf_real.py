"""
CHANAKYA-DCF-SIM Construction

Builds controlled defense-conditioned simulation records using ATT&CK `mitigates`
edges and D3FEND-aligned defenses.

The central scientific problem this addresses: ordinary CTI teaches

    P(A_{t+1} | H_t)

but essentially never states

    P(A_{t+1} | H_t, D)

because a CTI report rarely narrates "at 10:05 the defender disabled the
account, and here is what the attacker did next". This module assembles a
controlled simulation pairing techniques with documented mitigations.

Provenance classification is computed, not assumed:

  CONTROLLED_SIMULATION
      All records are simulated pairings of real ATT&CK edges with D3FEND
      defenses. No public source links a timestamped defender action to
      later attacker behaviour.

  SYNTHETIC_COUNTERFACTUAL
      Never written into this dataset. Enforced by SequenceProvenance.validate.

The 12 project defenses are linked to real ATT&CK course-of-action objects via a
curated mapping, stored alongside the data so the mapping itself is auditable
and can be challenged.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.cti.citations import extract_citations
from src.cti.stix_source import AttackStixBundle, load_attack_stix
from src.data.provenance import (
    Citation,
    ExtractionMethod,
    ProvenanceClass,
    SequenceProvenance,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFENSE_TO_ATTACK_MITIGATIONS",
    "DCFRealConfig",
    "DCFRealStats",
    "build_dcf_real",
]


#: Curated mapping from each project defense (D3FEND-aligned, 12 total) to the
#: real MITRE ATT&CK course-of-action objects that implement the same defensive
#: capability. Recorded in the dataset output so the mapping is auditable; a
#: reviewer can disagree with any entry and the consequence is visible.
DEFENSE_TO_ATTACK_MITIGATIONS: Dict[str, List[str]] = {
    "disable_compromised_account": ["M1018", "M1036"],
    "isolate_host": ["M1030", "M1035"],
    "reset_credentials": ["M1027", "M1043", "M1032"],
    "enable_mfa": ["M1032"],
    "block_c2_domains": ["M1037", "M1031", "M1021"],
    "deploy_edr": ["M1040", "M1049"],
    "patch_vulnerability": ["M1051", "M1056"],
    "restrict_admin_access": ["M1026", "M1022", "M1018"],
    "enable_logging": ["M1047"],
    "application_whitelisting": ["M1042", "M1033", "M1038"],
    "segment_network": ["M1030"],
    "revoke_tokens": ["M1018", "M1036"],
}


@dataclass
class DCFRealConfig:
    min_techniques_per_actor: int = 5
    max_context: int = 8
    subsequent_horizon: int = 3
    min_citations_for_real_observed: int = 1
    include_intrusion_sets: bool = True
    include_campaigns: bool = True


@dataclass
class DCFRealStats:
    records: int = 0
    real_observed: int = 0
    controlled_simulation: int = 0
    synthetic_counterfactual: int = 0
    distinct_actors: int = 0
    distinct_defenses: int = 0
    distinct_targets: int = 0
    coverage_by_defense: Dict[str, int] = field(default_factory=dict)
    coverage_by_tactic: Dict[str, int] = field(default_factory=dict)
    unmapped_defenses: List[str] = field(default_factory=list)
    #: Diagnostic for the REAL_OBSERVED criterion: how many candidate
    #: (technique, mitigation) pairs were examined, and how many of them had a
    #: single real citation documenting both. A zero here is a measured property
    #: of public CTI, not a pipeline failure.
    candidate_pairs_examined: int = 0
    candidate_pairs_with_shared_citation: int = 0
    corpus_wide_shared_citation_pairs: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_records": self.records,
            "by_provenance_class": {
                ProvenanceClass.REAL_OBSERVED.value: self.real_observed,
                ProvenanceClass.CONTROLLED_SIMULATION.value: self.controlled_simulation,
                ProvenanceClass.SYNTHETIC_COUNTERFACTUAL.value: self.synthetic_counterfactual,
            },
            "real_observed_pct": round(100.0 * self.real_observed / max(self.records, 1), 2),
            "distinct_actors": self.distinct_actors,
            "distinct_defenses_used": self.distinct_defenses,
            "distinct_target_techniques": self.distinct_targets,
            "records_per_defense": dict(sorted(self.coverage_by_defense.items())),
            "top_tactics": dict(
                sorted(self.coverage_by_tactic.items(), key=lambda kv: -kv[1])[:12]
            ),
            "defenses_without_real_mitigation_mapping": self.unmapped_defenses,
            "real_observed_feasibility": {
                "candidate_technique_mitigation_pairs_examined": self.candidate_pairs_examined,
                "candidate_pairs_with_shared_real_citation": self.candidate_pairs_with_shared_citation,
                "corpus_wide_technique_mitigation_pairs_sharing_a_citation": self.corpus_wide_shared_citation_pairs,
                "finding": (
                    "No published CTI report documents both an actor's use of a "
                    "technique and the mitigation applied against it, so no record "
                    "qualifies as REAL_OBSERVED. P(A_{t+1}|H_t,D) is therefore not "
                    "directly estimable from public CTI; every defense-conditioned "
                    "record here is a CONTROLLED_SIMULATION composition of two real "
                    "but separately published edges."
                )
                if self.real_observed == 0
                else "Some records met the single-shared-citation criterion.",
            },
        }


def _real_mitigation_sets(
    bundle: AttackStixBundle,
    defense_keys: Sequence[str],
    vocabulary: Set[str],
) -> Tuple[Dict[str, Set[str]], Dict[str, List[Dict[str, Any]]], List[str]]:
    """
    Resolve each project defense to the set of techniques that real ATT&CK
    mitigations (mapped to it) mitigate, restricted to the project vocabulary.

    Returns (defense -> mitigated techniques, defense -> real mitigation objects,
    defenses that could not be mapped).
    """
    # external mitigation id -> stix object
    by_extid: Dict[str, Dict[str, Any]] = {}
    for rec in bundle.mitigations.values():
        eid = rec.get("_external_id")
        if eid and not rec.get("revoked") and not rec.get("x_mitre_deprecated"):
            by_extid[eid] = rec

    defense_to_techniques: Dict[str, Set[str]] = {}
    defense_to_objects: Dict[str, List[Dict[str, Any]]] = {}
    unmapped: List[str] = []

    for key in defense_keys:
        mapped_ids = DEFENSE_TO_ATTACK_MITIGATIONS.get(key, [])
        objs = [by_extid[m] for m in mapped_ids if m in by_extid]
        if not objs:
            unmapped.append(key)
            continue

        techs: Set[str] = set()
        payload: List[Dict[str, Any]] = []
        for obj in objs:
            obj_id = obj["id"]
            mitigates = [t for t in bundle.mitigates_for(obj_id) if t in vocabulary]
            techs.update(mitigates)
            url = None
            for ref in obj.get("external_references", []) or []:
                if ref.get("source_name") == "mitre-attack" and ref.get("url"):
                    url = ref["url"]
                    break
            payload.append({
                "attack_mitigation_id": obj.get("_external_id"),
                "attack_mitigation_name": obj.get("name"),
                "attack_url": url,
                "num_real_techniques_mitigated": len(mitigates),
            })

        defense_to_techniques[key] = techs
        defense_to_objects[key] = payload

    return defense_to_techniques, defense_to_objects, unmapped


def build_dcf_real(
    vocabulary: Sequence[str],
    defenses: Dict[str, Dict[str, Any]],
    output_path: Optional[Path] = None,
    mapping_path: Optional[Path] = None,
    config: Optional[DCFRealConfig] = None,
    stix_cache: Optional[Path] = None,
    allow_download: bool = True,
    defense_to_idx: Optional[Dict[str, int]] = None,
) -> Tuple[List[Dict[str, Any]], DCFRealStats, Dict[str, Any]]:
    """
    Build the CHANAKYA-DCF-SIM dataset.

    `defense_to_idx` MUST match the mapping used at training time (index 0 is the
    null/baseline defense, real defenses start at 1), otherwise the defense
    conditioning column would be misaligned with the model's embedding table.

    Returns (records, stats, defense_mapping).
    """
    cfg = config or DCFRealConfig()
    bundle = load_attack_stix(cache_path=stix_cache, allow_download=allow_download)

    vocab_set = set(vocabulary)
    defense_keys = sorted(defenses.keys())
    if defense_to_idx is None:
        # Fallback ordering; callers should pass the training-time mapping.
        defense_to_idx = {k: i + 1 for i, k in enumerate(defense_keys)}
    missing_defense_indices = sorted(set(defense_keys) - set(defense_to_idx))
    extra_defense_indices = sorted(set(defense_to_idx) - set(defense_keys))
    if missing_defense_indices or extra_defense_indices:
        raise ValueError(
            "Defense vocabulary mismatch between catalog and model mapping: "
            f"missing={missing_defense_indices}, extra={extra_defense_indices}."
        )
    invalid_indices = sorted(key for key, value in defense_to_idx.items() if value <= 0)
    if invalid_indices:
        raise ValueError(
            "Defense mapping uses baseline/reserved index 0 for: "
            f"{invalid_indices}."
        )
    parent_map: Dict[str, str] = {}
    for parent, children in bundle.subtechniques.items():
        for child in children:
            parent_map[child] = parent

    def in_vocab(tid: str) -> Optional[str]:
        if tid in vocab_set:
            return tid
        p = parent_map.get(tid)
        return p if p in vocab_set else None

    technique_citations: Dict[str, List[Citation]] = {}
    for tid in vocab_set:
        rec = bundle.techniques.get(tid)
        if rec:
            technique_citations[tid] = extract_citations(rec, technique_ids=[tid])

    defense_keys = sorted(defenses.keys())
    defense_to_techniques, defense_to_objects, unmapped = _real_mitigation_sets(        bundle, defense_keys, vocab_set
    )
    stats = DCFRealStats(unmapped_defenses=unmapped)
    if unmapped:
        logger.warning(
            "Defenses with no real ATT&CK mitigation mapping (excluded): %s", unmapped
        )

    # ordered real technique chains per actor, reusing the CTI ordering rule
    actor_chains: List[Tuple[str, str, List[str], Optional[str], Optional[str]]] = []
    for group_id, group in sorted(bundle.groups.items()):
        actor_type = group.get("_object_type", "intrusion-set")
        if actor_type == "campaign" and not cfg.include_campaigns:
            continue
        if actor_type != "campaign" and not cfg.include_intrusion_sets:
            continue
        mapped = [
            m for m in (in_vocab(t) for t in bundle.uses_for(group_id)) if m
        ]
        mapped = list(dict.fromkeys(mapped))
        if len(mapped) < cfg.min_techniques_per_actor:
            continue
        actor_chains.append((
            group.get("name", "unknown"),
            actor_type,
            bundle.order_techniques(mapped),
            group.get("_first_seen"),
            group.get("_last_seen"),
        ))

    mitigation_citations_cache: Dict[str, List[Citation]] = {}

    # ---- corpus-wide feasibility diagnostic for the REAL_OBSERVED criterion.
    # Counts every (technique, mitigation) pair in the vocabulary whose two
    # sides share at least one URL-bearing real citation. If this is zero, then
    # REAL_OBSERVED is unreachable for ANY defense mapping, which is a property
    # of public CTI rather than of the mapping we chose.
    all_mitigation_citation_keys = {
        (c.source_name, c.url)
        for rec in bundle.mitigations.values()
        if not rec.get("revoked") and not rec.get("x_mitre_deprecated")
        for c in extract_citations(rec)
        if c.url
    }
    corpus_shared_pairs = 0
    for tid, cites in technique_citations.items():
        keys = {(c.source_name, c.url) for c in cites if c.url}
        if keys & all_mitigation_citation_keys:
            corpus_shared_pairs += 1
    stats.corpus_wide_shared_citation_pairs = corpus_shared_pairs
    logger.info(
        "REAL_OBSERVED feasibility: %d/%d techniques share a URL-bearing citation "
        "with some ATT&CK mitigation",
        corpus_shared_pairs, len(technique_citations),
    )

    records: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, Tuple[str, ...], str]] = set()
    actors_seen: Set[str] = set()
    targets: Set[str] = set()

    for actor_name, actor_type, chain, first_seen, last_seen in actor_chains:
        for defense_key, mitigated in defense_to_techniques.items():
            defense_def = defenses[defense_key]
            defense_idx = defense_to_idx[defense_key]
            for pos, technique in enumerate(chain):
                if technique not in mitigated:
                    continue
                # require at least one observed subsequent behaviour, otherwise the
                # record carries no supervision signal for P(A_{t+1} | H_t, D)
                subsequent = chain[pos + 1: pos + 1 + cfg.subsequent_horizon]
                if not subsequent:
                    continue

                ctx_start = max(0, pos - cfg.max_context + 1)
                observed_state = chain[ctx_start: pos + 1]
                target = subsequent[0]

                dedup = (actor_name, defense_key, tuple(observed_state), target)
                if dedup in seen:
                    continue
                seen.add(dedup)

                technique_cites = technique_citations.get(technique, [])
                stats.candidate_pairs_examined += 1
                real_mits = defense_to_objects.get(defense_key, [])
                mit_cites: List[Citation] = []
                for mo in real_mits:
                    key = mo.get("attack_mitigation_id")
                    if key not in mitigation_citations_cache:
                        obj = next(
                            (
                                r
                                for r in bundle.mitigations.values()
                                if r.get("_external_id") == key
                            ),
                            None,
                        )
                        mitigation_citations_cache[key] = (
                            extract_citations(obj) if obj else []
                        )
                    mit_cites.extend(mitigation_citations_cache[key])

                # A single citation documenting both the technique and the
                # mitigation is what upgrades a composed record to REAL_OBSERVED.
                tech_keys = {(c.source_name, c.url) for c in technique_cites}
                shared = [
                    c
                    for c in mit_cites
                    if (c.source_name, c.url) in tech_keys and c.url
                ]

                is_real_observed = len(shared) >= cfg.min_citations_for_real_observed
                if shared:
                    stats.candidate_pairs_with_shared_citation += 1
                pclass = (
                    ProvenanceClass.REAL_OBSERVED
                    if is_real_observed
                    else ProvenanceClass.CONTROLLED_SIMULATION
                )

                window = list(observed_state) + subsequent
                if is_real_observed:
                    citations = shared[:8]
                    conf = 0.9
                    source = shared[0].publisher if shared[0].publisher != "unspecified" else "MITRE ATT&CK"
                    pub_date = shared[0].publication_date or (str(first_seen)[:10] if first_seen else "unknown")
                    report_id = shared[0].reference_id or shared[0].source_name
                    urls = [c.url for c in shared if c.url]
                else:
                    citations = (technique_cites + mit_cites)[:8]
                    cited = len([c for c in technique_cites if c.url])
                    conf = round(min(0.75, 0.35 + 0.05 * cited), 4)
                    source = (
                        technique_cites[0].publisher
                        if technique_cites and technique_cites[0].publisher != "unspecified"
                        else "MITRE ATT&CK"
                    )
                    pub_date = (
                        technique_cites[0].publication_date
                        if technique_cites and technique_cites[0].publication_date
                        else (str(first_seen)[:10] if first_seen else "unknown")
                    )
                    report_id = (
                        technique_cites[0].reference_id or technique_cites[0].source_name
                        if technique_cites
                        else (real_mits[0].get("attack_mitigation_id") if real_mits else "unknown")
                    )
                    urls = [c.url for c in technique_cites if c.url][:2]
                    urls += [m["attack_url"] for m in real_mits if m.get("attack_url")][:2]

                provenance = SequenceProvenance(
                    report_id=str(report_id),
                    source=source,
                    publication_date=pub_date,
                    actor=actor_name,
                    techniques=window,
                    extraction_method=ExtractionMethod.ATTACK_STIX_MITIGATION_PAIR.value,
                    extraction_confidence=conf,
                    provenance_class=pclass,
                    source_urls=list(dict.fromkeys([u for u in urls if u])),
                    citations=citations,
                    supporting_report_count=len(citations),
                    notes=(
                        "REAL_OBSERVED: one real citation documents both the technique "
                        "usage and the mitigation."
                        if is_real_observed
                        else "CONTROLLED_SIMULATION: real `uses` edge and real `mitigates` "
                        "edge composed by us; the pair is not stated together in any "
                        "single report."
                    ),
                ).validate()

                record = {
                    # --- model-facing
                    "sequence": observed_state,
                    "next_technique": target,
                    "defense_id": int(defense_idx),
                    # --- research-spec fields
                    "observed_state": observed_state,
                    "defense_key": defense_key,
                    "defense_name": defense_def.get("name"),
                    "defense_d3fend_id": defense_def.get("d3fend_id"),
                    "observed_subsequent": subsequent,
                    "mitigated_technique": technique,
                    # --- identity / audit
                    "dataset": "CHANAKYA-DCF-SIM",
                    "actor": actor_name,
                    "actor_type": actor_type,
                    "record_id": f"DCFR-{len(records):06d}",
                    "real_attack_mitigations": real_mits,
                    "evidence_year": int(str(first_seen)[:4]) if first_seen else None,
                    "provenance_class": pclass.value,
                    "report_id": provenance.report_id,
                    "source": provenance.source,
                    "publication_date": provenance.publication_date,
                    "extraction_method": provenance.extraction_method,
                    "extraction_confidence": provenance.extraction_confidence,
                    "source_urls": provenance.source_urls,
                    "provenance": provenance.to_dict(),
                }
                records.append(record)
                stats.records += 1
                actors_seen.add(actor_name)
                targets.add(target)
                stats.coverage_by_defense[defense_key] = stats.coverage_by_defense.get(defense_key, 0) + 1
                phase = bundle.technique_phases(technique)
                label = phase[0] if phase else "unknown"
                stats.coverage_by_tactic[label] = stats.coverage_by_tactic.get(label, 0) + 1
                if pclass is ProvenanceClass.REAL_OBSERVED:
                    stats.real_observed += 1
                else:
                    stats.controlled_simulation += 1

    stats.distinct_actors = len(actors_seen)
    stats.distinct_defenses = len(stats.coverage_by_defense)
    stats.distinct_targets = len(targets)

    defense_mapping = {
        "description": (
            "Curated mapping from each project defense to the real MITRE ATT&CK "
            "course-of-action objects implementing the same capability. Reviewable "
            "and challengeable."
        ),
        "defenses": {
            key: {
                "defense_name": defenses[key].get("name"),
                "d3fend_id": defenses[key].get("d3fend_id"),
                "attack_mitigations": defense_to_objects.get(key, []),
                "num_real_techniques_mitigated": len(defense_to_techniques.get(key, set())),
                "techniques_mitigated": sorted(defense_to_techniques.get(key, set())),
            }
            for key in defense_keys
        },
    }

    logger.info(
        "CHANAKYA-DCF-SIM built: %d records (all CONTROLLED_SIMULATION)",
        stats.records,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        logger.info("Wrote CHANAKYA-DCF-SIM -> %s", output_path)
    if mapping_path is not None:
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(defense_mapping, f, indent=2, ensure_ascii=False)
        logger.info("Wrote defense mapping -> %s", mapping_path)

    return records, stats, defense_mapping


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from src.config import KnowledgeConfig
    from src.knowledge.attack import AttackKnowledge
    from src.knowledge.d3fend import DefenseKnowledge

    parser = argparse.ArgumentParser(description="Build CHANAKYA-DCF-SIM from ATT&CK edges and D3FEND defenses")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--mapping-output", type=str, default=None)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    kc = KnowledgeConfig()
    attack = AttackKnowledge(kc.attack_catalog_path)
    defense_knowledge = DefenseKnowledge(kc.defense_catalog_path)
    vocabulary = sorted(attack.techniques.keys())

    records, stats, mapping = build_dcf_real(
        vocabulary=vocabulary,
        defenses={d.defense_id: dict(d.__dict__) for d in defense_knowledge.get_all_defenses()},
        output_path=Path(args.output) if args.output else None,
        mapping_path=Path(args.mapping_output) if args.mapping_output else None,
        allow_download=not args.offline,
        # Must match the training-time defense vocabulary exactly.
        defense_to_idx={d.defense_id: i + 1 for i, d in enumerate(defense_knowledge.get_all_defenses())},
    )
    print(json.dumps(stats.to_dict(), indent=2))


if __name__ == "__main__":
    main()
