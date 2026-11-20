"""Convert pinned public CyOTE Insights incident reconstructions for evaluation.

CyOTE is a published reconstruction corpus, not raw telemetry.  This converter
does not enter the synthetic training path and deliberately uses a distinct
PUBLIC_INCIDENT_RECONSTRUCTION provenance class.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cyote_insights"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "cyote_insights_eval.json"
COMMIT = "e248367ea049c4221c73f57dfa18d08225ea1f03"
REPOSITORY_URL = "https://github.com/idaholab/Insights"
TECHNIQUES_URL = f"{REPOSITORY_URL}/blob/{COMMIT}/api/store/report_techniques.json"
TIMING_URL = f"{REPOSITORY_URL}/blob/{COMMIT}/api/store/report_techniques_timing.json"
LICENSE_URL = f"{REPOSITORY_URL}/blob/{COMMIT}/LICENSE"

_ALIASES = {
    "block serial com": "T1059",
    "command-line interface": "T1059",
    "data destruction": "T1485",
    "data from information repositories": "T1213",
    "drive-by compromise": "T1189",
    "exploit public-facing application": "T1190",
    "denial of service": "T1499",
    "denial of control": None,
    "loss of availability": "T1496",
    "native api": "T1106",
    "network sniffing": "T1040",
    "remote system discovery": "T1018",
    "replication through removable media": "T1091",
    "supply chain compromise": "T1195",
    "valid accounts": "T1078",
    "spearphishing attachment": "T1566",
    "exploitation of remote services": "T1210",
    "lateral tool transfer": "T1570",
    "remote services": "T1021",
    "user execution": "T1204",
    "connection proxy": "T1090",
    "service stop": "T1489",
    "indicator removal on host": "T1070",
    "rootkit": "T1014",
    "scripting": "T1059",
    "commonly used port": "T1071",
    "automated collection": "T1119",
    "masquerading": "T1036",
}


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


def _read_json(path: Path) -> object:
    if not path.exists():
        raise FileNotFoundError(f"CyOTE source not found: {path}")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="cp1252")
    value = json.loads(text)
    if not isinstance(value, list):
        raise ValueError(f"{path.name}: top-level JSON must be a list")
    return value


def load_vocabulary(catalog_path: Optional[Path] = None) -> Dict[str, str]:
    catalog_path = catalog_path or (PROJECT_ROOT / "knowledge" / "attack_catalog.json")
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    return {
        _normalize_name(record["name"]): tid
        for tid, record in data["techniques"].items()
    }


def map_technique_name(name: str, catalog_names: Dict[str, str]) -> Optional[str]:
    normalized = _normalize_name(name)
    supported = set(catalog_names.values())
    if normalized in _ALIASES:
        mapped = _ALIASES[normalized]
        return mapped if mapped in supported else None
    mapped = catalog_names.get(normalized)
    return mapped if mapped in supported else None


def parse_cyote(
    techniques: object,
    timing: object,
    vocabulary: Dict[str, str],
    *,
    commit: str = COMMIT,
) -> Dict[str, object]:
    if not isinstance(techniques, list) or not isinstance(timing, list):
        raise ValueError("technique and timing sources must be JSON arrays")

    names_by_id: Dict[int, set] = defaultdict(set)
    narratives_by_id: Dict[int, List[str]] = defaultdict(list)
    for row in techniques:
        if not isinstance(row, dict):
            raise ValueError("malformed technique record: record must be an object")
        required = ("CaseStudyTechniqueId", "CaseStudyId", "MITRE_TechniqueId", "Technique_Name")
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"malformed technique record: missing {missing}")
        try:
            numeric_id = int(row["MITRE_TechniqueId"])
            incident_id = int(row["CaseStudyId"])
        except (TypeError, ValueError):
            raise ValueError("malformed technique record: incident/technique IDs must be integers")
        name = str(row["Technique_Name"]).strip()
        if not name:
            raise ValueError("malformed technique record: Technique_Name is empty")
        names_by_id[numeric_id].add(name)
        narrative = str(row.get("Technique_Narratives") or "").strip()
        if narrative:
            narratives_by_id[numeric_id].append(narrative)

    if not timing:
        raise ValueError("timing source contains no records")

    by_incident: Dict[int, List[dict]] = defaultdict(list)
    for row in timing:
        if not isinstance(row, dict):
            raise ValueError("malformed timing record: record must be an object")
        required = (
            "CaseStudyObservableTimingId", "CaseStudyID", "UTC_Time",
            "D_Notation", "MITRE_TechniqueID", "TimingOrder",
        )
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"malformed timing record: missing {missing}")
        try:
            incident_id = int(row["CaseStudyID"])
            numeric_id = int(row["MITRE_TechniqueID"])
            timing_order = int(row["TimingOrder"])
        except (TypeError, ValueError):
            raise ValueError("malformed timing record: IDs and TimingOrder must be integers")
        by_incident[incident_id].append({
            "numeric_id": numeric_id,
            "timing_order": timing_order,
            "utc_time": str(row["UTC_Time"]),
            "d_notation": str(row["D_Notation"]),
        })

    catalog_names = vocabulary
    incidents = []
    for incident_id in sorted(by_incident):
        rows = sorted(
            by_incident[incident_id],
            key=lambda r: (r["timing_order"], r["utc_time"], r["d_notation"], r["numeric_id"]),
        )
        mapped = []
        ordering_evidence = []
        unmapped_names = []
        seen = set()
        for row in rows:
            names = sorted(names_by_id.get(row["numeric_id"], set()))
            chosen = None
            for name in names:
                chosen = map_technique_name(name, catalog_names)
                if chosen:
                    break
            if not chosen:
                unmapped_names.extend(names or [f"CYOTE_INTERNAL_{row['numeric_id']}"])
            elif chosen not in seen:
                seen.add(chosen)
                mapped.append(chosen)
            evidence_names = names or [f"CYOTE_INTERNAL_{row['numeric_id']}"]
            ordering_evidence.append({
                "timing_order": row["timing_order"],
                "utc_time": row["utc_time"],
                "d_notation": row["d_notation"],
                "cyote_numeric_technique_id": row["numeric_id"],
                "cyote_technique_names": evidence_names,
                "mapped_attack_id": chosen,
            })

        if not mapped:
            continue
        incidents.append({
            "incident_id": f"CYOTE-{incident_id}",
            "cyote_case_study_id": incident_id,
            "techniques": mapped,
            "ordering_evidence": ordering_evidence,
            "unmapped_technique_names": sorted(set(unmapped_names)),
            "provenance": {
                "provenance_class": "PUBLIC_INCIDENT_RECONSTRUCTION",
                "claims_raw_telemetry": False,
                "claims_observed_intrusion_timeline": True,
                "ordering_source": "CyOTE public timing reconstruction",
                "source_urls": [TECHNIQUES_URL, TIMING_URL, LICENSE_URL],
                "notes": "Publicly documented incident reconstruction, not raw telemetry.",
            },
        })

    return {
        "schema_version": "1",
        "corpus": "CHANAKYA-CYOTE-EVAL",
        "source": "idaholab/Insights",
        "source_commit": commit,
        "source_urls": [REPOSITORY_URL, TECHNIQUES_URL, TIMING_URL, LICENSE_URL],
        "license": "MIT License",
        "license_url": LICENSE_URL,
        "provenance_class": "PUBLIC_INCIDENT_RECONSTRUCTION",
        "training_corpus": False,
        "incident_count": len(incidents),
        "incidents": incidents,
    }


def build_corpus(raw_dir: Path = DEFAULT_RAW_DIR, output: Path = DEFAULT_OUTPUT) -> Dict[str, object]:
    catalog = load_vocabulary()
    techniques = _read_json(raw_dir / "report_techniques.json")
    timing = _read_json(raw_dir / "report_techniques_timing.json")
    corpus = parse_cyote(techniques, timing, catalog)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return corpus


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the separate CyOTE public reconstruction evaluation corpus")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    corpus = build_corpus(args.raw_dir, args.output)
    print(f"Wrote {corpus['incident_count']} incidents to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
