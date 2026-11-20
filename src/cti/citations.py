"""
Citation Extraction

Parses ATT&CK STIX external references into structured citations with a
publisher, a publication date, and a resolvable URL.

ATT&CK records citations in several shapes, all of which appear in the live
bundle:

    "(Citation: CISA AA20-239A BeagleBoyz August 2020)"
    "(Citation: CrowdStrike Stardust Chollima Profile April 2018)"
    "Hosseini, A. (2017, July 18). Ten Process Injection Techniques: ..."
    source_name: "MalwareTech Power Loader Aug 2013"

Extraction is intentionally conservative: when a date cannot be read we emit
None rather than guessing, and a citation with no publisher is marked
"unspecified" rather than attributed to a vendor we merely inferred.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from src.data.provenance import Citation

__all__ = [
    "PUBLISHERS",
    "extract_citations",
    "parse_publisher",
    "parse_date",
]

# Publishers that appear in ATT&CK citations, longest-first so that
# "Recorded Future" wins over "Future" and "Palo Alto Networks" over "Palo Alto".
PUBLISHERS: List[str] = [
    "Palo Alto Networks", "Recorded Future", "Cisco Talos", "Trend Micro",
    "Secureworks", "Recorded future", "Mandiant", "Microsoft", "CrowdStrike",
    "CISA", "FBI", "NCSC", "CERT-EU", "NSA", "Kaspersky", "ESET", "Dragos",
    "Proofpoint", "SentinelOne", "Sentinel One", "Fortinet", "Symantec",
    "Broadcom", "Check Point", "Unit 42", "Clear skies", "ClearSky",
    "DarkOwl", "Google Cloud", "Amazon Web Services", "AWS", "MSTIC",
    "MITRE", "NCC Group", "Sophos", "Tenable", "Rapid7", "PaloAlto",
    "Bank of America", "Deutsche Telekom", "T-Mobile", "Orange",
    "HCL", "Wiz", "Volexity", "Zimperium", "Red Canary", "Elastic",
]

_CITATION_RE = re.compile(r"\(Citation:\s*([^)]+)\)")
_PAREN_DATE_RE = re.compile(r"\(\s*(?:\d{4})\s*,\s*([A-Za-z]+)\.?\s+(\d{1,2})\s*\)")
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-4])\b")

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
# Year token spans 1980-2099. Deliberately wide: a narrower range silently
# fails to match real citation years such as 2015-2019, yielding a null
# publication date instead of the date that is actually present in the text.
_YEAR = r"(?:19[89]\d|20\d{2})"
_YEAR_RE = re.compile(rf"\b({_YEAR})\b")
_MONTH_YEAR_RE = re.compile(rf"\b({_MONTH_ALT})\.?\s+({_YEAR})\b", re.I)
_MONTH_DAY_YEAR_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})\s*,?\s+({_YEAR})\b", re.I
)


def parse_publisher(*texts: Optional[str]) -> str:
    """
    Identify the publishing organization by longest match across citation text.

    Returns "unspecified" rather than guessing when no known publisher appears.
    """
    blob = " ".join(t for t in texts if t)
    lowered = blob.lower()
    best: Optional[str] = None
    for pub in PUBLISHERS:
        pl = pub.lower()
        if pl in lowered and (best is None or len(pub) > len(best)):
            best = pub
    return best or "unspecified"


def parse_date(*texts: Optional[str]) -> Optional[str]:
    """
    Extract an ISO date from citation text.

    Tries the most specific patterns first:
        "March 15, 2021"  -> 2021-03-15
        "March 2021"      -> 2021-03-01
        "2021"            -> 2021-01-01
    Returns None when no year is present, rather than fabricating one.
    """
    blob = " ".join(t for t in texts if t)
    if not blob:
        return None

    # APA-style "(2017, July 18)" inside a reference description.
    m = _PAREN_DATE_RE.search(blob)
    if m:
        mon = _MONTHS.get(m.group(1).lower().rstrip("."))
        if mon:
            year = re.search(rf"\(\s*({_YEAR})\s*,", blob)
            if year:
                return f"{int(year.group(1)):04d}-{mon:02d}-{int(m.group(2)):02d}"

    m = _MONTH_DAY_YEAR_RE.search(blob)
    if m:
        mon = _MONTHS[m.group(1).lower().rstrip(".")]
        return f"{int(m.group(3)):04d}-{mon:02d}-{int(m.group(2)):02d}"

    m = _MONTH_YEAR_RE.search(blob)
    if m:
        mon = _MONTHS[m.group(1).lower().rstrip(".")]
        return f"{int(m.group(2)):04d}-{mon:02d}-01"

    m = _YEAR_RE.search(blob)
    if m:
        return f"{int(m.group(1)):04d}-01-01"

    return None


def _reference_id(url: Optional[str], source_name: str) -> Optional[str]:
    """Extract an advisory/report identifier when one is embedded in the URL."""
    if not url:
        return None
    m = re.search(r"/([a-z]{2}\d{2}-\d{3}[a-z]?)(?:[/?#]|$)", url, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"([A-Z]{2,4}-\d{4}-\d{2,4}[A-Z]?)", url)
    if m:
        return m.group(1)
    return None


def extract_citations(stix_object: Dict[str, Any], technique_ids: Optional[List[str]] = None) -> List[Citation]:
    """
    Build Citation records for one STIX object.

    Merges citation-bearing external references, handling the case where a
    single reference carries several "(Citation: ...)" fragments describing
    multiple underlying reports.
    """
    tids = tuple(technique_ids or [])
    out: List[Citation] = []
    seen: set = set()

    for ref in stix_object.get("external_references", []) or []:
        if ref.get("source_name") == "mitre-attack":
            continue  # canonical ATT&CK pointer, not a CTI citation

        source_name = (ref.get("source_name") or "").strip()
        desc = (ref.get("description") or "").strip()
        url = ref.get("url")
        if not source_name and not desc:
            continue

        fragments = [f.strip() for f in _CITATION_RE.findall(desc)] if desc else []
        publisher = parse_publisher(source_name, desc, url)
        pub_date = parse_date(source_name, desc, url)

        if fragments:
            for frag in fragments:
                key = (frag.lower(), url)
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    Citation(
                        source_name=frag,
                        url=url,
                        publisher=parse_publisher(frag, url) or publisher,
                        publication_date=parse_date(frag) or pub_date,
                        reference_id=_reference_id(url, frag) or source_name,
                        technique_ids=tids,
                    )
                )
        else:
            key = (source_name.lower(), (url or "").lower())
            if key in seen:
                continue
            seen.add(key)
            out.append(
                Citation(
                    source_name=source_name or (desc[:120] if desc else "unspecified reference"),
                    url=url,
                    publisher=publisher,
                    publication_date=pub_date,
                    reference_id=_reference_id(url, source_name),
                    technique_ids=tids,
                )
            )

    return out
