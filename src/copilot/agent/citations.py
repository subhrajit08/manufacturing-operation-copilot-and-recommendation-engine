"""Inline SOP citation extraction and groundedness verification."""

import re

from copilot.agent.schemas import CitationVerification

_SOP_CITATION_RE = re.compile(r"\[(SOP-\d{3,5})\]", re.IGNORECASE)


def extract_citations(text: str) -> list[str]:
    """Extract unique [SOP-xxx] citations in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _SOP_CITATION_RE.findall(text):
        norm = match.upper()
        if norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return ordered


def verify_citations(text: str, allowed_sop_ids: set[str]) -> CitationVerification:
    """Verify that every inline citation belongs to retrieved context and at least one exists."""
    normalized_allowed = {sid.upper() for sid in allowed_sop_ids}
    found = extract_citations(text)
    verified = [sid for sid in found if sid in normalized_allowed]
    unverified = [sid for sid in found if sid not in normalized_allowed]
    grounded = len(unverified) == 0 and len(verified) > 0
    coverage = round(len(verified) / len(found), 4) if found else 0.0
    return CitationVerification(
        grounded=grounded,
        verified_citations=verified,
        unverified_citations=unverified,
        citation_coverage=coverage,
    )
