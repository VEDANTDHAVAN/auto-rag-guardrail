import re
from typing import Dict, List, Tuple


def split_claims(answer: str) -> List[str]:
    claims = []
    for c in answer.splitlines():
        c = c.strip()
        c = re.sub(r"^[-*]\s*", "", c)
        c = re.sub(r"\s*\[[^]]*\]\s*$", "", c)
        if c and not c.startswith("I do not") and not c.startswith("Answer for:") and not c.startswith("Insufficient evidence"):
            claims.append(c)
    return claims


def claim_support(claim: str, contexts: List[str]) -> bool:
    if not contexts:
        return False
    claim_terms = set(re.findall(r"\b[A-Za-z0-9][A-Za-z0-9.-]{2,}\b", claim.lower()))
    stop = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have", "its"}
    claim_terms -= stop
    if not claim_terms:
        return True
    for context in contexts:
        context_terms = set(re.findall(r"\b[A-Za-z0-9][A-Za-z0-9.-]{2,}\b", context.lower()))
        overlap = len(claim_terms & context_terms) / len(claim_terms)
        if overlap >= 0.55:
            return True
    return False


def grounded_check(answer: str, retrieved_payloads: List[Dict]) -> Tuple[bool, List[str]]:
    contexts = [
        p.get("payload", {}).get("text")
        or p.get("payload", {}).get("content_preview", "")
        for p in retrieved_payloads
    ]
    unsupported = [claim for claim in split_claims(answer) if not claim_support(claim, contexts)]
    return not unsupported, unsupported


def citation(payload: Dict) -> str:
    source = payload.get("source_file", "unknown source")
    page = payload.get("page")
    heading = payload.get("section_heading")
    base = f"{source}, p. {page}" if page is not None else source
    return f"{base}" + (f", section: {heading}" if heading else "")


def format_cited_answer(query: str, retrieved_payloads: List[Dict]) -> str:
    if not retrieved_payloads:
        return "Insufficient evidence: no relevant retrieved context was found."
    lines = [f"Answer for: {query}"]
    for item in retrieved_payloads[:5]:
        payload = item.get("payload", {})
        text = payload.get("text") or payload.get("content_preview", "")
        if text:
            lines.append(f"- {text.strip()} [{citation(payload)}]")
    return "\n".join(lines)
