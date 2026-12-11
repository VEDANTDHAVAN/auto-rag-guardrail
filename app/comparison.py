import re
from typing import Dict, List, Any, Iterable


def normalize_value(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).lower().rstrip(".,")


def extract_entities(query: str) -> List[str]:
    """Compatibility wrapper; new code should use EntityExtractorManager."""
    from app.entity_extraction import HeuristicEntityExtractor
    return [row["name"] for row in HeuristicEntityExtractor().extract(query)]


def build_evidence_table(entities: List[str], retrieved_groups: Dict[str, List[Dict]], attribute: str = "") -> Dict[str, Any]:
    table: Dict[str, Any] = {"entities": [], "attribute": attribute, "missing_evidence": []}
    for entity in entities:
        evidence_rows = []
        items = retrieved_groups.get(entity, [])
        for item in items:
            payload = item.get("payload", {})
            text = payload.get("text") or payload.get("content_preview", "")
            evidence_rows.append({
                "source_file": payload.get("source_file", "unknown"),
                "page": payload.get("page"),
                "section_heading": payload.get("section_heading", ""),
                "normalized_value": normalize_value(text),
                "text": text,
                "chunk_id": payload.get("chunk_id"),
            })
        if evidence_rows:
            table["entities"].append({"entity": entity, "evidence": evidence_rows})
        else:
            table["entities"].append({"entity": entity, "evidence": []})
            table["missing_evidence"].append(entity)
    return table


def synthesize_comparison(table: Dict[str, Any]) -> str:
    lines = ["Multi-document comparison evidence table:"]
    for row in table["entities"]:
        entity = row["entity"]
        evidence = row["evidence"]
        if not evidence:
            lines.append(f"- {entity}: Evidence missing.")
            continue
        first = evidence[0]
        citation = f"{first['source_file']} p. {first['page']}"
        lines.append(f"- {entity}: {first['text']} [{citation}]")
    if table["missing_evidence"]:
        lines.append("Missing evidence for: " + ", ".join(table["missing_evidence"]))
    return "\n".join(lines)
