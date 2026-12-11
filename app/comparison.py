import re
from typing import Dict, List, Any, Iterable


def normalize_value(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).lower().rstrip(".,")


def extract_entities(query: str) -> List[str]:
    match = re.search(r"compare\s+(.+?)\s+(?:and|versus|vs\.?)\s+(.+?)(?:\s+(?:in terms of|by|with respect to)\s+(.+))?(?:\?|$)", query, re.I)
    if match:
        entities = [match.group(1).strip(), match.group(2).strip()]
        return [normalize_value(e) for e in entities if e]
    parts = re.split(r"\b(?:and|versus|vs\.?)\b", query, flags=re.I)
    return [normalize_value(p) for p in parts if len(p.strip()) > 2][:20]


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
