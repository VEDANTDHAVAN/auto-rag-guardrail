import re
from typing import Iterable, List, Protocol, Optional, Dict, Any


class EntityExtractor(Protocol):
    def extract(self, query: str) -> List[Dict[str, Any]]:
        ...


def normalize_entity(value: str) -> str:
    value = re.sub(r"\s+", " ", value.strip(" ?;,."))
    value = re.sub(r"\bin terms of\b.*$", "", value, flags=re.I).strip()
    return value.lower()


def deduplicate_entities(values: Iterable[str]) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    seen = set()
    for value in values:
        normalized = normalize_entity(value)
        if not normalized or len(normalized) < 2:
            continue
        key = normalized
        if key in seen:
            continue
        seen.add(key)
        output.append({"name": normalized, "aliases": [value.strip()]})
    return output


class HeuristicEntityExtractor:
    def extract(self, query: str) -> List[Dict[str, Any]]:
        match = re.search(
            r"compare\s+(.+?)\s+(?:and|versus|vs\.?)\s+(.+?)(?:\s+(?:in terms of|by|with respect to)\s+(.+))?(?:\?|$)",
            query,
            re.I,
        )
        if match:
            return deduplicate_entities([match.group(1), match.group(2)])

        parts = re.split(r"\b(?:and|versus|vs\.?)\b", query, flags=re.I)
        return deduplicate_entities(parts)


class LLMEntityExtractor:
    def __init__(self, llm):
        self.llm = llm

    def extract(self, query: str) -> List[Dict[str, Any]]:
        prompt = (
            "Extract entity names for a document comparison. Return only a JSON array of objects "
            "with name and aliases. Do not include attributes or explanatory text.\nQuestion: " + query
        )
        try:
            response = self.llm.generate(prompt)
            import json
            data = json.loads(response)
            entities = []
            for row in data if isinstance(data, list) else []:
                if isinstance(row, str):
                    name = row
                    aliases = [row]
                elif isinstance(row, dict):
                    name = str(row.get("name", ""))
                    aliases = row.get("aliases", [])
                    aliases = aliases if isinstance(aliases, list) else [name]
                else:
                    continue
                normalized = normalize_entity(name)
                if normalized:
                    entities.append({"name": normalized, "aliases": [str(a) for a in aliases if str(a).strip()] or [name]})
            return deduplicate_entity_rows(entities)
        except Exception:
            return []


def deduplicate_entity_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output = []
    seen = set()
    for row in rows:
        name = normalize_entity(str(row.get("name", "")))
        if not name or name in seen:
            continue
        seen.add(name)
        aliases = deduplicate_aliases(row.get("aliases", []) + [name])
        output.append({"name": name, "aliases": aliases})
    return output


def deduplicate_aliases(values: Iterable[str]) -> List[str]:
    result = []
    seen = set()
    for value in values:
        value = str(value).strip()
        key = value.lower()
        if value and key not in seen:
            seen.add(key)
            result.append(value)
    return result


class EntityExtractorManager:
    def __init__(self, llm=None, llm_enabled: bool = False):
        self.heuristic = HeuristicEntityExtractor()
        self.llm_backend = LLMEntityExtractor(llm) if llm is not None and llm_enabled else None

    def extract(self, query: str) -> List[Dict[str, Any]]:
        if self.llm_backend is not None:
            llm_entities = self.llm_backend.extract(query)
            if llm_entities:
                return llm_entities
        return self.heuristic.extract(query)
