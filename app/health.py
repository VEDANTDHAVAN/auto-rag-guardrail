from dataclasses import dataclass, asdict
from threading import Lock
from typing import Dict


@dataclass
class ComponentHealth:
    status: str = "unknown"
    detail: str = ""


class HealthRegistry:
    def __init__(self):
        self.application = "READY"
        self.components: Dict[str, ComponentHealth] = {
            "embedding": ComponentHealth("unknown", "Not initialized"),
            "reranker": ComponentHealth("disabled", "Reranking is disabled or not initialized"),
            "llm": ComponentHealth("ready", "SimpleLLM available"),
            "vector_db": ComponentHealth("unknown", "Not checked"),
        }
        self._lock = Lock()

    def set_component(self, name: str, status: str, detail: str = ""):
        with self._lock:
            self.components[name] = ComponentHealth(status, detail)
            self._recalculate()

    def set_application(self, state: str):
        with self._lock:
            if state not in {"READY", "DEGRADED", "FAILED"}:
                raise ValueError("Invalid application state")
            self.application = state

    def _recalculate(self):
        embedding = self.components["embedding"].status
        if embedding in {"failed", "disabled"}:
            self.application = "DEGRADED"

    def snapshot(self) -> Dict:
        with self._lock:
            return {
                "application_state": self.application,
                "components": {name: asdict(value) for name, value in self.components.items()},
            }


health = HealthRegistry()


WINDOWS_MEMORY_REMEDIATION = (
    "Increase Windows virtual memory/paging-file size, close memory-heavy processes, "
    "and restart Streamlit."
)
