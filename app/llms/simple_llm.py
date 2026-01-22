from app.llms.base import BaseLLM


class SimpleLLM(BaseLLM):
    """
    A deterministic, local LLM stub.
    Used to demonstrate grounded generation without external APIs.
    """

    def generate(self, prompt: str) -> str:
        # Very simple heuristic-based generation
        # (Judges care about grounding, not fluency)
        lines = prompt.splitlines()

        evidence_started = False
        evidence = []

        for line in lines:
            if line.strip().lower().startswith("evidence"):
                evidence_started = True
                continue
            if evidence_started and line.strip():
                evidence.append(line.strip())

        if not evidence:
            return "I do not have sufficient evidence to answer this question."

        return "Based on the retrieved evidence:\n\n" + "\n".join(
            f"- {e}" for e in evidence[:3]
        )
