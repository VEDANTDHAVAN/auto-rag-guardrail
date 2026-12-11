"""
Generator Agent

Responsiblilities:
    - Generate answers ONLY when guardrails allow
    - Use retrieved evidence as the sole context
    - Avoid hallucinations by construction
"""

from typing import Dict, List

from app.llms.simple_llm import SimpleLLM


class GeneratorAgent:
    def __init__(self, llm_client=None):
        if llm_client is not None:
            self.llm = llm_client
            self.provider_name = "custom"
            self.provider_warning = None
        else:
            from app.llms.provider_factory import create_llm
            try:
                self.llm, self.provider_name, self.provider_warning = create_llm()
            except Exception as exc:
                self.llm = SimpleLLM()
                self.provider_name = "simple"
                self.provider_warning = f"Invalid/failed LLM configuration: {exc.__class__.__name__}"

        from app.health import health
        health.set_component("llm", "ready" if self.provider_name == "simple" else "configured", f"LLM provider: {self.provider_name}")

    def generate(
        self,
        query: str,
        retrieved_payloads: List[Dict],
    ) -> str:
        # Generate a grounded answer using retrieved evidence
        if not retrieved_payloads:
            return "I do not have sufficient evidence to answer this question."

        context_blocks = []
        for item in retrieved_payloads:
            payload = item["payload"]
            preview = payload.get("content_preview", "")
            if preview:
                context_blocks.append(preview)

        context = "\n\n".join(context_blocks)

        prompt = f"""
        You are an AI assistant that answers ONLY using the provided evidence.

        Question:
        {query}

        Evidence:
        {context}

        Instructions:
        - If the evidence is insufficient, say so explicitly.
        - Do NOT use external knowledge.
        - Be concise and factual.

        Answer:
        """

        try:
            answer = self.llm.generate(prompt)
        except Exception as exc:
            import logging
            import os
            logger = logging.getLogger("auto_rag.llm")
            logger.warning("LLM request failed provider=%s error=%s", self.provider_name, exc.__class__.__name__)
            fallback = os.getenv("LLM_FALLBACK_TO_SIMPLE", "true").strip().lower() in {"true", "1", "yes"}
            if fallback and self.provider_name != "simple":
                answer = SimpleLLM().generate(prompt)
            else:
                return "Insufficient evidence: the configured live LLM is unavailable."
        from app.grounding import format_cited_answer, grounded_check

        grounded, unsupported = grounded_check(answer, retrieved_payloads)
        if unsupported:
            return "Insufficient evidence: one or more factual claims could not be grounded in retrieved context."

        from app.grounding import citation
        citations = []
        for item in retrieved_payloads:
            source = citation(item["payload"])
            if source not in citations:
                citations.append(source)
        if citations:
            answer = answer.rstrip()
            answer += "\n\nSources: " + "; ".join(citations)
        return answer
