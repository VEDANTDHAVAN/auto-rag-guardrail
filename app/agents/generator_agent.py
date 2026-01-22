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
        self.llm = llm_client or SimpleLLM()  # OpenAI, Gemini, local LLM, etc.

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

        return self.llm.generate(prompt)
