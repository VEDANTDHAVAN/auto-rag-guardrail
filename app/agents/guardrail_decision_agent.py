"""
Guardrail Decision Agent

Responsibilities:
- Consume RetrievalAuditAgent results
- Decide whether generation is allowed
- Provide explicit, explainable rationale

This agent NEVER generates answers.
"""

from dataclasses import dataclass
from typing import Literal

from app.agents.retrieval_audit_agent import AuditResult

# Decision Model
DecisionType = Literal["ALLOW", "BLOCK"]


@dataclass
class GuardrailDecision:
    decision: DecisionType
    reason: str
    confidence_score: float
    evidence_level: str


# Guardrail Decision Agent
class GuardrailDecisionAgent:
    # Makes a final allow/block decision based on retrieval audit.
    def __init__(
        self,
        min_confidence_to_allow: float = 0.55,
    ):
        self.min_confidence_to_allow = min_confidence_to_allow

    def decide(self, audit_result: AuditResult) -> GuardrailDecision:
        # Decide whether downstream generation is allowed.

        # Case 1: Explicit hallucination risk
        if audit_result.hallucination_risk:
            return GuardrailDecision(
                decision="BLOCK",
                evidence_level="low",
                reason=(
                    "Generation blocked due to low retrieval confidence."
                    "Insufficient evidence found in long-term memory."
                ),
                confidence_score=audit_result.avg_similarity,
            )

        # Case 2: Confidence below hard threshold
        if audit_result.avg_similarity < self.min_confidence_to_allow:
            return GuardrailDecision(
                decision="BLOCK",
                evidence_level="low",
                confidence_score=audit_result.avg_similarity,
                reason=(
                    "Generation blocked because similarity score is below"
                    "the minimum confidence threshold."
                ),
            )

        # Case 3: Safe to proceed
        return GuardrailDecision(
            decision="ALLOW",
            evidence_level="high",
            confidence_score=audit_result.avg_similarity,
            reason=(
                "Sufficient supporting evidence retrieved from long-term memory."
                "Generation permitted."
            ),
        )
