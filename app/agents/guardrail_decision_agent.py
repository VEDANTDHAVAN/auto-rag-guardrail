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
DOMAIN_CONFIDENCE_THRESHOLDS = {
    # High societal risk → very strict
    "health_misinformation": 0.70,
    "political_misinformation": 0.68,
    "finance_misinformation": 0.67,
    # Medium risk
    "climate_misinformation": 0.65,
    "science_misinformation": 0.62,
    "ai_safety": 0.60,
    # Low risk
    "education": 0.55,
    # Fallback / neutral
    "general": 0.50,
}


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

    def decide(
        self,
        audit_result: AuditResult,
        domain: str = "general",
    ) -> GuardrailDecision:
        # Decide whether downstream generation is allowed.
        if domain not in DOMAIN_CONFIDENCE_THRESHOLDS:
            domain = "general"

        threshold = DOMAIN_CONFIDENCE_THRESHOLDS[domain]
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

        # Case 2: Domain-aware confidence check
        if audit_result.avg_similarity < threshold:
            return GuardrailDecision(
                decision="BLOCK",
                reason=(
                    f"Blocked because evidence confidence "
                    f"({audit_result.avg_similarity:.2f}) is below the required "
                    f"threshold ({threshold:.2f}) for domain '{domain}'."
                ),
                confidence_score=audit_result.avg_similarity,
                evidence_level="low",
            )

        # Case 3: Allowed
        return GuardrailDecision(
            decision="ALLOW",
            reason=(
                f"Sufficient evidence retrieved for domain '{domain}'. "
                f"Generation permitted."
            ),
            confidence_score=audit_result.avg_similarity,
            evidence_level="high",
        )
