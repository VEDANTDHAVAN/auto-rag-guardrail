from app.agents.guardrail_decision_agent import GuardrailDecisionAgent
from app.agents.retrieval_audit_agent import RetrievalAuditAgent

audit_agent = RetrievalAuditAgent()
decision_agent = GuardrailDecisionAgent()
audit_result = audit_agent.audit(
    "Why do RAG systems hallucinate when retrieval confidence is low?"
)
decision = decision_agent.decide(audit_result)

print("Decision:", decision.decision)
print("Reason:", decision.reason)
print("Confidence:", decision.confidence_score)
print("Evidence Level:", decision.evidence_level)
