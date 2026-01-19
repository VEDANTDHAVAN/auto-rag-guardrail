# pyright: reportUndefinedVariable=false
from app.agents.retrieval_audit_agent import RetrievalAuditAgent

agent = RetrievalAuditAgent()

result = agent.audit("Why do RAG systems hallucinate when retrieval confidence is Low?")

print("Avg similarity:", result.avg_similarity)
print("Hallucination risk:", result.hallucination_risk)
print("Retrieved items:", len(result.retrieved_payloads))
