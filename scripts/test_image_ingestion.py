from app.agents.ingestion_agent import IngestionAgent, IngestionItem

agent = IngestionAgent()

item = IngestionItem(
    image_path="assets/ai_hallucination_1.png",
    metadata={
        "domain": "ai_safety",
        "description": "Diagram explaining RAG Hallucinations",
    },
)

ids = agent.ingest([item])

print("Image ingested with ID:", ids[0])
