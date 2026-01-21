from app.agents.ingestion_agent import IngestionAgent

agent = IngestionAgent()

ids = agent.ingest_pdf(
    pdf_path="assets/qdrant.pdf",
    base_metadata={
        "domain": "qdrant",
        "document_type": "pdf",
        "source": "user_upload",
    },
)

print(f"Ingested {len(ids)} PDF blocks.")
