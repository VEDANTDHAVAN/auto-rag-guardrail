from app.agents.ingestion_agent import IngestionAgent

agent = IngestionAgent()

ids = agent.ingest_audio(
    audio_path="assets/audio1.wav",
    base_metadata={
        "domain": "education",
        "language": "en",
        "source": "lecture-recording",
    },
)

print(f"Ingested {len(ids)} audio segments.")
