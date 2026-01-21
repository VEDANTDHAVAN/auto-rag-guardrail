import streamlit as st
import tempfile
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.agents.ingestion_agent import IngestionAgent, IngestionItem
from app.agents.retrieval_audit_agent import RetrievalAuditAgent
from app.agents.guardrail_decision_agent import GuardrailDecisionAgent

# --------------------------------------------------
# App setup
# --------------------------------------------------

st.set_page_config(
    page_title="Auto-RAG Guardrail System",
    layout="wide",
)

st.title("Auto-RAG Guardrail System")
st.caption("Multimodal ingestion with evidence-based guardrails")

ingestion_agent = IngestionAgent()
audit_agent = RetrievalAuditAgent()
decision_agent = GuardrailDecisionAgent()

# --------------------------------------------------
# Sidebar: Ingestion
# --------------------------------------------------

st.sidebar.header("📥 Ingest Knowledge")

upload_type = st.sidebar.selectbox(
    "Select input type",
    ["Text", "PDF", "Image", "Audio"],
)

metadata_domain = st.sidebar.text_input(
    "Domain (e.g. ai_safety, education)",
    value="general",
)

metadata_source = st.sidebar.text_input(
    "Source",
    value="user_upload",
)

base_metadata = {
    "domain": metadata_domain,
    "source": metadata_source,
}

# ---- Text Ingestion ----
if upload_type == "Text":
    text_input = st.sidebar.text_area(
        "Paste text content",
        height=200,
    )

    if st.sidebar.button("Ingest Text") and text_input.strip():
        item = IngestionItem(
            content=text_input,
            metadata=base_metadata,
        )
        ids = ingestion_agent.ingest([item])
        st.sidebar.success(f"Ingested text (ID: {ids[0]})")

# ---- File-based Ingestion ----
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload file",
        type=["pdf", "png", "jpg", "jpeg", "wav", "mp3", "m4a"],
    )

    if uploaded_file and st.sidebar.button("Ingest File"):
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
            if upload_type == "PDF":
                ids = ingestion_agent.ingest_pdf(
                    pdf_path=tmp_path,
                    base_metadata=base_metadata,
                )
                st.sidebar.success(f"Ingested {len(ids)} PDF blocks")

            elif upload_type == "Image":
                item = IngestionItem(
                    image_path=tmp_path,
                    metadata=base_metadata,
                )
                ids = ingestion_agent.ingest([item])
                st.sidebar.success("Image ingested successfully")

            elif upload_type == "Audio":
                ids = ingestion_agent.ingest_audio(
                    audio_path=tmp_path,
                    base_metadata=base_metadata,
                )
                st.sidebar.success(f"Ingested {len(ids)} audio segments")

        finally:
            os.remove(tmp_path)

# --------------------------------------------------
# Main Panel: Query + Guardrail
# --------------------------------------------------

st.header("🔍 Query & Guardrail Decision")

query = st.text_input(
    "Enter a query",
    placeholder="Why do RAG systems hallucinate when retrieval confidence is low?",
)

if st.button("Run Guardrail Check") and query.strip():
    with st.spinner("Auditing retrieval quality..."):
        audit_result = audit_agent.audit(query)
        decision = decision_agent.decide(audit_result)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Retrieval Audit")
        st.metric(
            label="Average Similarity Score",
            value=f"{audit_result.avg_similarity:.3f}",
        )
        st.write("Hallucination Risk:", audit_result.hallucination_risk)
        st.write("Retrieved Items:", len(audit_result.retrieved_payloads))

    with col2:
        st.subheader("Guardrail Decision")
        if decision.decision == "ALLOW":
            st.success("✅ Generation Allowed")
        else:
            st.error("❌ Generation Blocked")

        st.write("Reason:", decision.reason)
        st.write("Evidence Level:", decision.evidence_level)

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")
st.caption(
    "This system refuses to generate responses without sufficient evidence."
)
