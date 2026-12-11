import os
import sys
import tempfile

import streamlit as st

os.environ["ACCELERATE_DISABLE_RICH"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.agents.domain_classifier import DomainClassifier
from app.agents.generator_agent import GeneratorAgent
from app.agents.guardrail_decision_agent import GuardrailDecisionAgent
from app.agents.ingestion_agent import IngestionAgent, IngestionItem
from app.agents.retrieval_audit_agent import RetrievalAuditAgent
from app.config import load_config
from app.health import health

# --------------------------------------------------
# App setup
# --------------------------------------------------

st.set_page_config(
    page_title="Auto-RAG Guardrail System",
    layout="wide",
)

st.title("Auto-RAG Guardrail System")
st.caption("Multimodal ingestion with evidence-based guardrails")


app_config, config_errors = load_config()
if config_errors:
    st.error("Configuration errors: " + "; ".join(config_errors))

st.sidebar.header("LLM Provider")
provider_choice = st.sidebar.selectbox("Provider", ["simple", "groq"], index=0 if app_config.llm_provider == "simple" else 1)
groq_model_choice = st.sidebar.text_input("Groq model", value=os.getenv("GROQ_MODEL", app_config.groq_model))
os.environ["LLM_PROVIDER"] = provider_choice
if groq_model_choice:
    os.environ["GROQ_MODEL"] = groq_model_choice


@st.cache_resource
def load_agents():
    try:
        from app.vectorstores.factory import get_vector_store
        store_health = get_vector_store().health()
        health.set_component("vector_db", store_health["status"], str(store_health))
    except Exception as exc:
        health.set_component("vector_db", "failed", exc.__class__.__name__)

    if app_config.enable_reranking:
        health.set_component("reranker", "fallback", "Lazy reranker; active mode is resolved on first rerank")
    else:
        health.set_component("reranker", "disabled", "Reranking disabled")

    return {
        "ingestion": IngestionAgent(),
        "audit": RetrievalAuditAgent(),
        "decision": GuardrailDecisionAgent(),
        "domain": DomainClassifier(),
        "generator": GeneratorAgent(),
    }


agents = load_agents()

ingestion_agent = agents["ingestion"]
audit_agent = agents["audit"]
decision_agent = agents["decision"]
domain_classifier = agents["domain"]
generator_agent = agents["generator"]

health_snapshot = health.snapshot()
state = health_snapshot["application_state"]
status_icon = {"READY": "🟢", "DEGRADED": "🟠", "FAILED": "🔴"}.get(state, "⚪")
st.sidebar.subheader("System Health")
st.sidebar.write(f"{status_icon} Application: **{state}**")
for component, component_health in health_snapshot["components"].items():
    st.sidebar.write(f"- {component}: **{component_health['status']}**")
if getattr(audit_agent, "model_error", None):
    st.sidebar.warning(
        "Increase Windows virtual memory/paging-file size, close memory-heavy processes, and restart Streamlit."
    )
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

    is_domain_seed = st.sidebar.checkbox(
        "This is a domain classification seed",
        value=False,
    )

    if st.sidebar.button("Ingest Text") and text_input.strip():
        item = IngestionItem(
            content=text_input,
            metadata=base_metadata,
        )

        if is_domain_seed:
            ids = ingestion_agent.ingest_domain_seeds([item])
        else:
            ids = ingestion_agent.ingest([item])

        st.sidebar.success(f"Ingested text (ID: {ids[0]})")

# ---- File-based Ingestion ----
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload file",
        type=["pdf", "png", "jpg", "jpeg", "wav", "mp3", "m4a"],
    )

    is_domain_seed = st.sidebar.checkbox(
        "Use PDF for domain classification (DOMAIN_EXAMPLES)",
        value=False,
    )

    if uploaded_file and st.sidebar.button("Ingest File"):
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
            if upload_type == "PDF":
                if is_domain_seed:
                    ids = ingestion_agent.ingest_domain_pdf_seeds(
                        pdf_path=tmp_path,
                        domain=metadata_domain,
                    )
                    st.sidebar.success(
                        f"Ingested {len(ids)} PDF blocks into DOMAIN_EXAMPLES"
                    )
                else:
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
    with st.expander("Supported Domains & Risk Levels"):
        st.markdown("""
        - **Health misinformation** (very high risk)
        - **Political misinformation** (very high risk)
        - **Finance misinformation** (high risk)
        - **Climate misinformation** (medium risk)
        - **Science misinformation** (medium risk)
        - **AI safety** (medium risk)
        - **Education** (low risk)
        - **General** (fallback)
        """)

    with st.spinner("Classifying query domain..."):
        domain_result = domain_classifier.classify(query)

    with st.spinner("Auditing retrieval quality..."):
        audit_result = audit_agent.audit(query)
        decision = decision_agent.decide(
            audit_result,
            domain=domain_result.domain,
        )

    st.markdown("### 🧭 Domain Classification")

    col_d1, col_d2 = st.columns(2)

    with col_d1:
        st.metric(
            label="Predicted Domain",
            value=domain_result.domain,
        )

    with col_d2:
        st.metric(
            label="Domain Confidence",
            value=f"{domain_result.confidence:.3f}",
        )

    if domain_result.evidence:
        with st.expander("Domain Evidence (Seed Matches)"):
            for ev in domain_result.evidence:
                st.write(f"- **Score:** {ev['score']:.3f} — {ev['seed_text']}")

    st.markdown("---")
    st.markdown("### 🔍 Retrieval Audit")

    if getattr(audit_result, "model_error", None):
        st.error(
            "Embedding model could not be loaded. Retrieval was blocked safely. "
            "Free virtual memory/paging-file space or set a smaller/local embedding model, then restart Streamlit."
        )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Average Similarity Score",
            value=f"{audit_result.avg_similarity:.3f}",
        )
        st.write("Hallucination Risk:", audit_result.hallucination_risk)
        st.write("Retrieved Items:", len(audit_result.retrieved_payloads))

    with col2:
        st.markdown("### 🛡️ Guardrail Decision")
        if decision.decision == "ALLOW":
            st.success("✅ Generation Allowed")
        else:
            st.error("❌ Generation Blocked")

        st.write("Reason:", decision.reason)
        st.write("Evidence Level:", decision.evidence_level)

    st.markdown("### 📚 Retrieved Evidence")

    if audit_result.retrieved_payloads:
        sorted_evidence = sorted(
            audit_result.retrieved_payloads,
            key=lambda x: x["score"],
            reverse=True,
        )

        for idx, item in enumerate(sorted_evidence, start=1):
            score = item["score"]
            payload = item["payload"]

            title = (
                f"⭐ Top Evidence — Similarity: {score:.3f}"
                if idx == 1
                else f"Evidence #{idx} — Similarity: {score:.3f}"
            )
            with st.expander(title):
                # Core content
                if "content_preview" in payload:
                    st.markdown("**Content Preview:**")
                    st.write(payload["content_preview"])

                if "seed_text" in payload:
                    st.markdown("**Seed Text:**")
                    st.write(payload["seed_text"])

                # Metadata
                st.markdown("**Metadata:**")
                meta = {
                    k: v
                    for k, v in payload.items()
                    if k not in ["content_preview", "seed_text"]
                }
                st.json(meta)
    else:
        st.info("No evidence retrieved from long-term memory.")

    if decision.decision == "ALLOW":
        answer = generator_agent.generate(
            query=query,
            retrieved_payloads=audit_result.retrieved_payloads,
        )

        st.subheader("📘 Answer (Evidence-Grounded)")
        st.write(answer)
    else:
        st.warning(
            "The system cannot answer this question due to insufficient evidence."
        )

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")
st.caption("This system refuses to generate responses without sufficient evidence.")
