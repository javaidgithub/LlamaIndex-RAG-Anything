"""Streamlit RAG chatbot: multi-file upload (Docling) -> LlamaIndex -> ChromaDB,
with duplicate detection and a multi-provider LLM factory.

Run with: streamlit run app.py
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st


from models.llm_factory import PROVIDER_MODELS, get_embed_model, get_llm
from rag.ingestion import ingest_documents, load_index
from rag.parser import SUPPORTED_EXTENSIONS, parse_file_to_documents
from rag.retriever import build_query_engine, query_knowledge_base
from rag.vectordb import get_collection_stats, get_storage_context
from utils.file_hash import compute_bytes_hash
from utils.metadata_store import FileRecord, MetadataStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("data/uploaded_files")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
METADATA_PATH = "data/metadata.json"

st.set_page_config(page_title="RAG Chatbot", page_icon="💬", layout="wide")


# --------------------------------------------------------------------------- #
# Session state initialization
# --------------------------------------------------------------------------- #
def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "metadata_store" not in st.session_state:
        st.session_state.metadata_store = MetadataStore(METADATA_PATH)
    if "storage_context" not in st.session_state:
        st.session_state.storage_context = get_storage_context()
    if "has_indexed_docs" not in st.session_state:
        st.session_state.has_indexed_docs = (
            st.session_state.metadata_store.stats()["total_files"] > 0
        )


# --------------------------------------------------------------------------- #
# Sidebar: provider/model/key selection
# --------------------------------------------------------------------------- #
def render_sidebar() -> tuple[str, str, str]:
    st.sidebar.header("Model Configuration")

    provider = st.sidebar.selectbox("Provider", list(PROVIDER_MODELS.keys()), index=0)
    model_choice = st.sidebar.selectbox("Model", PROVIDER_MODELS[provider])
    if model_choice == "Other models...":
        model_name = st.sidebar.text_input("Model name", value="")
    else:
        model_name = model_choice

    env_key_map = {
        "openai": "OPENAI_API_KEY",
        "gemini": "GOOGLE_API_KEY",
        "groq": "GROQ_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }
    api_key = st.sidebar.text_input(
        f"{provider.title()} API key",
        type="password",
        value=os.environ.get(env_key_map[provider], ""),
    )

    st.sidebar.divider()
    render_file_uploader()

    st.sidebar.divider()
    render_kb_stats()

    return provider, model_name, api_key


def render_file_uploader() -> None:
    st.sidebar.header("Documents")
    uploaded_files = st.sidebar.file_uploader(
        "Upload one or more files",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )

    if uploaded_files and st.sidebar.button("Process files"):
        for uploaded_file in uploaded_files:
            process_uploaded_file(uploaded_file)


def render_kb_stats() -> None:
    st.sidebar.header("Knowledge Base")
    file_stats = st.session_state.metadata_store.stats()
    chroma_stats = get_collection_stats()
    st.sidebar.metric("Total files", file_stats["total_files"])
    st.sidebar.metric("Total chunks", file_stats["total_chunks"])
    st.sidebar.metric("Collection size (vectors)", chroma_stats["collection_size"])

    with st.sidebar.expander("Indexed files"):
        records = st.session_state.metadata_store.all_records()
        if not records:
            st.caption("No files indexed yet.")
        for r in records:
            st.caption(f"📄 {r.filename} — {r.num_chunks} chunks")


# --------------------------------------------------------------------------- #
# Upload -> hash -> duplicate check -> parse -> ingest
# --------------------------------------------------------------------------- #
def process_uploaded_file(uploaded_file) -> None:
    file_bytes = uploaded_file.getvalue()
    file_hash = compute_bytes_hash(file_bytes)
    store: MetadataStore = st.session_state.metadata_store

    if store.is_duplicate(file_hash):
        st.sidebar.warning(f"⚠️ '{uploaded_file.name}' is already indexed — skipping.")
        return

    save_path = UPLOAD_DIR / f"{file_hash}_{uploaded_file.name}"
    save_path.write_bytes(file_bytes)

    with st.sidebar.status(f"Processing {uploaded_file.name}...", expanded=False) as status:
        try:
            status.update(label=f"Parsing {uploaded_file.name} with Docling...")
            documents = parse_file_to_documents(save_path, uploaded_file.name)

            status.update(label="Generating embeddings and indexing...")
            # Embedding model choice mirrors the active chat provider when possible.
            # embed_model = get_embed_model(
            #     provider=st.session_state.get("active_provider", "openai"),
            #     api_key=st.session_state.get("active_api_key"),
            # )
            embed_model = get_embed_model()
            num_chunks = ingest_documents(
                documents, st.session_state.storage_context, embed_model
            )

            store.add_record(
                FileRecord(
                    file_hash=file_hash,
                    filename=uploaded_file.name,
                    stored_path=str(save_path),
                    file_type=save_path.suffix.lower(),
                    num_chunks=num_chunks,
                    size_bytes=len(file_bytes),
                    indexed_at=datetime.now(timezone.utc).isoformat(),
                )
            )
            st.session_state.has_indexed_docs = True
            status.update(label=f"✅ Indexed {uploaded_file.name} ({num_chunks} chunks)", state="complete")
        except Exception as exc:
            logger.exception("Failed to process %s", uploaded_file.name)
            status.update(label=f"❌ Failed: {exc}", state="error")


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #
def render_chat(provider: str, model_name: str, api_key: str) -> None:
    st.session_state.active_provider = provider
    st.session_state.active_api_key = api_key

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for s in msg["sources"]:
                        st.caption(s)

    question = st.chat_input("Ask a question...")
    if not question:
        return

    if not model_name or not api_key:
        st.error("Please provide a model name and API key in the sidebar.")
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            llm = get_llm(provider=provider, model_name=model_name, api_key=api_key)

            if st.session_state.has_indexed_docs:
                with st.spinner("Retrieving relevant context..."):
                    # embed_model = get_embed_model(provider=provider, api_key=api_key)
                    embed_model = get_embed_model()
                    index = load_index(st.session_state.storage_context, embed_model)
                    query_engine = build_query_engine(index, llm)
                    response = query_knowledge_base(query_engine, question)
                answer = str(response)
                sources = [
                    f"{n.metadata.get('file_name', 'unknown')} (score: {n.score:.2f})"
                    for n in getattr(response, "source_nodes", [])
                ]
            else:
                # Mode 2: general assistant, no retrieval.
                completion = llm.complete(question)
                answer = str(completion)
                sources = []

            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.caption(s)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as exc:
            logger.exception("Chat generation failed")
            st.error(f"Error generating response: {exc}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    init_session_state()
    st.title("💬 RAG Chatbot")
    st.caption(
        "Chat freely, or upload documents (PDF, DOCX, XLSX, CSV, TXT, MD) "
        "to ask grounded questions over them."
    )

    provider, model_name, api_key = render_sidebar()

    mode_label = "Knowledge Base mode" if st.session_state.has_indexed_docs else "General Assistant mode"
    st.info(f"Current mode: **{mode_label}**", icon="📚" if st.session_state.has_indexed_docs else "🤖")

    render_chat(provider, model_name, api_key)


if __name__ == "__main__":
    main()
