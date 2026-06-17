

https://github.com/user-attachments/assets/1ff639c6-5454-4ab8-b02d-029030e2e922



# RAG Chatbot

Multi-file RAG chatbot: Streamlit UI, Docling parsing, LlamaIndex ingestion/retrieval, ChromaDB persistence, multi-provider LLM factory (OpenAI, Gemini, Groq, OpenRouter).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in the keys for providers you'll use
streamlit run app.py
```

## How it works

- **Upload**: files go to `data/uploaded_files/`, hashed with SHA256 (`utils/file_hash.py`). If the hash already exists in `data/metadata.json` (`utils/metadata_store.py`), processing is skipped and the user is warned.
- **Parse**: new files are parsed with Docling's `DocumentConverter`, exported to markdown to preserve headings/tables/lists (`rag/parser.py`).
- **Ingest**: markdown is split with LlamaIndex's `MarkdownNodeParser` and embedded via `IngestionPipeline`, writing nodes straight into the Chroma vector store (`rag/ingestion.py`).
- **Store**: ChromaDB `PersistentClient` with `get_or_create_collection` persists to `data/chromadb/` and reloads automatically on restart (`rag/vectordb.py`).
- **Chat**: if any files are indexed, queries go through `index.as_query_engine()` for grounded answers with cited source chunks. With no files indexed, the selected LLM answers directly (`app.py`, `rag/retriever.py`).
- **Models**: `models/llm_factory.py` exposes `get_llm(provider, model_name, api_key)` returning a LlamaIndex `LLM`, so the rest of the app never branches on provider.

## Notes

- Embeddings default to a local HuggingFace model (`BAAI/bge-small-en-v1.5`) when no OpenAI/OpenRouter key is supplied, so the knowledge-base mode works even without an embeddings API key.
- Supported upload types: pdf, docx, xlsx, xls, csv, txt, md, html, pptx (anything `DocumentConverter` supports).
