"""ChromaDB persistence layer using LlamaIndex's official Chroma integration.

Follows the documented pattern from llama-index-vector-stores-chroma:
chromadb.PersistentClient -> get_or_create_collection -> ChromaVectorStore ->
StorageContext.from_defaults(vector_store=...).
"""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb
from llama_index.core import StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore

logger = logging.getLogger(__name__)

DEFAULT_PERSIST_DIR = "data/chromadb"
DEFAULT_COLLECTION_NAME = "rag_documents"


def get_chroma_collection(
    persist_dir: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    """Return a persistent Chroma collection, creating it on first run.

    Using PersistentClient (rather than the in-memory Client) is what makes
    the knowledge base survive app restarts; get_or_create_collection is what
    makes existing collections reload automatically.
    """
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(collection_name)
    logger.info(
        "Loaded Chroma collection '%s' with %d existing vectors.",
        collection_name,
        collection.count(),
    )
    return collection


def get_storage_context(
    persist_dir: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> StorageContext:
    """Build a LlamaIndex StorageContext backed by the persistent Chroma collection."""
    collection = get_chroma_collection(persist_dir, collection_name)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    return StorageContext.from_defaults(vector_store=vector_store)


def get_collection_stats(
    persist_dir: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> dict:
    collection = get_chroma_collection(persist_dir, collection_name)
    return {"collection_size": collection.count()}
