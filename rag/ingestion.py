"""RAG ingestion using LlamaIndex's official IngestionPipeline.

Per LlamaIndex docs, IngestionPipeline(transformations=[...], vector_store=...)
is the recommended way to chunk, embed, and persist documents in one step,
rather than manually splitting text and calling the embedding model yourself.

MarkdownNodeParser is used because rag/parser.py emits Docling's markdown
export — this node parser is LlamaIndex's documented splitter for markdown
structure (headings, tables, lists) rather than a flat character splitter.
"""

from __future__ import annotations

import logging

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser

logger = logging.getLogger(__name__)


def ingest_documents(
    documents: list[Document],
    storage_context: StorageContext,
    embed_model: BaseEmbedding,
) -> int:
    """Run documents through the ingestion pipeline and persist nodes to Chroma.

    Args:
        documents: Parsed LlamaIndex Documents (one per uploaded file).
        storage_context: StorageContext wrapping the Chroma vector store.
        embed_model: Embedding model instance to use for this run.

    Returns:
        Number of nodes (chunks) produced and inserted.
    """
    pipeline = IngestionPipeline(
        transformations=[
            MarkdownNodeParser(),
            embed_model,
        ],
        vector_store=storage_context.vector_store,
    )
    nodes = pipeline.run(documents=documents)
    logger.info("Ingested %d nodes into the vector store.", len(nodes))
    return len(nodes)


def load_index(
    storage_context: StorageContext,
    embed_model: BaseEmbedding,
) -> VectorStoreIndex:
    """Load a VectorStoreIndex view over the existing (persisted) Chroma collection.

    This is the documented way to re-attach an index to data that was already
    embedded and stored in a previous session — no re-ingestion needed.
    """
    return VectorStoreIndex.from_vector_store(
        vector_store=storage_context.vector_store,
        embed_model=embed_model,
    )
