"""Query/retrieval layer built strictly on LlamaIndex's standard query engine API.

index.as_query_engine(...) is the documented entry point that wires together
a VectorIndexRetriever and a ResponseSynthesizer — no custom retrieval class
is implemented here.
"""

from __future__ import annotations

import logging

from llama_index.core import VectorStoreIndex
from llama_index.core.base.response.schema import Response
from llama_index.core.llms import LLM

logger = logging.getLogger(__name__)


def build_query_engine(
    index: VectorStoreIndex,
    llm: LLM,
    similarity_top_k: int = 5,
):
    """Create a query engine bound to a specific LLM and top-k retrieval count."""
    return index.as_query_engine(
        llm=llm,
        similarity_top_k=similarity_top_k,
    )


def query_knowledge_base(query_engine, question: str) -> Response:
    """Run a grounded query against the knowledge base and return the Response object.

    The Response object's .source_nodes attribute carries retrieval provenance,
    which the UI layer uses to display which chunks/files were used.
    """
    logger.info("Querying knowledge base: %s", question)
    return query_engine.query(question)
