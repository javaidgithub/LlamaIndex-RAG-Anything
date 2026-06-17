"""Document parsing via Docling.

Follows Docling's official recommended pipeline: DocumentConverter -> convert()
-> export_to_markdown(). Markdown export is Docling's documented approach for
preserving headings, tables, and lists in a structure-aware text format that
downstream chunkers (LlamaIndex's MarkdownNodeParser) understand natively.

We intentionally do not write a custom parser per format (e.g. a bespoke CSV
or XLSX reader) — Docling's DocumentConverter already dispatches by file
extension to its own format-specific backends.
"""

from __future__ import annotations

import logging
from pathlib import Path

from docling.document_converter import DocumentConverter
from llama_index.core import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".xls",
    ".csv",
    ".txt",
    ".md",
    ".html",
    ".pptx",
}

# Single shared converter instance; DocumentConverter is safe to reuse across calls.
_converter = DocumentConverter()


def parse_file_to_documents(file_path: str | Path, source_filename: str) -> list[Document]:
    """Parse a single file with Docling and wrap the result as a LlamaIndex Document.

    Args:
        file_path: Path to the file on disk (already saved from the upload).
        source_filename: Original filename, stored in metadata for citation/display.

    Returns:
        A list containing one LlamaIndex Document (Docling returns one logical
        document per file; chunking into nodes happens later in the ingestion
        pipeline, not here).
    """
    path = Path(file_path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{path.suffix}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    logger.info("Parsing '%s' with Docling.", source_filename)
    result = _converter.convert(str(path))

    # export_to_markdown is Docling's documented method for a structure-preserving
    # text representation (headings as #, tables as markdown tables, lists as
    # bullet/numbered lists).
    markdown_text = result.document.export_to_markdown()

    document = Document(
        text=markdown_text,
        metadata={
            "file_name": source_filename,
            "file_path": str(path),
            "source": "docling",
        },
    )
    return [document]
