"""Utilities for generating stable file fingerprints used in duplicate detection."""

from __future__ import annotations

import hashlib
from pathlib import Path


def compute_file_hash(file_path: str | Path, chunk_size: int = 8192) -> str:
    """Compute a SHA256 hash of a file's contents.

    Args:
        file_path: Path to the file on disk.
        chunk_size: Number of bytes read per iteration (keeps memory flat for large files).

    Returns:
        Hex digest string uniquely identifying the file's contents.
    """
    sha256 = hashlib.sha256()
    path = Path(file_path)
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_bytes_hash(data: bytes) -> str:
    """Compute a SHA256 hash directly from in-memory bytes.

    Useful for Streamlit's UploadedFile objects before they are written to disk.
    """
    return hashlib.sha256(data).hexdigest()
