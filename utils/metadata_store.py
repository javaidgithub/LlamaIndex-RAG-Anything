"""Persistent JSON-backed registry tracking which files have been indexed.

This is intentionally simple (a single JSON file) so it stays dependency-free
and easy to inspect/debug. For larger deployments this could be swapped for
SQLite without changing the public interface below.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()


@dataclass
class FileRecord:
    file_hash: str
    filename: str
    stored_path: str
    file_type: str
    num_chunks: int
    size_bytes: int
    indexed_at: str


class MetadataStore:
    """Manages the metadata.json registry of indexed files."""

    def __init__(self, metadata_path: str | Path = "data/metadata.json") -> None:
        self.metadata_path = Path(metadata_path)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.metadata_path.exists():
            self._write({"files": {}})

    def _read(self) -> dict:
        try:
            with self.metadata_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as exc:
            logger.warning("Metadata file unreadable (%s); reinitializing.", exc)
            return {"files": {}}

    def _write(self, data: dict) -> None:
        with self.metadata_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def is_duplicate(self, file_hash: str) -> bool:
        with _LOCK:
            data = self._read()
            return file_hash in data["files"]

    def get_record(self, file_hash: str) -> Optional[FileRecord]:
        with _LOCK:
            data = self._read()
            record = data["files"].get(file_hash)
            return FileRecord(**record) if record else None

    def add_record(self, record: FileRecord) -> None:
        with _LOCK:
            data = self._read()
            data["files"][record.file_hash] = asdict(record)
            self._write(data)

    def all_records(self) -> list[FileRecord]:
        with _LOCK:
            data = self._read()
            return [FileRecord(**r) for r in data["files"].values()]

    def stats(self) -> dict:
        records = self.all_records()
        return {
            "total_files": len(records),
            "total_chunks": sum(r.num_chunks for r in records),
        }
