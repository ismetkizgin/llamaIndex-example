"""
Document loader — LlamaIndex Document objects are created here.

Each file under data/<category>/ is read and enriched with metadata:
source_file, category, created_at, page_number.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from llama_index.core import Document, SimpleDirectoryReader

from app.config import settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def ensure_data_directories(data_dir: Path | None = None) -> Path:
    """Create data/ and default category subfolders if missing."""
    root = data_dir or settings.data_dir
    root.mkdir(parents=True, exist_ok=True)
    for category in ("hr", "engineering", "finance"):
        (root / category).mkdir(exist_ok=True)
    return root


def _is_supported(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def _extract_page_number(metadata: dict) -> int | None:
    """Map reader-specific page fields to a unified page_number."""
    for key in ("page_number", "page_label", "page"):
        value = metadata.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            if isinstance(value, str) and value.isdigit():
                return int(value)
    return None


def _file_created_at(path: Path) -> str:
    mtime = path.stat().st_mtime
    return datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()


def discover_files(data_dir: Path) -> list[dict]:
    """Return metadata for every supported file under data/."""
    ensure_data_directories(data_dir)
    files: list[dict] = []

    for category_dir in sorted(data_dir.iterdir()):
        if not category_dir.is_dir() or category_dir.name.startswith("."):
            continue

        category = category_dir.name
        for file_path in sorted(category_dir.rglob("*")):
            if not _is_supported(file_path):
                continue
            files.append(
                {
                    "path": file_path,
                    "category": category,
                    "source_file": file_path.name,
                    "relative_path": str(file_path.relative_to(data_dir)),
                }
            )

    return files


def load_documents(data_dir: Path | None = None) -> list[Document]:
    """
    Load all documents from data/<category>/ folders.

    LlamaIndex Document objects are instantiated by SimpleDirectoryReader.
    Category and file metadata are attached before indexing.
    """
    root = ensure_data_directories(data_dir)
    discovered = discover_files(root)

    if not discovered:
        logger.warning("No supported documents found in %s", root)
        return []

    documents: list[Document] = []

    for item in discovered:
        file_path: Path = item["path"]
        category: str = item["category"]

        reader = SimpleDirectoryReader(input_files=[str(file_path)])
        loaded = reader.load_data()

        for doc in loaded:
            # LlamaIndex Document — raw loaded content lives here.
            doc.metadata["source_file"] = file_path.name
            doc.metadata["category"] = category
            doc.metadata["created_at"] = _file_created_at(file_path)
            doc.metadata["page_number"] = _extract_page_number(doc.metadata)
            doc.metadata["relative_path"] = item["relative_path"]
            documents.append(doc)

    logger.info("Loaded %d LlamaIndex Document(s) from %s", len(documents), root)
    return documents
