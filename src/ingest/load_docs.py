from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List

from src.config import DATA_RAW_DIR


@dataclass
class RawDocument:
    source: str       # filename (or relative path)
    text: str


def load_text_file(path: Path) -> str:
    # utf-8 first, fallback to latin-1 for weird files
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def load_raw_documents(data_dir: Path = DATA_RAW_DIR) -> List[RawDocument]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Missing folder: {data_dir}. Create it and add .txt/.md files.")

    docs: List[RawDocument] = []
    for ext in ("*.txt", "*.md"):
        for fp in sorted(data_dir.rglob(ext)):
            text = load_text_file(fp).strip()
            if not text:
                continue
            docs.append(RawDocument(source=str(fp.relative_to(data_dir)), text=text))

    if not docs:
        raise ValueError(f"No .txt/.md documents found in {data_dir}")

    return docs


if __name__ == "__main__":
    docs = load_raw_documents()
    print(f"Loaded {len(docs)} document(s).")
    print("Example:", docs[0].source, f"({len(docs[0].text)} chars)")