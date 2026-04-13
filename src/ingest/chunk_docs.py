from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List

from src.config import CHUNK_SIZE, CHUNK_OVERLAP


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str


def normalize_text(text: str) -> str:
    # Keep it simple: collapse excessive whitespace
    return " ".join(text.split())


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = normalize_text(text)
    chunks: List[str] = []

    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end == n:
            break

        # move start forward with overlap
        start = end - overlap

    return chunks


def make_chunks(source: str, text: str) -> List[Chunk]:
    raw_chunks = chunk_text(text)
    return [
        Chunk(
            chunk_id=f"{source}::chunk_{i:04d}",
            source=source,
            text=raw_chunks[i],
        )
        for i in range(len(raw_chunks))
    ]


def chunks_to_metadata(chunks: List[Chunk]) -> List[Dict]:
    return [asdict(c) for c in chunks]