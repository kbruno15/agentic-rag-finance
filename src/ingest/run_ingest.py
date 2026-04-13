from __future__ import annotations
import json
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import (
    DATA_PROCESSED_DIR,
    VECTORSTORE_DIR,
    METADATA_PATH,
    EMBEDDING_MODEL_NAME,
)
from src.ingest.load_docs import load_raw_documents
from src.ingest.chunk_docs import make_chunks, chunks_to_metadata, Chunk


def ensure_dirs() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    # cosine similarity via inner product on normalized vectors
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def main() -> None:
    ensure_dirs()

    # 1) Load docs
    docs = load_raw_documents()
    print(f"Loaded {len(docs)} raw document(s).")

    # 2) Chunk docs + metadata
    all_chunks: List[Chunk] = []
    for d in docs:
        all_chunks.extend(make_chunks(d.source, d.text))

    metadata = chunks_to_metadata(all_chunks)
    print(f"Created {len(all_chunks)} chunk(s).")

    # Save metadata (source + chunk_id + text)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved metadata: {METADATA_PATH}")

    # 3) Embeddings
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    texts = [c.text for c in all_chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # important for cosine similarity
    ).astype("float32")

    print(f"Embeddings shape: {embeddings.shape}")

    # 4) FAISS index
    index = build_faiss_index(embeddings)
    index_path = VECTORSTORE_DIR / "index.faiss"
    faiss.write_index(index, str(index_path))
    print(f"Saved FAISS index: {index_path}")

    # Optional: save embeddings for debugging (not required)
    emb_path = DATA_PROCESSED_DIR / "embeddings.npy"
    np.save(emb_path, embeddings)
    print(f"Saved embeddings (optional): {emb_path}")

    print("✅ Ingestion complete.")


if __name__ == "__main__":
    main()