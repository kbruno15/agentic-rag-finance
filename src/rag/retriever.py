from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    VECTORSTORE_DIR,
    METADATA_PATH,
    EMBEDDING_MODEL_NAME,
    TOP_K,
)


class Retriever:
    def __init__(
        self,
        index_path: Path | None = None,
        metadata_path: Path | None = None,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.index_path = index_path or (VECTORSTORE_DIR / "index.faiss")
        self.metadata_path = metadata_path or METADATA_PATH

        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")

        self.index = faiss.read_index(str(self.index_path))
        self.model = SentenceTransformer(embedding_model_name)

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata: List[Dict] = json.load(f)

    def search(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k)

        results: List[Dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue

            item = self.metadata[idx].copy()
            item["score"] = float(score)
            results.append(item)

        return results


if __name__ == "__main__":
    retriever = Retriever()
    query = "How can I reduce monthly expenses?"
    results = retriever.search(query)

    print(f"\nQuery: {query}\n")
    for i, r in enumerate(results, start=1):
        print(f"[{i}] score={r['score']:.4f} source={r['source']} chunk_id={r['chunk_id']}")
        print(r["text"][:250], "\n")