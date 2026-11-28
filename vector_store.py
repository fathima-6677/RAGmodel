"""
Embedding generation and FAISS vector store management.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

# Cache the model at module level so it loads only once per session.
_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


class VectorStore:
    """Wraps a FAISS flat index with the original chunk metadata."""

    def __init__(self):
        self.index: faiss.IndexFlatL2 | None = None
        self.chunks: list[dict] = []
        self.dimension: int = 0

    def build(self, chunks: list[dict]) -> None:
        """Embed all chunks and populate the FAISS index."""
        model = get_model()
        texts = [c["text"] for c in chunks]
        embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        embeddings = embeddings.astype(np.float32)

        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings)
        self.chunks = chunks

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Return the top_k most relevant chunks for a query.

        Each result dict contains the original chunk fields plus a "score".
        """
        if self.index is None or len(self.chunks) == 0:
            return []

        model = get_model()
        query_embedding = model.encode([query], convert_to_numpy=True).astype(np.float32)

        k = min(top_k, len(self.chunks))
        distances, indices = self.index.search(query_embedding, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(dist)
            results.append(chunk)

        return results

    @property
    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0
