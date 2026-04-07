"""
RAG Engine — Retrieval-Augmented Generation
Chunking de texto + indexação no ChromaDB + recuperação semântica
"""

import re
import numpy as np
from sentence_transformers import SentenceTransformer


class RAGEngine:
    def __init__(self, model: SentenceTransformer):
        self.model = model
        self._collection = None
        self._client = None
        self._chunks: list[str] = []

    # ──────────────────────────────────────────────
    # INDEXAÇÃO
    # ──────────────────────────────────────────────
    def index_text(self, text: str, chunk_size: int = 3) -> int:
        """
        Divide o texto em chunks sobrepostos de sentences e indexa no ChromaDB.
        Retorna o número de chunks indexados.
        """
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        sentences = [s.strip() for s in sentences if len(s.strip()) > 25]

        if not sentences:
            return 0

        # Chunks sobrepostos (window sliding)
        step = max(1, chunk_size - 1)
        chunks = []
        for i in range(0, len(sentences), step):
            chunk = " ".join(sentences[i : i + chunk_size])
            if chunk.strip():
                chunks.append(chunk.strip())

        if not chunks:
            return 0

        self._chunks = chunks
        self._init_collection()

        embeddings = self.model.encode(chunks, show_progress_bar=False)
        self._collection.add(
            documents=chunks,
            embeddings=embeddings.tolist(),
            ids=[f"chunk_{i}" for i in range(len(chunks))],
        )
        return len(chunks)

    def _init_collection(self):
        import chromadb
        try:
            self._client = chromadb.EphemeralClient()
        except AttributeError:
            self._client = chromadb.Client()

        try:
            self._client.delete_collection("rag_chunks")
        except Exception:
            pass

        self._collection = self._client.create_collection(
            name="rag_chunks",
            metadata={"hnsw:space": "cosine"},
        )

    # ──────────────────────────────────────────────
    # RECUPERAÇÃO
    # ──────────────────────────────────────────────
    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Retorna os top_k chunks mais relevantes para a query.
        Cada item: {"text": str, "score": float}
        """
        if not self._collection or not self._chunks:
            return []

        q_emb = self.model.encode([query])[0]
        results = self._collection.query(
            query_embeddings=[q_emb.tolist()],
            n_results=min(top_k, len(self._chunks)),
        )

        retrieved = []
        for i, doc in enumerate(results["documents"][0]):
            raw = results["distances"][0][i]
            score = 1 - raw if raw <= 1 else 1 / (1 + raw)
            retrieved.append({"text": doc, "score": float(score)})

        return retrieved

    # ──────────────────────────────────────────────
    # ESTADO
    # ──────────────────────────────────────────────
    def is_indexed(self) -> bool:
        return bool(self._chunks)

    def chunk_count(self) -> int:
        return len(self._chunks)
