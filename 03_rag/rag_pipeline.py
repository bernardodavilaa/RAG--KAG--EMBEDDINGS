"""
MÓDULO 3 — PIPELINE RAG (Retrieval-Augmented Generation)
=========================================================
RAG = Recuperação + Geração

Arquitetura:
  [Documentos] → [Embed & Indexar] → ChromaDB (vetor store)
                                           ↓
  [Query] → [Embed Query] → [Buscar Top-K Docs] → [Gerar Resposta]

Esta classe é o motor reutilizado pelo rag_demo.py e pela comparação.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False


class RAGPipeline:
    """
    Pipeline RAG completo.
    - Usa ChromaDB como vetor store (in-memory, sem arquivos)
    - Usa sentence-transformers para embeddings locais
    - Geração baseada em template (sem API LLM — propositalmente)
      para tornar o mecanismo de recuperação transparente
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = []

        if CHROMA_AVAILABLE:
            # Tenta criar cliente efêmero (in-memory)
            try:
                self.client = chromadb.EphemeralClient()
            except AttributeError:
                self.client = chromadb.Client()
            self.collection = self.client.create_collection(
                name="rag_docs",
                metadata={"hnsw:space": "cosine"},
            )
            self._use_chroma = True
        else:
            self._use_chroma = False

    # ─────────────────────────────────────────────────────────
    # FASE 1: INDEXAÇÃO
    # ─────────────────────────────────────────────────────────
    def index_documents(self, documents: list):
        """
        Recebe lista de dicts com chaves: id, text, metadata
        Gera embeddings e armazena no vetor store.
        """
        self.documents = documents
        texts = [doc["text"] for doc in documents]
        ids = [doc["id"] for doc in documents]

        print(f"  Gerando embeddings para {len(texts)} documentos...")
        embs = self.model.encode(texts, show_progress_bar=False)
        self.embeddings = np.array(embs)

        if self._use_chroma:
            self.collection.add(
                documents=texts,
                embeddings=embs.tolist(),
                ids=ids,
                metadatas=[doc.get("metadata", {}) for doc in documents],
            )
            print(f"  {len(texts)} documentos indexados no ChromaDB (in-memory).")
        else:
            print(f"  {len(texts)} documentos indexados (numpy fallback).")

    # ─────────────────────────────────────────────────────────
    # FASE 2: RECUPERAÇÃO
    # ─────────────────────────────────────────────────────────
    def retrieve(self, query: str, top_k: int = 3) -> list:
        """
        Retorna os top_k documentos mais relevantes para a query.
        Cada item: {"text": ..., "score": ..., "metadata": ...}
        """
        query_emb = self.model.encode([query])[0]

        if self._use_chroma:
            results = self.collection.query(
                query_embeddings=[query_emb.tolist()],
                n_results=min(top_k, len(self.documents)),
            )
            retrieved = []
            for i in range(len(results["documents"][0])):
                doc_text = results["documents"][0][i]
                # ChromaDB com cosine retorna distância (0=idêntico) — converter para similaridade
                raw = results["distances"][0][i]
                score = 1 - raw if raw <= 1 else 1 / (1 + raw)
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                retrieved.append({"text": doc_text, "score": score, "metadata": meta})
        else:
            # Fallback numpy
            def cosine_sim(a, b):
                return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

            scores = [cosine_sim(query_emb, e) for e in self.embeddings]
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
            retrieved = [
                {
                    "text": self.documents[i]["text"],
                    "score": s,
                    "metadata": self.documents[i].get("metadata", {}),
                }
                for i, s in ranked
            ]

        return retrieved

    # ─────────────────────────────────────────────────────────
    # FASE 3: GERAÇÃO (template-based — sem LLM)
    # ─────────────────────────────────────────────────────────
    def generate_answer(self, query: str, context_docs: list) -> str:
        """
        Geração baseada em template — INTENCIONAL para demonstração.

        Em produção, o contexto seria passado a um LLM (GPT, Claude, etc.).
        Aqui mostramos EXPLICITAMENTE o que o RAG recuperou, deixando claro
        que a qualidade da resposta depende da qualidade da recuperação.
        """
        if not context_docs:
            return "Nenhum documento relevante encontrado para responder esta pergunta."

        # Extrair sentenças relevantes dos documentos recuperados
        contexto = "\n".join(
            f"  [{i+1}] (score {doc['score']:.3f}) {doc['text']}"
            for i, doc in enumerate(context_docs)
        )

        resposta = (
            f"Com base nos documentos recuperados:\n"
            f"{contexto}\n\n"
            f"Resposta sintetizada: "
        )

        # Síntese simples: pegar as frases mais relevantes
        todas_frases = []
        for doc in context_docs:
            for frase in doc["text"].split("."):
                frase = frase.strip()
                if frase and len(frase) > 20:
                    todas_frases.append(frase)

        # Selecionar as 2 frases mais relevantes por similaridade com a query
        if todas_frases:
            frase_embs = self.model.encode(todas_frases)
            query_emb = self.model.encode([query])[0]
            scores_frases = [
                float(np.dot(query_emb, fe) / (np.linalg.norm(query_emb) * np.linalg.norm(fe)))
                for fe in frase_embs
            ]
            ranked_frases = sorted(zip(scores_frases, todas_frases), reverse=True)
            top_frases = [f for _, f in ranked_frases[:2]]
            resposta += " ".join(top_frases) + "."
        else:
            resposta += context_docs[0]["text"]

        return resposta

    # ─────────────────────────────────────────────────────────
    # PIPELINE COMPLETO
    # ─────────────────────────────────────────────────────────
    def query(self, question: str, top_k: int = 3) -> dict:
        """Executa o pipeline completo: recuperar → gerar → retornar."""
        retrieved = self.retrieve(question, top_k=top_k)
        answer = self.generate_answer(question, retrieved)
        return {
            "question": question,
            "retrieved_docs": retrieved,
            "answer": answer,
        }
