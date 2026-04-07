"""
MÓDULO 2 — BUSCA SEMÂNTICA vs BUSCA POR PALAVRAS-CHAVE
=======================================================
Demonstra por que embeddings são superiores à busca por keyword:
- Keyword: só funciona se as palavras EXATAS estão no documento
- Semântica: funciona quando o SIGNIFICADO é similar

Execute: python 02_semantic_similarity/semantic_similarity.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from data.knowledge_base import get_texts, get_documents

print("=" * 60)
print("   MÓDULO 2 — BUSCA SEMÂNTICA vs KEYWORD")
print("=" * 60)

model = SentenceTransformer("all-MiniLM-L6-v2")
documents = get_documents()
texts = get_texts()

# ─────────────────────────────────────────────────────────────
# HELPER: Similaridade Cosseno
# ─────────────────────────────────────────────────────────────
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ─────────────────────────────────────────────────────────────
# 1. BUSCA POR PALAVRA-CHAVE (modo ingênuo)
# ─────────────────────────────────────────────────────────────
def keyword_search(query: str, texts: list, top_k: int = 3):
    query_words = set(query.lower().split())
    scores = []
    for text in texts:
        text_words = set(text.lower().split())
        # Número de palavras em comum (Jaccard simples)
        score = len(query_words & text_words) / len(query_words | text_words)
        scores.append(score)
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [(i, s) for i, s in ranked[:top_k]]


# ─────────────────────────────────────────────────────────────
# 2. BUSCA SEMÂNTICA (embeddings + cosine)
# ─────────────────────────────────────────────────────────────
print("\n[1] Indexando base de documentos...")
doc_embeddings = model.encode(texts)
print(f"    {len(texts)} documentos indexados.\n")


def semantic_search(query: str, top_k: int = 3):
    query_emb = model.encode([query])[0]
    scores = [cosine_sim(query_emb, de) for de in doc_embeddings]
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [(i, s) for i, s in ranked[:top_k]]


# ─────────────────────────────────────────────────────────────
# 3. COMPARAÇÃO: mesmas queries, dois métodos
# ─────────────────────────────────────────────────────────────
queries_teste = [
    {
        "q": "linguagem compilada e veloz para sistemas",
        "nota": "Rust e Go não usam exatamente essas palavras — keyword falha",
    },
    {
        "q": "linguagem para apps de celular iOS",
        "nota": "Documento menciona 'iOS' apenas no contexto de Swift/Apple",
    },
    {
        "q": "código que roda sem um garbage collector",
        "nota": "Nenhum doc usa 'garbage collector' literalmente — só Rust corresponde",
    },
]

for query_info in queries_teste:
    query = query_info["q"]
    print(f"\n{'─' * 60}")
    print(f"  QUERY: \"{query}\"")
    print(f"  Nota:   {query_info['nota']}")
    print(f"{'─' * 60}")

    kw_results = keyword_search(query, texts)
    sem_results = semantic_search(query)

    print(f"\n  KEYWORD SEARCH (correspondência de palavras):")
    for rank, (idx, score) in enumerate(kw_results, 1):
        trunc = texts[idx][:70] + "..." if len(texts[idx]) > 70 else texts[idx]
        print(f"  {rank}. [{score:.3f}] {trunc}")

    print(f"\n  SEMANTIC SEARCH (significado / embeddings):")
    for rank, (idx, score) in enumerate(sem_results, 1):
        trunc = texts[idx][:70] + "..." if len(texts[idx]) > 70 else texts[idx]
        print(f"  {rank}. [{score:.3f}] {trunc}")


# ─────────────────────────────────────────────────────────────
# 4. MAPA DE CALOR DE SIMILARIDADE
# ─────────────────────────────────────────────────────────────
print("\n\n[2] Gerando mapa de calor de similaridade entre 8 documentos...")

# Selecionar 8 documentos representativos
sel_ids = [0, 2, 4, 6, 8, 11, 13, 14]  # Python, Rust, JS, Go, Java, TS, Kotlin, Swift
sel_texts = [texts[i] for i in sel_ids]
sel_labels = [documents[i]["metadata"]["language"] for i in sel_ids]
sel_embeddings = doc_embeddings[sel_ids]

sim_matrix = np.zeros((len(sel_ids), len(sel_ids)))
for i in range(len(sel_ids)):
    for j in range(len(sel_ids)):
        sim_matrix[i][j] = cosine_sim(sel_embeddings[i], sel_embeddings[j])

fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(sim_matrix, cmap="YlOrRd", vmin=0, vmax=1)
plt.colorbar(im, ax=ax, label="Similaridade Cosseno")

ax.set_xticks(range(len(sel_labels)))
ax.set_yticks(range(len(sel_labels)))
ax.set_xticklabels(sel_labels, rotation=45, ha="right")
ax.set_yticklabels(sel_labels)

for i in range(len(sel_labels)):
    for j in range(len(sel_labels)):
        ax.text(j, i, f"{sim_matrix[i, j]:.2f}", ha="center", va="center",
                color="black" if sim_matrix[i, j] > 0.4 else "gray", fontsize=9)

ax.set_title("Mapa de Calor: Similaridade entre Documentos de Linguagens")
plt.tight_layout()

output_path = os.path.join(os.path.dirname(__file__), "similarity_heatmap.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"    Mapa de calor salvo em: {output_path}")

print("\n" + "=" * 60)
print("  INSIGHT PRINCIPAL:")
print("  Busca semântica encontra documentos relevantes mesmo quando")
print("  a query usa vocabulário completamente diferente dos docs.")
print("=" * 60)
