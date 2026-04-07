"""
MÓDULO 3B — DEMO DO PIPELINE RAG
==================================
Executa o pipeline RAG completo sobre a base de conhecimento
e torna CADA ETAPA visível para fins didáticos.

Execute: python 03_rag/rag_demo.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data.knowledge_base import get_documents, get_demo_queries
from rag_pipeline import RAGPipeline

print("=" * 60)
print("   MÓDULO 3 — RAG: RECUPERAÇÃO + GERAÇÃO")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# 1. CONSTRUIR O ÍNDICE
# ─────────────────────────────────────────────────────────────
print("\n[PASSO 1] Indexando documentos no vetor store...")
rag = RAGPipeline()
documents = get_documents()
rag.index_documents(documents)

# ─────────────────────────────────────────────────────────────
# 2. EXECUTAR QUERIES E MOSTRAR CADA ETAPA
# ─────────────────────────────────────────────────────────────
queries = get_demo_queries()

print("\n" + "=" * 60)
print("  [PASSO 2] Executando queries — pipeline visível")
print("=" * 60)

for q_info in queries:
    question = q_info["question"]

    print(f"\n{'━' * 60}")
    print(f"  PERGUNTA: {question}")
    print(f"  Tipo: {q_info['tipo']}  |  {q_info['nota']}")
    print(f"{'━' * 60}")

    # ETAPA A: Recuperação
    retrieved = rag.retrieve(question, top_k=3)

    print(f"\n  [RECUPERAÇÃO] Top 3 documentos mais relevantes:")
    for rank, doc in enumerate(retrieved, 1):
        bar = "█" * int(doc["score"] * 20)
        lang = doc["metadata"].get("language", "?")
        trunc = doc["text"][:75] + "..." if len(doc["text"]) > 75 else doc["text"]
        print(f"  {rank}. [{lang:12s}] {doc['score']:.3f} {bar}")
        print(f"         {trunc}")

    # ETAPA B: Geração
    answer = rag.generate_answer(question, retrieved)
    print(f"\n  [GERAÇÃO] Resposta sintetizada:")
    # Mostrar apenas a parte após "Resposta sintetizada:"
    if "Resposta sintetizada:" in answer:
        sintese = answer.split("Resposta sintetizada:")[-1].strip()
        print(f"  → {sintese}")
    else:
        print(f"  → {answer}")

# ─────────────────────────────────────────────────────────────
# 3. CASO DE FALHA: QUERY FORA DO DOMÍNIO
# ─────────────────────────────────────────────────────────────
print("\n\n" + "=" * 60)
print("  [PASSO 3] CASO DE FALHA — Query fora do domínio")
print("=" * 60)

query_fora = "Como preparar uma receita de macarrão italiano?"
retrieved_fora = rag.retrieve(query_fora, top_k=3)

print(f"\n  PERGUNTA: \"{query_fora}\"")
print(f"\n  [RECUPERAÇÃO] O RAG recupera o que tem — mesmo sem relação:")
for rank, doc in enumerate(retrieved_fora, 1):
    lang = doc["metadata"].get("language", "?")
    trunc = doc["text"][:70] + "..." if len(doc["text"]) > 70 else doc["text"]
    print(f"  {rank}. [{lang:12s}] score={doc['score']:.3f} | {trunc}")

print(f"\n  ⚠  LIMITAÇÃO DO RAG: sem documentos relevantes,")
print(f"     a resposta gerada será imprecisa ou incoerente.")
print(f"     Um LLM real poderia 'alucinar' uma resposta plausível mas errada.")

# ─────────────────────────────────────────────────────────────
# 4. VISUALIZAÇÃO: SCORES DE RECUPERAÇÃO
# ─────────────────────────────────────────────────────────────
print("\n[PASSO 4] Gerando gráfico de scores de recuperação...")

query_viz = "Qual linguagem é melhor para inteligência artificial?"
retrieved_viz = rag.retrieve(query_viz, top_k=8)

labels = [doc["metadata"].get("language", f"doc{i}") for i, doc in enumerate(retrieved_viz)]
scores = [doc["score"] for doc in retrieved_viz]

fig, ax = plt.subplots(figsize=(10, 5))
colors = ["#4CAF50" if s > 0.7 else "#FF9800" if s > 0.5 else "#F44336" for s in scores]
bars = ax.barh(labels[::-1], scores[::-1], color=colors[::-1], edgecolor="white", linewidth=0.5)

for bar, score in zip(bars, scores[::-1]):
    ax.text(score + 0.005, bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}", va="center", fontsize=9)

ax.set_xlim(0, 1.0)
ax.set_xlabel("Score de Similaridade Cosseno")
ax.set_title(f'RAG — Scores de Recuperação\nQuery: "{query_viz}"')
ax.axvline(x=0.7, color="green", linestyle="--", alpha=0.5, label="Alta relevância (>0.7)")
ax.axvline(x=0.5, color="orange", linestyle="--", alpha=0.5, label="Média relevância (>0.5)")
ax.legend(fontsize=8)
plt.tight_layout()

output_path = os.path.join(os.path.dirname(__file__), "rag_retrieval_scores.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"  Gráfico salvo em: {output_path}")

print("\n" + "=" * 60)
print("  COMO RAG FUNCIONA:")
print("  1. INDEXAÇÃO: embed documentos → guardar vetores")
print("  2. QUERY:     embed pergunta → buscar vizinhos")
print("  3. GERAÇÃO:   montar resposta com contexto recuperado")
print("=" * 60)
