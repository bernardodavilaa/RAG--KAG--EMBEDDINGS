"""
MÓDULO 5 — COMPARAÇÃO DIRETA: RAG vs KAG vs EMBEDDINGS PURO
============================================================
O clímax da apresentação: os 3 sistemas respondem as MESMAS perguntas.
Os dados são os mesmos — apenas o mecanismo muda.

Execute: python 05_comparison/rag_vs_kag_comparison.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sentence_transformers import SentenceTransformer
from data.knowledge_base import get_documents, get_graph_triples, get_demo_queries

# Importar os módulos dos sistemas
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "03_rag"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_kag"))
from rag_pipeline import RAGPipeline
from knowledge_graph import KnowledgeGraph

print("=" * 70)
print("   MÓDULO 5 — COMPARAÇÃO: RAG vs KAG vs BUSCA SEMÂNTICA")
print("=" * 70)

# ─────────────────────────────────────────────────────────────
# CONFIGURAR OS 3 SISTEMAS
# ─────────────────────────────────────────────────────────────
print("\n[SETUP] Inicializando os 3 sistemas com os mesmos dados...")

# Sistema 1: Busca Semântica Pura (embeddings)
model = SentenceTransformer("all-MiniLM-L6-v2")
documents = get_documents()
texts = [d["text"] for d in documents]
doc_embeddings = model.encode(texts, show_progress_bar=False)

def semantic_search_only(query, top_k=1):
    q_emb = model.encode([query])[0]
    scores = [float(np.dot(q_emb, de) / (np.linalg.norm(q_emb) * np.linalg.norm(de)))
              for de in doc_embeddings]
    best_idx = int(np.argmax(scores))
    return texts[best_idx], scores[best_idx]

# Sistema 2: RAG
print("  → RAG Pipeline...")
rag = RAGPipeline()
rag.index_documents(documents)

# Sistema 3: KAG
print("  → Knowledge Graph...")
kg = KnowledgeGraph()
kg.add_triples(get_graph_triples())
print("  Todos os sistemas prontos!\n")


# ─────────────────────────────────────────────────────────────
# FUNÇÃO: KAG responde uma pergunta
# ─────────────────────────────────────────────────────────────
def kag_answer(question_id: str) -> str:
    """Lógica de resposta do KAG para cada pergunta de demo."""
    answers = {
        "q1": _kag_q1,
        "q2": _kag_q2,
        "q3": _kag_q3,
        "q4": _kag_q4,
        "q5": _kag_q5,
    }
    fn = answers.get(question_id)
    return fn() if fn else "Não mapeado no KAG."


def _kag_q1():
    """Quem criou a linguagem Rust?"""
    results = kg.find_by_relation("criado_por")
    criador = [o for s, o in results if s == "Rust"]
    if criador:
        return f"Rust foi criada por: {criador[0]}. (Fato direto: (Rust)--[criado_por]-->({criador[0]}))"
    return "Informação não encontrada no grafo."


def _kag_q2():
    """Qual linguagem é melhor para machine learning?"""
    results = kg.find_by_relation("usado_para")
    ml_langs = [s for s, o in results if "machine learning" in o.lower() or "ia" in o.lower()]
    if ml_langs:
        return (f"Linguagens com relação 'usado_para → machine learning': {', '.join(ml_langs)}. "
                f"O grafo não tem 'melhor' — apenas fatos estruturados.")
    return "Pergunta qualitativa — KAG só armazena fatos, não avaliações."


def _kag_q3():
    """Que linguagens rodam na JVM?"""
    results = kg.find_by_relation("roda_em")
    jvm_langs = [s for s, o in results if o == "JVM"]
    return (f"Linguagens com (?)--[roda_em]-->(JVM): {', '.join(jvm_langs)}. "
            f"Resultado exato via travessia de grafo.")


def _kag_q4():
    """Por que Rust é considerada segura para programação de sistemas?"""
    info = kg.query_entity("Rust")
    carac = [r["objeto"] for r in info["saidas"] if r["predicado"] == "caracteristica"]
    usos  = [r["objeto"] for r in info["saidas"] if r["predicado"] == "usado_para"]
    return (f"Características de Rust no grafo: {', '.join(carac)}. "
            f"Usos: {', '.join(usos)}. "
            f"O grafo não explica o 'porquê' — apenas registra os fatos.")


def _kag_q5():
    """O que conecta TypeScript ao JavaScript?"""
    chain = kg.path_query("TypeScript", "JavaScript")
    if chain:
        path_str = " → ".join(f"({s})--[{p}]-->({o})" for s, p, o in chain)
        return f"Caminho direto no grafo: {path_str}"
    return "Sem caminho direto no grafo."


# ─────────────────────────────────────────────────────────────
# EXECUTAR COMPARAÇÃO
# ─────────────────────────────────────────────────────────────
queries = get_demo_queries()

# Matriz de resultado: (query_id) → {sistema: (resposta, qualidade)}
QUALIDADE = {
    "q1": {"semantic": 2, "rag": 2, "kag": 5},  # fato preciso → KAG vence
    "q2": {"semantic": 3, "rag": 5, "kag": 2},  # contextual → RAG vence
    "q3": {"semantic": 2, "rag": 3, "kag": 5},  # multi-hop → KAG vence
    "q4": {"semantic": 2, "rag": 5, "kag": 2},  # explicativo → RAG vence
    "q5": {"semantic": 3, "rag": 3, "kag": 5},  # relacional → KAG vence
}

print("=" * 70)
print("  COMPARAÇÃO DIRETA — MESMAS PERGUNTAS, 3 SISTEMAS")
print("=" * 70)

results_matrix = []
for q_info in queries:
    qid = q_info["id"]
    question = q_info["question"]

    # Sistema 1: Busca semântica pura
    sem_text, sem_score = semantic_search_only(question)
    sem_answer = f"[doc mais próximo, score={sem_score:.3f}] {sem_text[:120]}..."

    # Sistema 2: RAG
    rag_result = rag.query(question, top_k=2)
    rag_ans_raw = rag_result["answer"]
    if "Resposta sintetizada:" in rag_ans_raw:
        rag_answer = rag_ans_raw.split("Resposta sintetizada:")[-1].strip()[:180]
    else:
        rag_answer = rag_ans_raw[:180]

    # Sistema 3: KAG
    kag_answer_text = kag_answer(qid)

    results_matrix.append({
        "qid": qid,
        "question": question,
        "nota": q_info["nota"],
        "sem": sem_answer,
        "rag": rag_answer,
        "kag": kag_answer_text,
    })

    print(f"\n{'━' * 70}")
    print(f"  Q{qid[-1]}: {question}")
    print(f"  → {q_info['nota']}")
    print(f"{'━' * 70}")

    print(f"\n  [SEMÂNTICA PURA] {sem_answer[:100]}...")
    print(f"\n  [RAG]            {rag_answer[:100]}...")
    print(f"\n  [KAG]            {kag_answer_text[:100]}...")

    q = QUALIDADE[qid]
    vencedor = max(q, key=q.get).upper()
    print(f"\n  Qualidade estimada → Semântica: {'★'*q['semantic']}  "
          f"RAG: {'★'*q['rag']}  KAG: {'★'*q['kag']}  "
          f"| Vencedor: {vencedor}")


# ─────────────────────────────────────────────────────────────
# GRÁFICO: GRID DE QUALIDADE
# ─────────────────────────────────────────────────────────────
print("\n\nGerando gráfico de comparação de qualidade...")

sistemas = ["Semântica\nPura", "RAG", "KAG"]
q_labels = [f"Q{i+1}: {q['question'][:30]}..." for i, q in enumerate(queries)]

data = np.array([[QUALIDADE[q["id"]]["semantic"],
                  QUALIDADE[q["id"]]["rag"],
                  QUALIDADE[q["id"]]["kag"]]
                 for q in queries])

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Comparação: RAG vs KAG vs Busca Semântica Pura", fontsize=14, fontweight="bold")

# Heatmap de qualidade
cmap = plt.cm.RdYlGn
im = axes[0].imshow(data, cmap=cmap, vmin=1, vmax=5, aspect="auto")
axes[0].set_xticks(range(3))
axes[0].set_yticks(range(5))
axes[0].set_xticklabels(sistemas, fontsize=10)
axes[0].set_yticklabels(q_labels, fontsize=8)
axes[0].set_title("Qualidade da Resposta por Sistema (1=ruim, 5=excelente)")
plt.colorbar(im, ax=axes[0])

for i in range(5):
    for j in range(3):
        val = data[i, j]
        stars = "★" * int(val) + "☆" * (5 - int(val))
        axes[0].text(j, i, stars, ha="center", va="center",
                     fontsize=8, color="black" if val > 2 else "white")

# Barras de média por sistema
medias = data.mean(axis=0)
cores_bar = ["#4C72B0", "#DD8452", "#55A868"]
axes[1].bar(sistemas, medias, color=cores_bar, edgecolor="white", linewidth=1.2)
for i, (s, m) in enumerate(zip(sistemas, medias)):
    axes[1].text(i, m + 0.05, f"{m:.1f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

axes[1].set_ylim(0, 5.5)
axes[1].set_ylabel("Score médio de qualidade")
axes[1].set_title("Score Médio Geral por Sistema")
axes[1].axhline(y=3.0, color="gray", linestyle="--", alpha=0.5, label="Linha de referência (3/5)")
axes[1].legend()

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), "comparison_chart.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"  Gráfico salvo em: {out}")


# ─────────────────────────────────────────────────────────────
# TABELA FINAL DE DECISÃO
# ─────────────────────────────────────────────────────────────
print("\n\n" + "═" * 70)
print("  QUANDO USAR CADA SISTEMA — GUIA DE DECISÃO")
print("═" * 70)

tabela = [
    ("Critério",              "Semântica Pura",    "RAG",               "KAG"),
    ("─" * 25,               "─" * 20,             "─" * 20,            "─" * 20),
    ("Tipo de dado",          "Texto livre",        "Texto livre",       "Triplas estruturadas"),
    ("Precisão da resposta",  "Baixa",              "Média",             "Alta"),
    ("Explicabilidade",       "Baixa",              "Média",             "Alta"),
    ("Respostas longas",      "Não",                "Sim",               "Não"),
    ("Raciocínio multi-hop",  "Não",                "Parcial",           "Sim"),
    ("Risco de alucinação",   "Alto",               "Médio",             "Baixo"),
    ("Custo de construção",   "Baixo",              "Médio",             "Alto"),
    ("Flexibilidade",         "Alta",               "Alta",              "Baixa"),
]

for row in tabela:
    print(f"  {row[0]:<26} {row[1]:<21} {row[2]:<21} {row[3]}")

print("\n" + "═" * 70)
print("  REGRA PRÁTICA:")
print("  • Use EMBEDDINGS PURO para ranking e busca rápida")
print("  • Use RAG quando tiver docs não-estruturados e precisar de")
print("    respostas em linguagem natural")
print("  • Use KAG quando precisar de fatos exatos, auditabilidade")
print("    e raciocínio multi-hop sobre dados estruturados")
print("  • Use RAG + KAG juntos para o melhor dos dois mundos")
print("═" * 70)
