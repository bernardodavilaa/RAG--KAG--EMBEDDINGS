"""
Página 2 — Visualizador de Embeddings
Insira palavras/frases e veja como elas se organizam no espaço vetorial.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer

from core.embeddings_engine import EmbeddingsEngine

st.set_page_config(
    page_title="Visualizador de Embeddings",
    page_icon="🔵",
    layout="wide",
)

SAMPLE_INPUT = """Programação: Python é usado para machine learning
Programação: Rust garante segurança de memória
Programação: JavaScript roda no navegador
Programação: Go foi criado pelo Google
Programação: Java roda na JVM
Culinária: O bolo precisa de farinha e ovos
Culinária: Refogue a cebola no azeite
Culinária: Deixe a massa descansar por 30 minutos
Culinária: Tempere o frango com sal e limão
Esportes: O time marcou um gol no último minuto
Esportes: O atleta bateu o recorde mundial
Esportes: A maratona tem 42 quilômetros
Esportes: O tenista venceu o torneio"""

@st.cache_resource(show_spinner="Carregando modelo de embeddings...")
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Opções")
    st.markdown(
        """
        **Formato de entrada:**
        - Uma frase por linha
        - Para colorir por categoria, prefixe com `Categoria:`
          ex: `Esportes: O atleta correu rápido`
        - Sem prefixo → todos ficam na mesma cor
        """
    )
    st.divider()
    show_labels = st.checkbox("Mostrar labels no gráfico", value=True)
    top_k_nn = st.slider("Vizinhos mais próximos (k)", 1, 5, 3)

# ── Título ─────────────────────────────────────────────────────
st.title("🔵 Visualizador de Embeddings")
st.caption(
    "Cada frase é convertida em um vetor de 384 dimensões. "
    "Usamos PCA para comprimir para 2D e revelar como o modelo organiza o significado."
)

# ── Input ──────────────────────────────────────────────────────
st.header("1️⃣  Inserir Palavras / Frases")

text_area = st.text_area(
    "Uma frase por linha. Prefixe com `Categoria:` para colorir.",
    value=SAMPLE_INPUT,
    height=260,
)

col_btn, col_info = st.columns([1, 4])
with col_btn:
    generate = st.button("🔵 Gerar Embeddings", type="primary", use_container_width=True)

# ── Processamento ──────────────────────────────────────────────
if generate and text_area.strip():
    lines = [l.strip() for l in text_area.strip().splitlines() if l.strip()]
    if len(lines) < 2:
        st.warning("Insira pelo menos 2 frases.")
        st.stop()

    # Parsear categorias
    texts, labels = [], []
    for line in lines:
        if ":" in line:
            cat, _, txt = line.partition(":")
            texts.append(txt.strip())
            labels.append(cat.strip())
        else:
            texts.append(line)
            labels.append("Geral")

    with st.spinner(f"Gerando embeddings para {len(texts)} frases..."):
        model = load_model()
        engine = EmbeddingsEngine(model)
        embeddings = engine.encode(texts)
        coords, var1, var2 = engine.reduce_to_2d(embeddings)
        sim_matrix = engine.similarity_matrix(embeddings)
        neighbors = engine.nearest_neighbors(embeddings, texts, top_k=top_k_nn)

    st.session_state["emb_data"] = {
        "texts": texts,
        "labels": labels,
        "embeddings": embeddings,
        "coords": coords,
        "var1": var1,
        "var2": var2,
        "sim_matrix": sim_matrix,
        "neighbors": neighbors,
    }

elif generate:
    st.warning("Insira algum texto antes de gerar.")

# ── Resultados ─────────────────────────────────────────────────
if "emb_data" not in st.session_state:
    st.info("⬆️ Clique em **Gerar Embeddings** para ver a visualização.")
    st.stop()

d = st.session_state["emb_data"]
texts = d["texts"]
labels = d["labels"]
coords = d["coords"]
embeddings = d["embeddings"]
sim_matrix = d["sim_matrix"]
var1, var2 = d["var1"], d["var2"]
neighbors = d["neighbors"]

engine = EmbeddingsEngine(load_model())

st.divider()
st.header("2️⃣  Visualizações")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🗺️ Mapa 2D", "🌡️ Matriz de Similaridade", "🔗 Vizinhos Mais Próximos", "📊 Vetores Brutos"]
)

# ── Tab 1: Mapa 2D ─────────────────────────────────────────────
with tab1:
    st.subheader("Mapa 2D — PCA")
    st.caption(
        f"Reduzido de **384 dimensões** para 2D via PCA. "
        f"PC1 explica **{var1:.1f}%** da variância, PC2 explica **{var2:.1f}%**. "
        "Frases semanticamente similares ficam próximas **automaticamente**."
    )

    # Mostrar/ocultar labels temporariamente
    fig_labels = labels if show_labels else [""] * len(labels)

    fig_scatter = engine.scatter_figure(coords, texts, labels, var1, var2)
    if not show_labels:
        for trace in fig_scatter.data:
            trace.mode = "markers"

    st.plotly_chart(fig_scatter, use_container_width=True)

    st.info(
        "💡 **Insight:** Os clusters se formam *sem nenhum label* fornecido ao modelo. "
        "O modelo aprendeu a organizar o significado apenas com texto."
    )

# ── Tab 2: Heatmap ─────────────────────────────────────────────
with tab2:
    st.subheader("Matriz de Similaridade Cosseno")
    st.caption(
        "**1.0** = idênticas  |  **0.5** = relacionadas  |  **0.0** = sem relação. "
        "A diagonal é sempre 1.0 (cada frase é idêntica a si mesma)."
    )

    # Limitar a 20 itens para legibilidade
    max_items = 20
    if len(texts) > max_items:
        st.warning(f"Mostrando os primeiros {max_items} itens para legibilidade.")
        trunc_texts = texts[:max_items]
        trunc_sim = sim_matrix[:max_items, :max_items]
    else:
        trunc_texts = texts
        trunc_sim = sim_matrix

    short_labels = [t[:25] + "..." if len(t) > 25 else t for t in trunc_texts]
    fig_heat = engine.heatmap_figure(trunc_sim, short_labels)
    st.plotly_chart(fig_heat, use_container_width=True)

# ── Tab 3: Vizinhos ────────────────────────────────────────────
with tab3:
    st.subheader(f"Top-{top_k_nn} Vizinhos Mais Próximos")
    st.caption("Para cada frase, quais são as mais semanticamente próximas?")

    for item in neighbors:
        with st.expander(f"**{item['text'][:60]}{'...' if len(item['text']) > 60 else ''}**"):
            for rank, nb in enumerate(item["neighbors"], 1):
                score = nb["score"]
                color = "#55A868" if score > 0.7 else "#DD8452" if score > 0.4 else "#C44E52"
                bar_len = int(score * 20)
                bar = "█" * bar_len + "░" * (20 - bar_len)
                st.markdown(
                    f"**#{rank}** `{score:.3f}` "
                    f'<span style="color:{color};font-family:monospace">{bar}</span> '
                    f"_{nb['text']}_",
                    unsafe_allow_html=True,
                )

# ── Tab 4: Vetores brutos ──────────────────────────────────────
with tab4:
    st.subheader("Vetores Brutos (primeiras 12 dimensões)")
    st.caption(
        f"Cada frase é representada por um vetor de **{embeddings.shape[1]} dimensões** (float32). "
        "Mostramos as 12 primeiras para ilustrar."
    )

    import pandas as pd

    dim_labels = [f"dim_{i}" for i in range(12)]
    rows = []
    for i, text in enumerate(texts):
        row = {"Frase": text[:35] + ("..." if len(text) > 35 else "")}
        for j, d_val in enumerate(embeddings[i][:12]):
            row[f"d{j}"] = round(float(d_val), 4)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Frase")
    st.dataframe(df, use_container_width=True)

    st.metric("Dimensões totais por vetor", embeddings.shape[1])
    st.metric("Norma média dos vetores", f"{np.linalg.norm(embeddings, axis=1).mean():.4f}")
    st.info(
        "💡 O modelo normaliza os vetores (norma ≈ 1.0), o que torna a "
        "similaridade cosseno equivalente ao produto escalar."
    )
