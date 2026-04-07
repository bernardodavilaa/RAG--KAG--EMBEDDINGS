"""
RAG, KAG & Embeddings — Plataforma de Demonstração
Página inicial
"""

import streamlit as st

st.set_page_config(
    page_title="RAG, KAG & Embeddings",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS personalizado ──────────────────────────────────────────
st.markdown(
    """
    <style>
    .card {
        background: #1e2130;
        border-radius: 12px;
        padding: 24px 28px;
        border: 1px solid #2e3150;
        height: 100%;
    }
    .card h3 { margin-top: 0; }
    .tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
    }
    .tag-blue  { background: #1a3a5c; color: #5aabff; }
    .tag-green { background: #1a3d2e; color: #4caf7d; }
    .tag-orange{ background: #3d2e1a; color: #ffaa5a; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Hero ──────────────────────────────────────────────────────
st.title("🧠 RAG, KAG & Embeddings")
st.markdown(
    "**Plataforma educacional interativa** para explorar e comparar três técnicas fundamentais de IA."
)
st.divider()

# ── Cards de navegação ─────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class="card">
            <h3>🔵 Embeddings</h3>
            <span class="tag tag-orange">Página 2</span>
            <p>Insira palavras ou frases e veja como elas são organizadas
            num espaço vetorial de alta dimensão.</p>
            <ul>
                <li>Mapa 2D interativo (PCA)</li>
                <li>Matriz de similaridade</li>
                <li>Vizinhos mais próximos</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="card">
            <h3>📚 RAG</h3>
            <span class="tag tag-blue">Página 1</span>
            <p>Cole uma transcrição ou qualquer texto. O RAG divide em trechos,
            indexa semanticamente e recupera os mais relevantes para responder.</p>
            <ul>
                <li>Chunking + embeddings</li>
                <li>Recuperação por similaridade</li>
                <li>Geração com contexto</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
        <div class="card">
            <h3>🕸️ KAG</h3>
            <span class="tag tag-green">Página 1</span>
            <p>O mesmo texto é transformado em um grafo de conhecimento com
            entidades e relações. As respostas são rastreáveis e estruturadas.</p>
            <ul>
                <li>Extração de triplas (LLM)</li>
                <li>Grafo interativo</li>
                <li>Raciocínio multi-hop</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# ── Tabela de comparação ───────────────────────────────────────
st.subheader("Quando usar cada técnica?")

comparison_data = {
    "Critério": [
        "Tipo de dado",
        "Precisão da resposta",
        "Explicabilidade",
        "Respostas longas/detalhadas",
        "Raciocínio multi-hop",
        "Risco de alucinação",
        "Custo de construção",
    ],
    "📚 RAG": [
        "Texto livre",
        "Média",
        "Média (mostra trechos)",
        "✅ Sim",
        "⚠️ Parcial",
        "🟡 Médio",
        "🟢 Baixo",
    ],
    "🕸️ KAG": [
        "Triplas estruturadas",
        "Alta",
        "Alta (grafo rastreável)",
        "❌ Limitado",
        "✅ Sim",
        "🟢 Baixo",
        "🔴 Alto",
    ],
    "🔵 Embedding Puro": [
        "Texto livre",
        "Baixa",
        "Baixa",
        "❌ Não",
        "❌ Não",
        "🔴 Alto",
        "🟢 Mínimo",
    ],
}

import pandas as pd
st.dataframe(
    pd.DataFrame(comparison_data).set_index("Critério"),
    use_container_width=True,
)

st.divider()

# ── Instruções rápidas ─────────────────────────────────────────
st.subheader("🚀 Como começar")

c1, c2 = st.columns(2)
with c1:
    st.info(
        "**Para comparar RAG vs KAG:**\n\n"
        "1. Acesse **Comparacao RAG vs KAG** na barra lateral\n"
        "2. Adicione sua chave da API Anthropic\n"
        "3. Cole uma transcrição de vídeo ou qualquer texto\n"
        "4. Clique em **Processar**\n"
        "5. Faça uma pergunta e compare as respostas"
    )
with c2:
    st.info(
        "**Para visualizar Embeddings:**\n\n"
        "1. Acesse **Visualizador de Embeddings** na barra lateral\n"
        "2. Digite palavras ou frases (uma por linha)\n"
        "3. Opcionalmente prefixe com `Categoria:` para colorir\n"
        "4. Clique em **Gerar Embeddings**\n"
        "5. Explore o mapa 2D, o heatmap e os vizinhos"
    )
