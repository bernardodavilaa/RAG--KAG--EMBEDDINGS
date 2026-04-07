"""
Página 1 — Comparação RAG vs KAG
Cole um texto, faça uma pergunta, compare as respostas lado a lado.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from sentence_transformers import SentenceTransformer

from core.llm_client import LLMClient
from core.rag_engine import RAGEngine
from core.kag_engine import KAGEngine

# ── Configuração da página ─────────────────────────────────────
st.set_page_config(
    page_title="RAG vs KAG",
    page_icon="🔁",
    layout="wide",
)

SAMPLE_TEXT = """A inteligência artificial generativa transformou rapidamente diversas indústrias.
Os modelos de linguagem de grande escala, como o GPT-4 e o Claude, são capazes de gerar textos coerentes,
responder perguntas complexas e auxiliar em tarefas criativas.

O treinamento desses modelos requer enormes quantidades de dados e poder computacional.
A OpenAI foi fundada em 2015 por Sam Altman, Elon Musk e outros investidores de tecnologia.
A Anthropic foi fundada em 2021 por Dario Amodei e Daniela Amodei, ex-funcionários da OpenAI.

O modelo Claude foi desenvolvido pela Anthropic com foco em segurança e alinhamento de IA.
O GPT-4 foi desenvolvido pela OpenAI e lançado em março de 2023.
O Gemini é o modelo de IA da Google, lançado em dezembro de 2023.

RAG (Retrieval-Augmented Generation) é uma técnica que combina recuperação de documentos com geração de texto.
KAG (Knowledge-Augmented Generation) utiliza grafos de conhecimento estruturados para enriquecer as respostas.
Embeddings são representações vetoriais de textos que capturam seu significado semântico.

A técnica de embeddings permite comparar a similaridade entre textos de forma eficiente.
Sistemas RAG indexam documentos em bancos de dados vetoriais como ChromaDB, Pinecone ou Weaviate.
Grafos de conhecimento representam fatos como triplas sujeito-predicado-objeto.
"""

# ── Carregamento do modelo (cache compartilhado) ───────────────
@st.cache_resource(show_spinner="Carregando modelo de embeddings...")
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuração")

    api_key = st.text_input(
        "Chave API Anthropic",
        type="password",
        placeholder="sk-ant-...",
        help="Necessária para geração de respostas e extração do grafo KAG.",
    )

    model_name = st.selectbox(
        "Modelo LLM",
        ["claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-5"],
        index=0,
    )

    st.divider()

    top_k = st.slider("Trechos RAG recuperados (top-k)", 1, 6, 3)
    chunk_size = st.slider("Sentenças por chunk (RAG)", 2, 6, 3)

    st.divider()

    # Status do LLM
    llm = LLMClient(api_key=api_key or None, model=model_name)
    if llm.is_available():
        st.success("✅ LLM conectado")
    else:
        st.warning("⚠️ Sem chave API\nRAG mostrará trechos sem resposta gerada.\nKAG requer chave para extrair o grafo.")

# ── Inicializar estado da sessão ───────────────────────────────
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "kag_engine" not in st.session_state:
    st.session_state.kag_engine = None
if "processed_hash" not in st.session_state:
    st.session_state.processed_hash = None
if "last_question" not in st.session_state:
    st.session_state.last_question = ""
if "last_results" not in st.session_state:
    st.session_state.last_results = None
if "highlight_triplets" not in st.session_state:
    st.session_state.highlight_triplets = []

# ── Título ─────────────────────────────────────────────────────
st.title("🔁 Comparação: RAG vs KAG")
st.caption("Cole um texto, processe-o e compare como cada técnica responde à mesma pergunta.")

# ══════════════════════════════════════════════════════════════
# SEÇÃO 1 — BASE DE CONHECIMENTO
# ══════════════════════════════════════════════════════════════
st.header("1️⃣  Base de Conhecimento")

text_input = st.text_area(
    "Cole aqui a transcrição do vídeo, artigo ou qualquer texto:",
    value=SAMPLE_TEXT,
    height=220,
    placeholder="Cole sua transcrição aqui...",
)

col_btn, col_status = st.columns([1, 3])
with col_btn:
    process_clicked = st.button("⚙️ Processar Texto", type="primary", use_container_width=True)

# Processar texto
if process_clicked and text_input.strip():
    text_hash = hash(text_input + str(chunk_size))

    with st.spinner("Processando..."):
        model = load_model()

        # RAG: chunking + embedding
        rag = RAGEngine(model)
        n_chunks = rag.index_text(text_input, chunk_size=chunk_size)
        st.session_state.rag_engine = rag

        # KAG: extração de triplas com LLM
        kag = KAGEngine()
        if llm.is_available():
            triplets = llm.extract_triplets(text_input)
            kag.build_from_triplets(triplets)
        st.session_state.kag_engine = kag
        st.session_state.processed_hash = text_hash
        st.session_state.last_results = None

    status_parts = [f"✅ **RAG:** {n_chunks} chunks indexados"]
    if llm.is_available() and kag.is_built():
        s = kag.stats()
        status_parts.append(f"✅ **KAG:** {s['nos']} entidades, {s['arestas']} relações")
    elif not llm.is_available():
        status_parts.append("⚠️ **KAG:** requer chave API")
    else:
        status_parts.append("⚠️ **KAG:** nenhuma tripla extraída")

    with col_status:
        st.success("  |  ".join(status_parts))

elif process_clicked:
    st.warning("Por favor, insira um texto antes de processar.")

# ══════════════════════════════════════════════════════════════
# SEÇÃO 2 — PERGUNTA E COMPARAÇÃO
# ══════════════════════════════════════════════════════════════
rag_ready = st.session_state.rag_engine is not None and st.session_state.rag_engine.is_indexed()
kag_ready = st.session_state.kag_engine is not None and st.session_state.kag_engine.is_built()

if not rag_ready:
    st.info("⬆️ Processe um texto acima para liberar a comparação.")
    st.stop()

st.divider()
st.header("2️⃣  Fazer uma Pergunta")

question = st.text_input(
    "Digite sua pergunta sobre o texto:",
    placeholder="Ex: Quem fundou a Anthropic?",
    value=st.session_state.last_question,
)

compare_clicked = st.button("🔍 Comparar Respostas", type="primary")

if compare_clicked and question.strip():
    st.session_state.last_question = question
    rag_engine: RAGEngine = st.session_state.rag_engine
    kag_engine: KAGEngine = st.session_state.kag_engine

    with st.spinner("Gerando respostas..."):
        results = {}

        # ── Sem contexto ──────────────────────────────
        results["no_ctx"] = llm.answer_no_context(question) if llm.is_available() else None

        # ── RAG ───────────────────────────────────────
        retrieved = rag_engine.retrieve(question, top_k=top_k)
        if llm.is_available():
            results["rag_answer"] = llm.answer_with_rag(question, retrieved)
        else:
            results["rag_answer"] = None
        results["rag_chunks"] = retrieved

        # ── KAG ───────────────────────────────────────
        if kag_ready:
            ctx_str, triplets = kag_engine.get_subgraph_context(question)
            st.session_state.highlight_triplets = triplets
            if llm.is_available():
                results["kag_answer"] = llm.answer_with_kag(question, triplets)
            else:
                results["kag_answer"] = None
            results["kag_triplets"] = triplets
            results["kag_ctx_str"] = ctx_str
        else:
            results["kag_answer"] = None
            results["kag_triplets"] = []

        st.session_state.last_results = results

elif compare_clicked:
    st.warning("Digite uma pergunta.")

# ══════════════════════════════════════════════════════════════
# SEÇÃO 3 — RESULTADOS
# ══════════════════════════════════════════════════════════════
if st.session_state.last_results:
    res = st.session_state.last_results
    st.divider()
    st.header("3️⃣  Resultados")
    st.markdown(f"**Pergunta:** _{st.session_state.last_question}_")

    col1, col2, col3 = st.columns(3)

    # ── Coluna: Sem contexto ──────────────────────────
    with col1:
        st.markdown("### 🤖 LLM sem contexto")
        st.caption("Responde apenas com o conhecimento interno do modelo")
        if res.get("no_ctx"):
            st.markdown(
                f'<div style="background:#1e2130;padding:16px;border-radius:8px;border-left:3px solid #888">{res["no_ctx"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("Configure a chave API para ver esta resposta.")

    # ── Coluna: RAG ───────────────────────────────────
    with col2:
        st.markdown("### 📚 RAG")
        st.caption("Recupera trechos relevantes e gera a resposta com esse contexto")
        if res.get("rag_answer"):
            st.markdown(
                f'<div style="background:#0d2137;padding:16px;border-radius:8px;border-left:3px solid #4C72B0">{res["rag_answer"]}</div>',
                unsafe_allow_html=True,
            )
        elif not llm.is_available():
            st.info("Configure a chave API para ver a resposta gerada.")

        with st.expander(f"📄 Trechos recuperados ({len(res['rag_chunks'])})"):
            for i, chunk in enumerate(res["rag_chunks"]):
                score_bar = "█" * int(chunk["score"] * 15)
                st.markdown(f"**#{i+1}** `score: {chunk['score']:.3f}` {score_bar}")
                st.markdown(f"> {chunk['text']}")
                st.divider()

    # ── Coluna: KAG ───────────────────────────────────
    with col3:
        st.markdown("### 🕸️ KAG")
        st.caption("Usa o grafo de conhecimento estruturado para responder")
        if not kag_ready:
            st.info("KAG requer chave API para extração do grafo.")
        elif res.get("kag_answer"):
            st.markdown(
                f'<div style="background:#0d2e1a;padding:16px;border-radius:8px;border-left:3px solid #55A868">{res["kag_answer"]}</div>',
                unsafe_allow_html=True,
            )
        elif not llm.is_available():
            st.info("Configure a chave API para ver a resposta gerada.")

        if kag_ready and res.get("kag_triplets"):
            with st.expander(f"🔗 Triplas usadas ({len(res['kag_triplets'])})"):
                for s, p, o in res["kag_triplets"][:20]:
                    st.markdown(f"`({s})` **{p}** `({o})`")

# ══════════════════════════════════════════════════════════════
# SEÇÃO 4 — GRAFO KAG
# ══════════════════════════════════════════════════════════════
if kag_ready:
    st.divider()
    st.header("4️⃣  Grafo de Conhecimento (KAG)")

    kag_engine: KAGEngine = st.session_state.kag_engine
    s = kag_engine.stats()
    st.caption(
        f"**{s['nos']} entidades** e **{s['arestas']} relações** extraídas do texto. "
        "Nós em vermelho = usados na última pergunta. Tamanho = grau de conexão."
    )

    highlight = st.session_state.get("highlight_triplets", [])
    fig = kag_engine.get_plotly_figure(highlight_triplets=highlight)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 Ver todas as triplas"):
        kag_engine2: KAGEngine = st.session_state.kag_engine
        cols = st.columns(2)
        edges = list(kag_engine2.graph.edges(data=True))
        half = len(edges) // 2
        for ci, chunk_edges in enumerate([edges[:half], edges[half:]]):
            with cols[ci]:
                for s, o, data in chunk_edges:
                    st.markdown(f"`({s})` **{data.get('predicate','?')}** `({o})`")
