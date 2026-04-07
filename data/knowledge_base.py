"""
Base de Conhecimento Compartilhada
===================================
Todos os módulos (RAG, KAG, Embeddings) usam os mesmos dados para
que a comparação final seja justa e direta.
Domínio: Linguagens de Programação
"""

# ─────────────────────────────────────────────────────────────
# DOCUMENTOS (usados pelo RAG e pelos Embeddings)
# ─────────────────────────────────────────────────────────────
DOCUMENTS = [
    # Python
    {
        "id": "doc_01",
        "text": "Python é uma linguagem de programação de alto nível conhecida por sua sintaxe simples e legível. É amplamente usada em ciência de dados, machine learning e automação.",
        "metadata": {"language": "Python", "topic": "geral"},
    },
    {
        "id": "doc_02",
        "text": "Python possui um ecossistema rico de bibliotecas como NumPy, Pandas, TensorFlow e PyTorch, tornando-a a escolha número um para inteligência artificial.",
        "metadata": {"language": "Python", "topic": "IA"},
    },
    # Rust
    {
        "id": "doc_03",
        "text": "Rust é uma linguagem de programação de sistemas focada em segurança de memória e desempenho. Foi criada pela Mozilla Research e garante ausência de erros de ponteiro em tempo de compilação.",
        "metadata": {"language": "Rust", "topic": "sistemas"},
    },
    {
        "id": "doc_04",
        "text": "Rust usa o conceito de ownership e borrow checker para gerenciar memória sem coletor de lixo, resultando em programas extremamente rápidos e seguros.",
        "metadata": {"language": "Rust", "topic": "memória"},
    },
    # JavaScript
    {
        "id": "doc_05",
        "text": "JavaScript é a linguagem nativa dos navegadores web e permite criar interfaces interativas. Com Node.js, também é utilizada no backend de servidores.",
        "metadata": {"language": "JavaScript", "topic": "web"},
    },
    {
        "id": "doc_06",
        "text": "JavaScript é uma linguagem de tipagem dinâmica e suporta programação orientada a objetos, funcional e baseada em eventos. É a linguagem mais popular do mundo.",
        "metadata": {"language": "JavaScript", "topic": "paradigmas"},
    },
    # Go
    {
        "id": "doc_07",
        "text": "Go (Golang) foi criada pelo Google para sistemas distribuídos e microsserviços. Tem compilação rápida, concorrência nativa com goroutines e coleta de lixo eficiente.",
        "metadata": {"language": "Go", "topic": "sistemas"},
    },
    {
        "id": "doc_08",
        "text": "Go é fortemente tipada, compilada e conhecida pela simplicidade de sua sintaxe. É muito usada em infraestrutura de cloud como Docker e Kubernetes.",
        "metadata": {"language": "Go", "topic": "cloud"},
    },
    # Java
    {
        "id": "doc_09",
        "text": "Java é uma linguagem orientada a objetos que roda na JVM (Java Virtual Machine), permitindo que o mesmo código execute em diferentes sistemas operacionais.",
        "metadata": {"language": "Java", "topic": "portabilidade"},
    },
    {
        "id": "doc_10",
        "text": "Java é muito usada em aplicações empresariais, sistemas bancários e desenvolvimento Android. Possui tipagem estática e vasto suporte corporativo.",
        "metadata": {"language": "Java", "topic": "enterprise"},
    },
    # C++
    {
        "id": "doc_11",
        "text": "C++ é uma extensão do C que adiciona orientação a objetos. É usada em sistemas operacionais, jogos, motores gráficos e sistemas embarcados que exigem máximo desempenho.",
        "metadata": {"language": "C++", "topic": "sistemas"},
    },
    # TypeScript
    {
        "id": "doc_12",
        "text": "TypeScript é um superset tipado de JavaScript desenvolvido pela Microsoft. Adiciona tipagem estática opcional ao JavaScript, melhorando a manutenção em grandes projetos.",
        "metadata": {"language": "TypeScript", "topic": "web"},
    },
    # SQL
    {
        "id": "doc_13",
        "text": "SQL (Structured Query Language) é a linguagem padrão para consulta e manipulação de bancos de dados relacionais. É declarativa e não é considerada uma linguagem de programação geral.",
        "metadata": {"language": "SQL", "topic": "banco de dados"},
    },
    # Kotlin
    {
        "id": "doc_14",
        "text": "Kotlin é uma linguagem moderna que roda na JVM e é totalmente interoperável com Java. É a linguagem oficial do Google para desenvolvimento Android desde 2017.",
        "metadata": {"language": "Kotlin", "topic": "mobile"},
    },
    # Swift
    {
        "id": "doc_15",
        "text": "Swift é a linguagem da Apple para desenvolvimento de apps iOS e macOS. Foi projetada para ser segura, rápida e expressiva, substituindo o Objective-C.",
        "metadata": {"language": "Swift", "topic": "mobile"},
    },
]


# ─────────────────────────────────────────────────────────────
# TRIPLAS DO GRAFO DE CONHECIMENTO (usadas pelo KAG)
# Formato: (sujeito, predicado, objeto)
# ─────────────────────────────────────────────────────────────
GRAPH_TRIPLES = [
    # Criadores / Origem
    ("Python",     "criado_por",        "Guido van Rossum"),
    ("Rust",       "criado_por",        "Mozilla Research"),
    ("Go",         "criado_por",        "Google"),
    ("JavaScript", "criado_por",        "Brendan Eich"),
    ("TypeScript", "criado_por",        "Microsoft"),
    ("Java",       "criado_por",        "Sun Microsystems"),
    ("Kotlin",     "criado_por",        "JetBrains"),
    ("Swift",      "criado_por",        "Apple"),

    # Usado para
    ("Python",     "usado_para",        "machine learning"),
    ("Python",     "usado_para",        "automação"),
    ("Python",     "usado_para",        "ciência de dados"),
    ("Rust",       "usado_para",        "programação de sistemas"),
    ("Rust",       "usado_para",        "WebAssembly"),
    ("Go",         "usado_para",        "microsserviços"),
    ("Go",         "usado_para",        "infraestrutura cloud"),
    ("JavaScript", "usado_para",        "desenvolvimento web"),
    ("JavaScript", "usado_para",        "backend"),
    ("Java",       "usado_para",        "aplicações enterprise"),
    ("Java",       "usado_para",        "Android"),
    ("Kotlin",     "usado_para",        "Android"),
    ("Swift",      "usado_para",        "iOS"),
    ("C++",        "usado_para",        "jogos"),
    ("C++",        "usado_para",        "sistemas operacionais"),

    # Roda em / Plataforma
    ("JavaScript", "roda_em",           "navegadores"),
    ("JavaScript", "roda_em",           "Node.js"),
    ("Java",       "roda_em",           "JVM"),
    ("Kotlin",     "roda_em",           "JVM"),
    ("TypeScript", "compila_para",      "JavaScript"),

    # Características
    ("Rust",       "caracteristica",    "segurança de memória"),
    ("Go",         "caracteristica",    "concorrência nativa"),
    ("Python",     "caracteristica",    "sintaxe simples"),
    ("JavaScript", "caracteristica",    "tipagem dinâmica"),
    ("TypeScript", "caracteristica",    "tipagem estática"),
    ("Java",       "caracteristica",    "portabilidade"),

    # Influências / Relações
    ("TypeScript", "baseado_em",        "JavaScript"),
    ("Kotlin",     "interoperavel_com", "Java"),
    ("Go",         "inspirado_em",      "C"),
    ("Rust",       "inspirado_em",      "C++"),
    ("Swift",      "substitui",         "Objective-C"),

    # Ferramentas / Ecossistema
    ("Python",     "usa_biblioteca",    "NumPy"),
    ("Python",     "usa_biblioteca",    "TensorFlow"),
    ("Python",     "usa_biblioteca",    "PyTorch"),
    ("Go",         "usado_em",          "Docker"),
    ("Go",         "usado_em",          "Kubernetes"),
    ("Java",       "usa_framework",     "Spring"),
]


# ─────────────────────────────────────────────────────────────
# PERGUNTAS DE DEMONSTRAÇÃO (usadas pela comparação RAG vs KAG)
# ─────────────────────────────────────────────────────────────
DEMO_QUERIES = [
    {
        "id": "q1",
        "question": "Quem criou a linguagem Rust?",
        "tipo": "fato_preciso",
        "nota": "KAG vence — resposta exata no grafo",
    },
    {
        "id": "q2",
        "question": "Qual linguagem é melhor para machine learning?",
        "tipo": "contextual",
        "nota": "RAG vence — exige contexto e nuance",
    },
    {
        "id": "q3",
        "question": "Que linguagens rodam na JVM?",
        "tipo": "multi_hop",
        "nota": "KAG vence — multi-hop pelo grafo (Java + Kotlin)",
    },
    {
        "id": "q4",
        "question": "Por que Rust é considerada segura para programação de sistemas?",
        "tipo": "explicativo",
        "nota": "RAG vence — requer explicação detalhada",
    },
    {
        "id": "q5",
        "question": "O que conecta TypeScript ao JavaScript?",
        "tipo": "relacional",
        "nota": "KAG vence — relação explícita no grafo",
    },
]


def get_documents():
    return DOCUMENTS


def get_texts():
    return [doc["text"] for doc in DOCUMENTS]


def get_graph_triples():
    return GRAPH_TRIPLES


def get_demo_queries():
    return DEMO_QUERIES


if __name__ == "__main__":
    print(f"Documentos carregados: {len(DOCUMENTS)}")
    print(f"Triplas do grafo: {len(GRAPH_TRIPLES)}")
    print(f"Perguntas de demo: {len(DEMO_QUERIES)}")
