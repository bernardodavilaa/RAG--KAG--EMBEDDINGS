"""
MÓDULO 4B — DEMO DO KAG (Knowledge-Augmented Generation)
=========================================================
Demonstra o que grafos de conhecimento fazem que vetores não conseguem:
- Fatos exatos e rastreáveis
- Raciocínio multi-hop
- Descoberta de relações

Execute: python 04_kag/kag_demo.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.knowledge_base import get_graph_triples
from knowledge_graph import KnowledgeGraph

print("=" * 60)
print("   MÓDULO 4 — KAG: GRAFO DE CONHECIMENTO")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# 1. CONSTRUIR O GRAFO
# ─────────────────────────────────────────────────────────────
print("\n[1] Construindo grafo de conhecimento com triplas...")
kg = KnowledgeGraph()
kg.add_triples(get_graph_triples())

stats = kg.stats()
print(f"    Nós (entidades): {stats['nos']}")
print(f"    Arestas (fatos): {stats['arestas']}")
print(f"    Predicados únicos: {stats['predicados_unicos']}")
print(f"    Predicados: {', '.join(stats['lista_predicados'])}")

# ─────────────────────────────────────────────────────────────
# 2. DEMO 1 — FATO DIRETO (1 HOP)
# ─────────────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  DEMO 1 — Consulta de fato direto (1 hop)")
print("═" * 60)

print("\n  PERGUNTA: \"Quem criou a linguagem Rust?\"")
result = kg.find_by_relation("criado_por")
rust_creator = [o for s, o in result if s == "Rust"]

print(f"\n  [GRAFO] Aresta: (Rust) --[criado_por]--> (?)")
print(f"  RESPOSTA EXATA: {rust_creator[0] if rust_creator else 'não encontrado'}")
print(f"\n  ✓ Resposta 100% precisa, rastreável, sem chance de alucinação.")

# ─────────────────────────────────────────────────────────────
# 3. DEMO 2 — MULTI-HOP
# ─────────────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  DEMO 2 — Raciocínio multi-hop (2+ hops)")
print("═" * 60)

print("\n  PERGUNTA: \"Que linguagens rodam na JVM?\"")
jvm_langs = [s for s, o in kg.find_by_relation("roda_em") if o == "JVM"]
print(f"\n  [GRAFO] Entidades com aresta --[roda_em]--> JVM:")
for lang in jvm_langs:
    print(f"    • {lang}")
print(f"\n  RESPOSTA: {', '.join(jvm_langs)}")

print("\n  PERGUNTA: \"O que Go e Docker têm em comum?\"")
chain = kg.path_query("Go", "Docker")
if chain:
    print(f"\n  [GRAFO] Caminho Go → Docker:")
    for s, p, o in chain:
        print(f"    ({s}) --[{p}]--> ({o})")
    print(f"\n  RESPOSTA: Go é usado no desenvolvimento do Docker.")

# ─────────────────────────────────────────────────────────────
# 4. DEMO 3 — TUDO SOBRE UMA ENTIDADE
# ─────────────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  DEMO 3 — Perfil completo de uma entidade")
print("═" * 60)

print("\n  PERGUNTA: \"Tudo que sei sobre Python?\"")
info = kg.query_entity("Python")

print(f"\n  [GRAFO] Relações de saída de Python:")
for rel in info["saidas"]:
    print(f"    (Python) --[{rel['predicado']}]--> ({rel['objeto']})")

# ─────────────────────────────────────────────────────────────
# 5. DEMO 4 — DESCOBERTA DE RELAÇÕES
# ─────────────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  DEMO 4 — Descoberta de relações entre entidades")
print("═" * 60)

print("\n  PERGUNTA: \"O que conecta TypeScript e JavaScript?\"")
chain_ts = kg.path_query("TypeScript", "JavaScript")
if chain_ts:
    print(f"\n  [GRAFO] Caminho TypeScript → JavaScript:")
    for s, p, o in chain_ts:
        print(f"    ({s}) --[{p}]--> ({o})")

print("\n  PERGUNTA: \"O que conecta Kotlin e Java?\"")
chain_kt = kg.path_query("Kotlin", "Java")
if chain_kt:
    print(f"\n  [GRAFO] Caminho Kotlin → Java:")
    for s, p, o in chain_kt:
        print(f"    ({s}) --[{p}]--> ({o})")

# ─────────────────────────────────────────────────────────────
# 6. DEMO 5 — MULTI-HOP PROFUNDO
# ─────────────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  DEMO 5 — Exploração multi-hop a partir de Go (2 hops)")
print("═" * 60)

print("\n  PERGUNTA: \"O que posso alcançar a partir de Go em 2 passos?\"")
multi = kg.multi_hop_query("Go", hops=2)
multi_sorted = sorted(multi, key=lambda x: len(x["caminho"]))[:8]

print(f"\n  [GRAFO] Entidades alcançáveis a partir de Go:")
for item in multi_sorted:
    path_str = " → ".join(
        f"({s}) --[{p}]--> ({o})" for s, p, o in item["caminho"]
    )
    print(f"    • {item['entidade']:25s} | {path_str}")

# ─────────────────────────────────────────────────────────────
# 7. VISUALIZAR O GRAFO
# ─────────────────────────────────────────────────────────────
print("\n[PASSO FINAL] Gerando visualização do grafo...")
output_path = os.path.join(os.path.dirname(__file__), "knowledge_graph.png")
kg.visualize(
    highlight_nodes=["Python", "Rust", "Go"],
    title="Grafo de Conhecimento — Linguagens de Programação\n(Nós azuis = linguagens, verdes = conceitos, vermelhos = destaque)",
    output_path=output_path,
)

print("\n" + "=" * 60)
print("  COMO KAG FUNCIONA:")
print("  1. TRIPLAS:   (sujeito, predicado, objeto) estruturam o conhecimento")
print("  2. CONSULTA:  travessia do grafo — busca por predicado ou caminho")
print("  3. RESPOSTA:  exata, rastreável, sem ambiguidade")
print("\n  DIFERENÇA DO RAG:")
print("  RAG: busca semântica em texto livre → resposta aproximada")
print("  KAG: travessia de grafo estruturado → resposta exata")
print("=" * 60)
