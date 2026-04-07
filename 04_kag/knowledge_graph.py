"""
MÓDULO 4 — MOTOR DO GRAFO DE CONHECIMENTO (KAG)
================================================
KAG = Knowledge-Augmented Generation

Ao invés de documentos não-estruturados, o KAG usa um GRAFO de triplas:
    (sujeito, predicado, objeto)
    ex: ("Python", "usado_para", "machine learning")

Vantagens:
- Respostas EXATAS e RASTREÁVEIS
- Raciocínio multi-hop (seguir relações em cadeia)
- Sem ambiguidade — cada fato está explicitamente representado
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


class KnowledgeGraph:
    """
    Grafo de conhecimento baseado em NetworkX.
    Armazena triplas (sujeito, predicado, objeto) como arestas dirigidas.
    """

    def __init__(self):
        self.graph = nx.DiGraph()

    # ─────────────────────────────────────────────────────────
    # CONSTRUÇÃO
    # ─────────────────────────────────────────────────────────
    def add_triples(self, triples: list):
        """Adiciona lista de (sujeito, predicado, objeto) ao grafo."""
        for s, p, o in triples:
            self.graph.add_edge(s, o, predicate=p)

    # ─────────────────────────────────────────────────────────
    # CONSULTAS
    # ─────────────────────────────────────────────────────────
    def query_entity(self, entity: str) -> dict:
        """Retorna todas as relações diretas de uma entidade."""
        if entity not in self.graph:
            return {"entity": entity, "saidas": [], "entradas": []}

        saidas = []
        for _, neighbor, data in self.graph.out_edges(entity, data=True):
            saidas.append({
                "predicado": data.get("predicate", "?"),
                "objeto": neighbor,
            })

        entradas = []
        for predecessor, _, data in self.graph.in_edges(entity, data=True):
            entradas.append({
                "sujeito": predecessor,
                "predicado": data.get("predicate", "?"),
            })

        return {"entity": entity, "saidas": saidas, "entradas": entradas}

    def find_by_relation(self, predicate: str) -> list:
        """Retorna todos os (sujeito, objeto) que compartilham um predicado."""
        results = []
        for s, o, data in self.graph.edges(data=True):
            if data.get("predicate") == predicate:
                results.append((s, o))
        return results

    def multi_hop_query(self, entity: str, hops: int = 2) -> list:
        """
        Retorna entidades alcançáveis em até N hops,
        junto com a cadeia de relações percorrida.
        """
        visited = {entity: []}  # entidade → caminho de relações
        frontier = [entity]

        for _ in range(hops):
            next_frontier = []
            for node in frontier:
                for _, neighbor, data in self.graph.out_edges(node, data=True):
                    if neighbor not in visited:
                        pred = data.get("predicate", "?")
                        visited[neighbor] = visited[node] + [(node, pred, neighbor)]
                        next_frontier.append(neighbor)
            frontier = next_frontier

        # Remove a entidade inicial
        results = []
        for entity_found, path in visited.items():
            if entity_found != entity and path:
                results.append({"entidade": entity_found, "caminho": path})
        return results

    def path_query(self, source: str, target: str) -> list:
        """Encontra o caminho mais curto entre dois nós e retorna a cadeia."""
        if source not in self.graph or target not in self.graph:
            return []
        try:
            path_nodes = nx.shortest_path(self.graph, source, target)
        except nx.NetworkXNoPath:
            return []

        chain = []
        for i in range(len(path_nodes) - 1):
            s = path_nodes[i]
            o = path_nodes[i + 1]
            pred = self.graph[s][o].get("predicate", "?")
            chain.append((s, pred, o))
        return chain

    def stats(self) -> dict:
        """Estatísticas do grafo."""
        predicates = set(d.get("predicate") for _, _, d in self.graph.edges(data=True))
        return {
            "nos": self.graph.number_of_nodes(),
            "arestas": self.graph.number_of_edges(),
            "predicados_unicos": len(predicates),
            "lista_predicados": sorted(predicates),
        }

    # ─────────────────────────────────────────────────────────
    # VISUALIZAÇÃO
    # ─────────────────────────────────────────────────────────
    def visualize(self, highlight_nodes: list = None, title: str = "Grafo de Conhecimento",
                  output_path: str = None):
        """Desenha o grafo com matplotlib."""
        highlight_nodes = highlight_nodes or []

        fig, ax = plt.subplots(figsize=(18, 12))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")

        # Layout: spring_layout para grafos grandes
        pos = nx.spring_layout(self.graph, k=2.5, seed=42, iterations=50)

        # Categorias de cor para os nós
        linguagens = {
            "Python", "Rust", "Go", "JavaScript", "Java",
            "C++", "TypeScript", "Kotlin", "Swift", "SQL",
        }

        node_colors = []
        node_sizes = []
        for node in self.graph.nodes():
            if node in highlight_nodes:
                node_colors.append("#e94560")
                node_sizes.append(1200)
            elif node in linguagens:
                node_colors.append("#4C72B0")
                node_sizes.append(800)
            else:
                node_colors.append("#55A868")
                node_sizes.append(400)

        nx.draw_networkx_nodes(
            self.graph, pos, ax=ax,
            node_color=node_colors,
            node_size=node_sizes,
            alpha=0.9,
        )

        nx.draw_networkx_labels(
            self.graph, pos, ax=ax,
            font_size=7.5, font_color="white", font_weight="bold",
        )

        nx.draw_networkx_edges(
            self.graph, pos, ax=ax,
            edge_color="#8888aa",
            arrows=True,
            arrowsize=12,
            width=1.2,
            alpha=0.6,
            connectionstyle="arc3,rad=0.1",
        )

        edge_labels = {(s, o): d.get("predicate", "") for s, o, d in self.graph.edges(data=True)}
        nx.draw_networkx_edge_labels(
            self.graph, pos, edge_labels=edge_labels, ax=ax,
            font_size=6, font_color="#dddddd", alpha=0.8,
            bbox=dict(boxstyle="round,pad=0.1", facecolor="#0f3460", alpha=0.5, edgecolor="none"),
        )

        patches = [
            mpatches.Patch(color="#4C72B0", label="Linguagem de programação"),
            mpatches.Patch(color="#55A868", label="Conceito / Tecnologia"),
            mpatches.Patch(color="#e94560", label="Nó em destaque"),
        ]
        ax.legend(handles=patches, loc="upper left", framealpha=0.3,
                  facecolor="#0f3460", edgecolor="#e94560", labelcolor="white", fontsize=9)

        ax.set_title(title, fontsize=14, color="white", pad=15)
        ax.axis("off")
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
            print(f"  Grafo salvo em: {output_path}")
        return fig, ax
