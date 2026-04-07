"""
KAG Engine — Knowledge-Augmented Generation
Grafo de conhecimento (NetworkX) com consulta por subgrafo
"""

from typing import Optional
import networkx as nx


class KAGEngine:
    def __init__(self):
        self.graph = nx.DiGraph()
        self._triplets: list[dict] = []

    # ──────────────────────────────────────────────
    # CONSTRUÇÃO
    # ──────────────────────────────────────────────
    def build_from_triplets(self, triplets: list[dict]):
        """
        Constrói o grafo a partir de uma lista de triplas.
        Aceita dicts com chaves "sujeito"/"predicado"/"objeto"
        ou "subject"/"predicate"/"object".
        """
        self.graph.clear()
        self._triplets = triplets

        for t in triplets:
            s = (t.get("sujeito") or t.get("subject") or "").strip()
            p = (t.get("predicado") or t.get("predicate") or "").strip()
            o = (t.get("objeto") or t.get("object") or "").strip()
            if s and p and o:
                self.graph.add_edge(s, o, predicate=p)

    # ──────────────────────────────────────────────
    # CONSULTA
    # ──────────────────────────────────────────────
    def find_relevant_nodes(self, query: str, top_k: int = 6) -> list[str]:
        """Encontra nós do grafo mais relacionados com a query por sobreposição de palavras."""
        query_words = set(query.lower().split())
        scores = []

        for node in self.graph.nodes():
            node_words = set(node.lower().split())
            overlap = len(query_words & node_words)
            # Bônus se o nó aparece como substring da query
            bonus = 2 if any(w in query.lower() for w in node.lower().split()) else 0
            scores.append((node, overlap + bonus))

        scores.sort(key=lambda x: x[1], reverse=True)
        relevant = [n for n, s in scores if s > 0][:top_k]

        # Fallback: nós de maior grau
        if not relevant:
            relevant = sorted(
                self.graph.nodes(), key=lambda n: self.graph.degree(n), reverse=True
            )[:top_k]

        return relevant

    def get_subgraph_context(
        self, query: str, hops: int = 2, top_k: int = 6
    ) -> tuple[str, list[tuple]]:
        """
        Retorna o subgrafo relevante para a query.
        Returns: (context_str, list_of_(s,p,o)_triplets)
        """
        seed_nodes = self.find_relevant_nodes(query, top_k)
        seen = set()
        context_triplets = []

        for node in seed_nodes:
            frontier = [node]
            for _ in range(hops):
                next_frontier = []
                for n in frontier:
                    for s, o, data in self.graph.out_edges(n, data=True):
                        key = (s, data.get("predicate", ""), o)
                        if key not in seen:
                            seen.add(key)
                            context_triplets.append(key)
                        next_frontier.append(o)
                    for s, o, data in self.graph.in_edges(n, data=True):
                        key = (s, data.get("predicate", ""), o)
                        if key not in seen:
                            seen.add(key)
                            context_triplets.append(key)
                        next_frontier.append(s)
                frontier = next_frontier[:20]  # limit expansion

        return (
            f"{len(context_triplets)} relações encontradas",
            context_triplets[:50],
        )

    # ──────────────────────────────────────────────
    # VISUALIZAÇÃO
    # ──────────────────────────────────────────────
    def get_plotly_figure(self, highlight_triplets: Optional[list] = None):
        """Gera figura Plotly do grafo de conhecimento."""
        import plotly.graph_objects as go

        if self.graph.number_of_nodes() == 0:
            return go.Figure()

        # Limitar para visualização (grafos muito grandes ficam confusos)
        display_graph = self.graph
        if self.graph.number_of_nodes() > 60:
            # Mostrar os 60 nós de maior grau
            top_nodes = sorted(
                self.graph.nodes(), key=lambda n: self.graph.degree(n), reverse=True
            )[:60]
            display_graph = self.graph.subgraph(top_nodes)

        pos = nx.spring_layout(display_graph, k=3.0, seed=42, iterations=80)

        highlighted = set()
        if highlight_triplets:
            for s, p, o in highlight_triplets:
                highlighted.add(s)
                highlighted.add(o)

        # ── Arestas ──────────────────────────────
        edge_x, edge_y = [], []
        label_x, label_y, label_text = [], [], []

        for s, o, data in display_graph.edges(data=True):
            x0, y0 = pos[s]
            x1, y1 = pos[o]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]
            label_x.append((x0 + x1) / 2)
            label_y.append((y0 + y1) / 2)
            label_text.append(data.get("predicate", ""))

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line=dict(width=1, color="#555577"),
                hoverinfo="none",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=label_x,
                y=label_y,
                mode="text",
                text=label_text,
                textfont=dict(size=7, color="#9999bb"),
                hoverinfo="none",
                showlegend=False,
            )
        )

        # ── Nós ──────────────────────────────────
        node_x, node_y, node_label, node_color, node_size, node_hover = (
            [], [], [], [], [], []
        )

        for node in display_graph.nodes():
            x, y = pos[node]
            deg = display_graph.degree(node)
            node_x.append(x)
            node_y.append(y)
            node_label.append(node)
            node_hover.append(f"<b>{node}</b><br>Grau: {deg}")
            if node in highlighted:
                node_color.append("#e94560")
                node_size.append(18)
            else:
                node_color.append(deg)
                node_size.append(10 + min(deg * 2, 14))

        fig.add_trace(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=node_label,
                textposition="top center",
                textfont=dict(size=8, color="white"),
                marker=dict(
                    size=node_size,
                    color=node_color,
                    colorscale="Blues",
                    showscale=True,
                    colorbar=dict(title="Grau", thickness=12),
                    line=dict(width=1, color="#333"),
                ),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=node_hover,
                showlegend=False,
            )
        )

        fig.update_layout(
            height=520,
            margin=dict(b=10, l=10, r=10, t=10),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font=dict(color="white"),
            hovermode="closest",
        )
        return fig

    # ──────────────────────────────────────────────
    # ESTADO
    # ──────────────────────────────────────────────
    def is_built(self) -> bool:
        return self.graph.number_of_nodes() > 0

    def stats(self) -> dict:
        return {
            "nos": self.graph.number_of_nodes(),
            "arestas": self.graph.number_of_edges(),
        }
