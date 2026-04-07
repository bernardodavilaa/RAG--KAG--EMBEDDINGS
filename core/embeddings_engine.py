"""
Embeddings Engine
Encode de textos + redução PCA + similaridade + visualização Plotly
"""

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingsEngine:
    def __init__(self, model: SentenceTransformer):
        self.model = model

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, show_progress_bar=False)

    # ──────────────────────────────────────────────
    # REDUÇÃO DE DIMENSIONALIDADE
    # ──────────────────────────────────────────────
    def reduce_to_2d(self, embeddings: np.ndarray) -> tuple[np.ndarray, float, float]:
        """
        PCA manual (numpy puro) para 2D.
        Retorna (coords_2d, var_pc1_pct, var_pc2_pct)
        """
        X = embeddings - embeddings.mean(axis=0)
        cov = np.cov(X.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        idx = np.argsort(eigenvalues)[::-1]
        top2 = eigenvectors[:, idx[:2]]
        coords = X @ top2

        total = eigenvalues.sum()
        var1 = eigenvalues[idx[0]] / total * 100
        var2 = eigenvalues[idx[1]] / total * 100
        return coords, var1, var2

    # ──────────────────────────────────────────────
    # SIMILARIDADE
    # ──────────────────────────────────────────────
    def similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / (norms + 1e-8)
        return (normalized @ normalized.T).clip(-1, 1)

    def nearest_neighbors(
        self, embeddings: np.ndarray, texts: list[str], top_k: int = 3
    ) -> list[dict]:
        sim = self.similarity_matrix(embeddings)
        results = []
        for i, text in enumerate(texts):
            row = sim[i].copy()
            row[i] = -999.0
            neighbors = []
            for _ in range(min(top_k, len(texts) - 1)):
                j = int(np.argmax(row))
                neighbors.append({"text": texts[j], "score": float(sim[i][j])})
                row[j] = -999.0
            results.append({"text": text, "neighbors": neighbors})
        return results

    # ──────────────────────────────────────────────
    # FIGURAS PLOTLY
    # ──────────────────────────────────────────────
    def scatter_figure(
        self,
        coords: np.ndarray,
        texts: list[str],
        labels: list[str],
        var1: float,
        var2: float,
    ):
        """Scatter 2D colorido por categoria."""
        import plotly.graph_objects as go

        categories = sorted(set(labels))
        palette = [
            "#4C72B0", "#DD8452", "#55A868", "#C44E52",
            "#8172B2", "#937860", "#DA8BC3", "#8C8C8C",
        ]

        fig = go.Figure()
        for i, cat in enumerate(categories):
            mask = [l == cat for l in labels]
            cat_coords = coords[mask]
            cat_texts = [texts[j] for j, m in enumerate(mask) if m]
            short_texts = [t[:40] + "..." if len(t) > 40 else t for t in cat_texts]

            fig.add_trace(
                go.Scatter(
                    x=cat_coords[:, 0],
                    y=cat_coords[:, 1],
                    mode="markers+text",
                    name=cat,
                    text=short_texts,
                    textposition="top center",
                    textfont=dict(size=9),
                    marker=dict(
                        size=12,
                        color=palette[i % len(palette)],
                        line=dict(width=1, color="white"),
                    ),
                    hovertemplate="<b>%{text}</b><extra>" + cat + "</extra>",
                )
            )

        fig.update_layout(
            height=520,
            xaxis_title=f"PC1 ({var1:.1f}% variância)",
            yaxis_title=f"PC2 ({var2:.1f}% variância)",
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font=dict(color="white"),
            legend=dict(
                bgcolor="rgba(14,17,23,0.8)",
                bordercolor="#333",
                borderwidth=1,
            ),
            margin=dict(t=20, b=40, l=40, r=20),
        )
        fig.update_xaxes(showgrid=True, gridcolor="#222", zeroline=False)
        fig.update_yaxes(showgrid=True, gridcolor="#222", zeroline=False)
        return fig

    def heatmap_figure(self, sim_matrix: np.ndarray, labels: list[str]):
        """Heatmap de similaridade entre textos."""
        import plotly.graph_objects as go

        short_labels = [l[:20] + "..." if len(l) > 20 else l for l in labels]
        text_vals = [[f"{v:.2f}" for v in row] for row in sim_matrix]

        fig = go.Figure(
            data=go.Heatmap(
                z=sim_matrix,
                x=short_labels,
                y=short_labels,
                colorscale="RdYlGn",
                zmin=0,
                zmax=1,
                text=text_vals,
                texttemplate="%{text}",
                textfont=dict(size=9),
                hovertemplate="%{y} <br>↔ %{x}<br>Similaridade: %{z:.3f}<extra></extra>",
            )
        )
        fig.update_layout(
            height=500,
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font=dict(color="white"),
            margin=dict(t=20, b=80, l=80, r=20),
            xaxis=dict(tickangle=-40),
        )
        return fig
