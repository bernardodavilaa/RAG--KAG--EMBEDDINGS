"""
MÓDULO 1B — VISUALIZANDO EMBEDDINGS EM 2D
==========================================
Embeddings vivem em 384 dimensões — impossível visualizar diretamente.
Usamos PCA para comprimir para 2D e mostrar que frases parecidas
se agrupam automaticamente, SEM nenhum label fornecido ao modelo.

Execute: python 01_embeddings/visualize_embeddings.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")  # funciona sem display (headless)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sentence_transformers import SentenceTransformer

print("=" * 60)
print("   MÓDULO 1B — VISUALIZAÇÃO DE EMBEDDINGS")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# 1. FRASES COM 3 CLUSTERS CLAROS
# ─────────────────────────────────────────────────────────────
frases_por_categoria = {
    "Programação": [
        "Python é usado para machine learning",
        "Rust garante segurança de memória",
        "JavaScript é a linguagem da web",
        "Go foi criada pelo Google",
        "Java roda na JVM",
        "C++ é usado em jogos",
    ],
    "Culinária": [
        "O bolo precisa de farinha e ovos",
        "Refogue a cebola no azeite",
        "Deixe a massa descansar por 30 minutos",
        "Tempere o frango com sal e limão",
        "Pré-aqueça o forno a 180 graus",
        "Misture os ingredientes secos separados",
    ],
    "Esportes": [
        "O time marcou um gol no último minuto",
        "O atleta bateu o recorde mundial",
        "A maratona tem 42 quilômetros",
        "O tenista venceu o torneio de Wimbledon",
        "O nadador conquistou a medalha de ouro",
        "O basquete exige altura e agilidade",
    ],
}

cores = {
    "Programação": "#4C72B0",
    "Culinária":   "#DD8452",
    "Esportes":    "#55A868",
}

frases_flat = []
labels_flat = []
for categoria, frases in frases_por_categoria.items():
    for f in frases:
        frases_flat.append(f)
        labels_flat.append(categoria)

# ─────────────────────────────────────────────────────────────
# 2. GERAR EMBEDDINGS
# ─────────────────────────────────────────────────────────────
print("\n[1] Gerando embeddings para 18 frases de 3 categorias...")
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(frases_flat)
print(f"    Shape da matriz de embeddings: {embeddings.shape}")
print(f"    (18 frases × 384 dimensões)")

# ─────────────────────────────────────────────────────────────
# 3. PCA MANUAL: 384D → 2D
# Sem sklearn — apenas numpy para manter transparência
# ─────────────────────────────────────────────────────────────
print("\n[2] Reduzindo para 2D com PCA (numpy puro)...")

# Centralizar os dados
X = embeddings - embeddings.mean(axis=0)

# Calcular a covariância e os autovetores
cov = np.cov(X.T)
eigenvalues, eigenvectors = np.linalg.eigh(cov)

# Ordenar pelos maiores autovalores (componentes principais)
idx = np.argsort(eigenvalues)[::-1]
top2 = eigenvectors[:, idx[:2]]

# Projetar os dados nos 2 componentes principais
coords_2d = X @ top2

variancia_total = eigenvalues.sum()
var_pc1 = eigenvalues[idx[0]] / variancia_total * 100
var_pc2 = eigenvalues[idx[1]] / variancia_total * 100
print(f"    PC1 explica {var_pc1:.1f}% da variância")
print(f"    PC2 explica {var_pc2:.1f}% da variância")

# ─────────────────────────────────────────────────────────────
# 4. PLOTAR
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 9))
fig.patch.set_facecolor("#1a1a2e")
ax.set_facecolor("#16213e")

for i, (x, y) in enumerate(coords_2d):
    categoria = labels_flat[i]
    cor = cores[categoria]
    ax.scatter(x, y, c=cor, s=150, alpha=0.9, edgecolors="white", linewidths=0.8, zorder=3)

    # Label curto (primeiras 4 palavras)
    curto = " ".join(frases_flat[i].split()[:4]) + "..."
    ax.annotate(
        curto,
        (x, y),
        fontsize=7.5,
        color="white",
        alpha=0.85,
        textcoords="offset points",
        xytext=(6, 5),
    )

# Legenda
patches = [mpatches.Patch(color=cor, label=cat) for cat, cor in cores.items()]
ax.legend(
    handles=patches,
    loc="upper left",
    framealpha=0.3,
    facecolor="#0f3460",
    edgecolor="#e94560",
    labelcolor="white",
    fontsize=11,
)

ax.set_title(
    "Embeddings em 2D (PCA) — Frases similares se agrupam automaticamente",
    fontsize=13,
    color="white",
    pad=15,
)
ax.set_xlabel(f"PC1 ({var_pc1:.1f}% variância)", color="#aaaaaa")
ax.set_ylabel(f"PC2 ({var_pc2:.1f}% variância)", color="#aaaaaa")
ax.tick_params(colors="#aaaaaa")
for spine in ax.spines.values():
    spine.set_edgecolor("#333366")

ax.grid(True, alpha=0.15, color="#8888aa")

output_path = os.path.join(os.path.dirname(__file__), "embeddings_plot.png")
plt.tight_layout()
plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"\n[3] Gráfico salvo em: {output_path}")

print("\n" + "=" * 60)
print("  INSIGHT PRINCIPAL:")
print("  Os 3 grupos se formam SEM nenhum label fornecido ao modelo.")
print("  O modelo aprendeu o significado das palavras e agrupa")
print("  automaticamente por semântica — não por palavras-chave.")
print("=" * 60)
