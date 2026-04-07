"""
MÓDULO 1A — O QUE SÃO EMBEDDINGS?
====================================
Conceito central: texto → vetor numérico
Um embedding transforma palavras/frases em coordenadas num espaço
vetorial de alta dimensão. Frases com significado parecido ficam
"próximas" nesse espaço.

Execute: python 01_embeddings/basic_embeddings.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────────────────────
# 1. CARREGAR O MODELO
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("   MÓDULO 1A — EMBEDDINGS: TEXTO → VETOR")
print("=" * 60)
print("\n[1] Carregando modelo de embeddings...")
print("    Modelo: all-MiniLM-L6-v2 (~90MB, download automático)")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("    Modelo carregado!\n")

# ─────────────────────────────────────────────────────────────
# 2. GERAR EMBEDDINGS PARA FRASES SIMPLES
# ─────────────────────────────────────────────────────────────
frases = [
    "Python é ótimo para machine learning",
    "Python é excelente para inteligência artificial",  # mesmo sentido, palavras diferentes
    "Rust garante segurança de memória",
    "JavaScript roda no navegador",
    "O gato sentou no tapete",                         # completamente fora do domínio
]

print("[2] Gerando embeddings para frases de exemplo...")
embeddings = model.encode(frases)

print(f"\n    Shape de um embedding: {embeddings[0].shape}")
print(f"    Tipo de dado: {embeddings[0].dtype}")
print(f"    Norma do vetor: {np.linalg.norm(embeddings[0]):.4f}")

print("\n    Primeiras 8 dimensões do embedding da frase 1:")
print(f"    {frases[0]!r}")
print(f"    [{', '.join(f'{v:.4f}' for v in embeddings[0][:8])}, ...]")

# ─────────────────────────────────────────────────────────────
# 3. SIMILARIDADE COSSENO (CALCULADA MANUALMENTE)
# ─────────────────────────────────────────────────────────────
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Fórmula: cos(θ) = (A · B) / (|A| × |B|)
    Resultado: 1.0 = idêntico, 0.0 = sem relação, -1.0 = oposto
    """
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    return dot_product / (norm_a * norm_b)


print("\n[3] Calculando similaridade cosseno entre pares de frases")
print("    (1.0 = frases idênticas, 0.0 = sem relação)\n")

pares = [
    (0, 1, "Mesmo sentido, palavras diferentes"),
    (0, 2, "Mesmo domínio (programação), tópicos diferentes"),
    (0, 3, "Mesmo domínio, linguagem diferente"),
    (0, 4, "Domínios completamente diferentes"),
    (2, 3, "Ambas sobre linguagens de programação"),
]

print(f"  {'Par':<55} {'Score':>6}  {'Observação'}")
print(f"  {'-'*55} {'-'*6}  {'-'*30}")
for i, j, obs in pares:
    score = cosine_similarity(embeddings[i], embeddings[j])
    frase_i = frases[i][:30] + "..." if len(frases[i]) > 30 else frases[i]
    frase_j = frases[j][:30] + "..." if len(frases[j]) > 30 else frases[j]
    par_label = f'"{frase_i}" ↔ "{frase_j}"'
    print(f"  {par_label:<55} {score:>6.3f}  {obs}")

# ─────────────────────────────────────────────────────────────
# 4. INSIGHT PRINCIPAL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  INSIGHT PRINCIPAL:")
print("  Embeddings capturam SIGNIFICADO, não palavras exatas.")
print("  'Python para ML' e 'Python para IA' têm score alto")
print("  mesmo usando vocabulários diferentes.")
print("=" * 60)
