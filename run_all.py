"""
RUN ALL — CONTROLADOR DA APRESENTAÇÃO
======================================
Execute este script durante a aula para rodar todos os módulos
em sequência, com pausas controladas pelo apresentador.

Execute: python run_all.py
         python run_all.py --auto  (sem pausas, para CI/CD)
"""

import sys
import os
import time

AUTO_MODE = "--auto" in sys.argv

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║     RAG, KAG e EMBEDDINGS — Demonstração Interativa             ║
║     Python · NetworkX · ChromaDB · sentence-transformers         ║
╚══════════════════════════════════════════════════════════════════╝
"""

def pause(msg: str = "Pressione ENTER para continuar..."):
    if AUTO_MODE:
        print(f"\n  [AUTO] {msg}")
        time.sleep(1)
    else:
        input(f"\n  ▶  {msg}")


def section_header(num: int, title: str):
    print("\n\n")
    print("╔" + "═" * 68 + "╗")
    print(f"║  MÓDULO {num}: {title:<58}║")
    print("╚" + "═" * 68 + "╝")


def run_module(module_path: str, label: str):
    """Executa um módulo Python como subprocess para isolar o estado."""
    import subprocess
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [sys.executable, module_path],
        capture_output=False,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        print(f"\n  ⚠  Módulo '{label}' terminou com código {result.returncode}")
        return False
    return True


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(BANNER)
    base = os.path.dirname(os.path.abspath(__file__))

    print("  Este script executa 6 módulos em sequência.")
    print("  Cada módulo gera saída no terminal E salva imagens .png.")
    print("\n  Módulos:")
    print("    1A. Embeddings básicos — o que é um vetor semântico?")
    print("    1B. Visualização de embeddings em 2D (PCA)")
    print("    2.  Busca semântica vs busca por palavras-chave")
    print("    3.  Pipeline RAG completo com ChromaDB")
    print("    4.  Grafo de Conhecimento KAG com NetworkX")
    print("    5.  Comparação direta RAG vs KAG vs Semântica Pura")

    pause("Pronto para começar? ENTER para o Módulo 1A...")

    # ── MÓDULO 1A ─────────────────────────────────────────────
    section_header("1A", "EMBEDDINGS — TEXTO → VETOR")
    run_module(os.path.join(base, "01_embeddings", "basic_embeddings.py"), "1A")
    pause("Módulo 1A concluído. ENTER para o Módulo 1B (visualização)...")

    # ── MÓDULO 1B ─────────────────────────────────────────────
    section_header("1B", "VISUALIZANDO EMBEDDINGS EM 2D")
    run_module(os.path.join(base, "01_embeddings", "visualize_embeddings.py"), "1B")
    print("\n  → Arquivo gerado: 01_embeddings/embeddings_plot.png")
    pause("Módulo 1B concluído. ENTER para o Módulo 2...")

    # ── MÓDULO 2 ──────────────────────────────────────────────
    section_header("2", "BUSCA SEMÂNTICA vs BUSCA POR KEYWORDS")
    run_module(os.path.join(base, "02_semantic_similarity", "semantic_similarity.py"), "2")
    print("\n  → Arquivo gerado: 02_semantic_similarity/similarity_heatmap.png")
    pause("Módulo 2 concluído. ENTER para o Módulo 3 (RAG)...")

    # ── MÓDULO 3 ──────────────────────────────────────────────
    section_header("3", "RAG — RETRIEVAL-AUGMENTED GENERATION")
    run_module(os.path.join(base, "03_rag", "rag_demo.py"), "3")
    print("\n  → Arquivo gerado: 03_rag/rag_retrieval_scores.png")
    pause("Módulo 3 concluído. ENTER para o Módulo 4 (KAG)...")

    # ── MÓDULO 4 ──────────────────────────────────────────────
    section_header("4", "KAG — KNOWLEDGE-AUGMENTED GENERATION")
    run_module(os.path.join(base, "04_kag", "kag_demo.py"), "4")
    print("\n  → Arquivo gerado: 04_kag/knowledge_graph.png")
    pause("Módulo 4 concluído. ENTER para o Módulo 5 (Comparação Final)...")

    # ── MÓDULO 5 ──────────────────────────────────────────────
    section_header("5", "COMPARAÇÃO: RAG vs KAG vs SEMÂNTICA PURA")
    run_module(os.path.join(base, "05_comparison", "rag_vs_kag_comparison.py"), "5")
    print("\n  → Arquivo gerado: 05_comparison/comparison_chart.png")

    # ── FIM ───────────────────────────────────────────────────
    print("\n\n" + "═" * 70)
    print("  APRESENTAÇÃO CONCLUÍDA!")
    print("  Imagens geradas:")
    print("    • 01_embeddings/embeddings_plot.png")
    print("    • 02_semantic_similarity/similarity_heatmap.png")
    print("    • 03_rag/rag_retrieval_scores.png")
    print("    • 04_kag/knowledge_graph.png")
    print("    • 05_comparison/comparison_chart.png")
    print("═" * 70)
