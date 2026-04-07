"""
Cliente LLM (Anthropic)
Wrapper para chamadas ao Claude com suporte a:
- Geração de respostas com/sem contexto
- Extração de triplas para o grafo KAG
"""

import json
import os
import re
import sys
from typing import Optional

# Garantir UTF-8 no Windows (evita erro 'ascii' codec ao enviar texto com acentos)
os.environ.setdefault("PYTHONUTF8", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


class LLMClient:
    DEFAULT_MODEL = "claude-haiku-4-5"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        import anthropic
        import httpx

        key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.model = model or self.DEFAULT_MODEL

        if key:
            # httpx transport explícito com encoding UTF-8 — necessário no Windows
            http_client = httpx.Client(
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            self.client = anthropic.Anthropic(api_key=key, http_client=http_client)
        else:
            self.client = None

    def is_available(self) -> bool:
        return self.client is not None

    # ──────────────────────────────────────────────
    # GERAÇÃO BÁSICA
    # ──────────────────────────────────────────────
    def generate(self, system: str, user_message: str, max_tokens: int = 1024) -> str:
        if not self.client:
            return "⚠️ Chave de API não configurada. Adicione sua ANTHROPIC_API_KEY na barra lateral."
        try:
            # Garantir strings UTF-8 puras — previne falha de codec no Windows
            system = system.encode("utf-8", errors="replace").decode("utf-8")
            user_message = user_message.encode("utf-8", errors="replace").decode("utf-8")

            msg = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user_message}],
            )
            return msg.content[0].text
        except Exception as e:
            return f"❌ Erro ao chamar o LLM: {e}"

    # ──────────────────────────────────────────────
    # RESPOSTAS PARA COMPARAÇÃO
    # ──────────────────────────────────────────────
    def answer_no_context(self, question: str) -> str:
        """Responde sem nenhum contexto adicional."""
        system = (
            "Você é um assistente prestativo. Responda em português de forma clara e objetiva. "
            "Se não souber a resposta, diga isso claramente."
        )
        return self.generate(system, question, max_tokens=600)

    def answer_with_rag(self, question: str, chunks: list[dict]) -> str:
        """Responde com contexto de trechos recuperados (RAG)."""
        context = "\n\n".join(
            f"[Trecho {i+1}]\n{c['text']}" for i, c in enumerate(chunks)
        )
        system = (
            "Você é um assistente preciso. Responda em português com base APENAS nos trechos "
            "fornecidos. Se a informação não estiver nos trechos, diga claramente."
        )
        user = f"Trechos recuperados:\n{context}\n\nPergunta: {question}"
        return self.generate(system, user, max_tokens=600)

    def answer_with_kag(self, question: str, triplets: list[tuple]) -> str:
        """Responde com contexto do subgrafo de conhecimento (KAG)."""
        if not triplets:
            return "Nenhuma relação relevante encontrada no grafo de conhecimento."
        graph_ctx = "\n".join(f"  ({s}) --[{p}]--> ({o})" for s, p, o in triplets[:40])
        system = (
            "Você é um assistente preciso. Responda em português com base APENAS nas relações "
            "do grafo de conhecimento fornecidas. Use as triplas para construir uma resposta "
            "clara e rastreável."
        )
        user = f"Grafo de conhecimento (triplas relevantes):\n{graph_ctx}\n\nPergunta: {question}"
        return self.generate(system, user, max_tokens=600)

    # ──────────────────────────────────────────────
    # EXTRAÇÃO DE TRIPLAS PARA KAG
    # ──────────────────────────────────────────────
    def extract_triplets(self, text: str) -> list[dict]:
        """
        Extrai triplas (sujeito, predicado, objeto) de um texto livre.
        Retorna lista de dicts: [{"sujeito": ..., "predicado": ..., "objeto": ...}]
        """
        if not self.client:
            return []

        # Chunk text if too long
        text_chunk = text[:5000]

        system = (
            "Você é um especialista em extração de grafos de conhecimento. "
            "Retorne sempre JSON válido, sem texto fora do JSON."
        )
        user = f"""Extraia triplas de conhecimento do texto abaixo.
Retorne um array JSON com objetos: [{{"sujeito": "...", "predicado": "...", "objeto": "..."}}]

Regras:
- Extraia 20-50 triplas representando os principais fatos e relações
- Use termos concisos (2-5 palavras por campo)
- Predicados devem ser verbos ou frases verbais (ex: "é criado por", "trabalha em", "faz parte de")
- Use português
- Retorne APENAS o array JSON, sem explicações

Texto:
{text_chunk}"""

        response = self.generate(system, user, max_tokens=3000)
        try:
            match = re.search(r"\[[\s\S]*\]", response)
            if match:
                return json.loads(match.group())
        except Exception:
            pass
        return []
