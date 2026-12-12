"""文字轉向量（P6-1，決策 #2、#75）：本機 Ollama 跑 bge-m3，記憶不出本機。

向量一律存 embed_model，之後換模型時才知道哪些要重算。
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import httpx2

from agent.db.tables import EMBED_DIM

OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embed"
EMBED_MODEL = "bge-m3"


class EmbedError(RuntimeError):
    pass


class Embedder:
    def __init__(self, http: httpx2.AsyncClient | None = None, model: str = EMBED_MODEL,
                 timeout: float = 60, url: str | None = None) -> None:
        self._http = http or httpx2.AsyncClient(timeout=timeout)
        self.model = model
        self.url = url or os.environ.get("OLLAMA_EMBED_URL", OLLAMA_EMBED_URL)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = await self._http.post(self.url, json={"model": self.model, "input": list(texts)})
            resp.raise_for_status()
        except httpx2.HTTPError as exc:
            raise EmbedError(f"Ollama 嵌入失敗：{exc}") from exc
        vectors = resp.json().get("embeddings") or []
        if len(vectors) != len(texts) or any(len(v) != EMBED_DIM for v in vectors):
            raise EmbedError(f"Ollama 回了 {len(vectors)} 個向量，預期 {len(texts)} 個、每個 {EMBED_DIM} 維")
        return vectors

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]
