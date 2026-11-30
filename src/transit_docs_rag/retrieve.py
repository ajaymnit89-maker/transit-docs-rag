"""Find the chunks most relevant to a question.

Three methods, compared in the eval:
  bm25    keyword match (good for exact terms like "§ 37.131" or "$395,925")
  dense   embedding similarity with a small local model (good for paraphrases)
  hybrid  both lists merged with reciprocal rank fusion
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from transit_docs_rag.ingest import ROOT, load_chunks

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 33M params, runs on CPU, no API key
EMBEDDINGS = ROOT / "data" / "embeddings.npy"
METHODS = ("bm25", "dense", "hybrid")
RRF_K = 60  # standard constant from the RRF paper


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


class Retriever:
    def __init__(self, chunks: list[dict] | None = None, embeddings_path: Path = EMBEDDINGS):
        self.chunks = chunks or load_chunks()
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self._embeddings_path = embeddings_path
        self._vectors = None

    @property
    def vectors(self) -> np.ndarray:
        if self._vectors is None:
            if self._embeddings_path.exists():
                self._vectors = np.load(self._embeddings_path)
            else:
                self._vectors = _embed([c["text"] for c in self.chunks])
                np.save(self._embeddings_path, self._vectors)
            assert len(self._vectors) == len(self.chunks), "stale embeddings: delete data/embeddings.npy"
        return self._vectors

    def bm25_ranking(self, query: str) -> list[int]:
        return list(np.argsort(-self.bm25.get_scores(tokenize(query))))

    def dense_ranking(self, query: str) -> list[int]:
        q = _embed([query], query=True)[0]
        return list(np.argsort(-(self.vectors @ q)))

    def search(self, query: str, k: int = 6, method: str = "hybrid") -> list[dict]:
        if method == "bm25":
            ranking = self.bm25_ranking(query)
        elif method == "dense":
            ranking = self.dense_ranking(query)
        elif method == "hybrid":
            ranking = rrf([self.bm25_ranking(query), self.dense_ranking(query)])
        else:
            raise ValueError(f"method must be one of {METHODS}")
        return [self.chunks[i] for i in ranking[:k]]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank) over the lists."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding
    return TextEmbedding(EMBED_MODEL)


def _embed(texts: list[str], query: bool = False) -> np.ndarray:
    model = _model()
    vecs = model.query_embed(texts) if query else model.passage_embed(texts)
    v = np.array(list(vecs), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)
