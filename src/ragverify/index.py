"""Hybrid retrieval: BM25 and dense vectors fused with Reciprocal Rank Fusion, filtered by metadata.

* BM25 catches exact clinical terms and numbers ("eGFR", "CHA2DS2-VASc", "lactate 4") that embeddings blur;
  dense vectors catch paraphrase ("blood thinner" for anticoagulant).
* RRF (score = sum 1/(k + rank)) fuses ranks rather than raw scores, so neither scorer needs calibrating.
* Filters run before fusion: superseded guideline versions are excluded by default (the commonest way a
  guideline assistant gives an outdated answer), and a population filter keeps paediatric guidance out of
  adult questions.
* ``PineconeStore`` replaces the in-memory dense side in production; the filter is passed through as a
  Pinecone metadata filter.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .corpus import Chunk
from .embed import Embedder
from .text import content


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for t in query:
                f = tf.get(t)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return s


def _match(chunk: Chunk, flt: dict) -> bool:
    m = chunk.meta
    if not flt.get("include_superseded") and m.get("superseded"):
        return False
    if (pop := flt.get("population")) and m.get("population") and pop not in m["population"]:
        return False
    return not ((spec := flt.get("specialty")) and m.get("specialty") != spec)


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, rrf_k: int = 60):
        self.chunks, self.embedder, self.rrf_k = chunks, embedder, rrf_k
        self.bm25 = BM25([content(f"{c.heading} {c.text}") for c in chunks])
        self.vectors = embedder.embed([f"{c.heading}. {c.text}" for c in chunks])

    def search(self, query: str, k: int = 8, flt: dict | None = None, pool: int = 30) -> list[Hit]:
        flt = flt or {}
        allowed = np.array([_match(c, flt) for c in self.chunks])
        if not allowed.any():
            return []
        bm = np.where(allowed, self.bm25.scores(content(query)), -np.inf)
        dn = np.where(allowed, self.vectors @ self.embedder.embed([query])[0], -np.inf)
        bm_rank = {int(i): r for r, i in enumerate(np.argsort(-bm)[:pool]) if bm[i] > 0}
        dn_rank = {int(i): r for r, i in enumerate(np.argsort(-dn)[:pool]) if np.isfinite(dn[i])}
        fused = {i: sum(1 / (self.rrf_k + r + 1) for r in (bm_rank.get(i), dn_rank.get(i)) if r is not None)
                 for i in set(bm_rank) | set(dn_rank)}
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(self.chunks[i], round(fused[i], 6), bm_rank.get(i), dn_rank.get(i)) for i in top]


class PineconeStore:
    """Dense side on Pinecone (serverless). Metadata mirrors ``Chunk.meta`` so filters push down."""

    def __init__(self, index_name: str, embedder: Embedder, namespace: str = "guidelines"):
        import os

        from pinecone import Pinecone

        self.index = Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(index_name)
        self.embedder, self.namespace = embedder, namespace

    def upsert(self, chunks: list[Chunk], batch: int = 100) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            vecs = self.embedder.embed([f"{c.heading}. {c.text}" for c in part])
            self.index.upsert(namespace=self.namespace, vectors=[
                {"id": c.id, "values": v.tolist(), "metadata": {"guideline_id": c.guideline_id, "version": c.version, "heading": c.heading,
                                                               "superseded": bool(c.meta.get("superseded")), "population": c.meta.get("population", []),
                                                               "specialty": c.meta.get("specialty", "")}}
                for c, v in zip(part, vecs, strict=True)])

    def query(self, text: str, k: int, flt: dict) -> list[tuple[str, float]]:
        f: dict = {}
        if not flt.get("include_superseded"):
            f["superseded"] = {"$eq": False}
        if pop := flt.get("population"):
            f["population"] = {"$in": [pop]}
        r = self.index.query(namespace=self.namespace, vector=self.embedder.embed([text])[0].tolist(), top_k=k, filter=f or None,
                             include_metadata=False)
        return [(m["id"], m["score"]) for m in r["matches"]]
