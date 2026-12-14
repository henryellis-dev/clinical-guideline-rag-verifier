"""Second-stage reranking of the fused candidates.

``LexicalReranker`` (offline) rewards coverage of the question's content terms, exact bigrams and matching
quantities, plus the heading path, which in guidelines is often the most informative text. ``LLMReranker``
asks the model to order candidate ids listwise; ids it invents are dropped and missing ids keep their
first-stage order, so a bad rerank can never remove the only relevant passage.
"""

from __future__ import annotations

import itertools
from typing import Protocol

from pydantic import BaseModel

from .index import Hit
from .llm import Provider
from .text import content, quantities


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]: ...


class LexicalReranker:
    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        q = set(content(query))
        qb = set(itertools.pairwise(content(query)))
        qq = quantities(query)

        def score(h: Hit) -> float:
            body = content(h.chunk.text)
            head = set(content(h.chunk.heading))
            cov = len(q & set(body)) / len(q) if q else 0
            big = len(qb & set(itertools.pairwise(body)))
            return cov + 0.3 * big + 0.2 * len(q & head) / max(len(q), 1) + 0.3 * len(qq & quantities(h.chunk.text)) + 5 * h.score

        return sorted(hits, key=score, reverse=True)[:k]


class _Order(BaseModel):
    ranked_ids: list[str]


class LLMReranker:
    def __init__(self, provider: Provider):
        self.provider = provider

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        listing = "\n\n".join(f"<passage id=\"{h.chunk.id}\">\n{h.chunk.heading}\n{h.chunk.text}\n</passage>" for h in hits)
        order, _ = self.provider.structured(
            "Order the passages by how directly they answer the clinical question. Return passage ids only, most useful first.",
            f"Question: {query}\n\n{listing}", _Order)
        by_id = {h.chunk.id: h for h in hits}
        ranked = [by_id[i] for i in dict.fromkeys(order.ranked_ids) if i in by_id]
        ranked += [h for h in hits if h not in ranked]
        return ranked[:k]
