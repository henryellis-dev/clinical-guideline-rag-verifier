"""retrieve -> rerank -> generate -> verify -> (one revision) -> release by threshold -> answer or abstain."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .conformal import Threshold
from .corpus import Chunk
from .index import HybridIndex
from .verify import Claim, verify

ABSTAIN = "The current guidelines in this library do not support an answer to this question. Please consult the full guideline or a specialist."


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    released: list[Claim]
    withheld: list[Claim]
    sources: list[dict]
    threshold: float
    trace: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"question": self.question, "answer": self.text, "abstained": self.abstained,
                "released": [c.to_dict() for c in self.released], "withheld": [c.to_dict() for c in self.withheld],
                "sources": self.sources, "threshold": self.threshold, "trace": self.trace}


class Pipeline:
    def __init__(self, index: HybridIndex, reranker, generator, judge, threshold: Threshold, k_retrieve: int = 12, k_context: int = 4,
                 min_released: int = 1):
        self.index, self.reranker, self.generator, self.judge = index, reranker, generator, judge
        self.threshold, self.k_retrieve, self.k_context, self.min_released = threshold, k_retrieve, k_context, min_released

    def ask(self, question: str, flt: dict | None = None) -> Answer:
        trace: list[dict] = []

        def span(name: str, t0: float, **kw) -> None:
            trace.append({"stage": name, "ms": round((time.perf_counter() - t0) * 1000, 2), **kw})

        t = time.perf_counter()
        hits = self.index.search(question, k=self.k_retrieve, flt=flt)
        span("retrieve", t, candidates=len(hits), ids=[h.chunk.id for h in hits])
        t = time.perf_counter()
        top = self.reranker.rerank(question, hits, self.k_context)
        span("rerank", t, ids=[h.chunk.id for h in top])
        labels: dict[str, Chunk] = {f"c{i}": h.chunk for i, h in enumerate(top, 1)}
        contexts = [(cid, f"{c.heading}\n{c.text}") for cid, c in labels.items()]

        t = time.perf_counter()
        draft, usage = self.generator.generate(question, contexts)
        span("generate", t, statements=len(draft.statements), input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
        t = time.perf_counter()
        claims = verify(draft, labels, self.judge)
        lam = self.threshold.lam
        failing = [c for c in claims if c.score < lam]
        if failing and not draft.abstain:
            feedback = "These statements are not supported by the passages; remove or correct them: " + " | ".join(
                f"{c.text} ({'; '.join(c.reasons)})" for c in failing)
            revised, u2 = self.generator.generate(question, contexts, feedback=feedback)
            revised_claims = verify(revised, labels, self.judge)
            if sum(c.score >= lam for c in revised_claims) >= sum(c.score >= lam for c in claims):
                draft, claims = revised, revised_claims
            span("revise", t, input_tokens=u2.input_tokens, output_tokens=u2.output_tokens)
        span("verify", t, claims=len(claims), lam=lam)

        released = [c for c in claims if c.score >= lam]
        withheld = [c for c in claims if c.score < lam]
        abstained = draft.abstain or len(released) < self.min_released
        used = {cid for c in released for cid in c.citations}
        text = ABSTAIN if abstained else " ".join(f"{c.text} [{', '.join(c.citations)}]" for c in released)
        sources = [{"id": cid, "chunk_id": ch.id, "citation": ch.citation, "strength": ch.meta.get("strength"), "evidence": ch.meta.get("evidence"),
                    "effective": ch.meta.get("effective")} for cid, ch in labels.items() if cid in used]
        return Answer(question, text, abstained, [] if abstained else released, withheld if not abstained else claims, sources, lam, trace)
