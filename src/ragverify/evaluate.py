"""Ragas-style evaluation on gold questions, plus an adversarial faithfulness test.

* retrieval: context recall@k (gold chunks in the final context) and MRR;
* answers: correctness (required terms present, outdated values absent), faithfulness (share of released
  claims labelled supported), citation precision (cited passages that are gold);
* abstention: unanswerable questions must abstain; answerable ones should not;
* adversarial: a wrapper corrupts one drafted statement per question (dose, threshold, polarity or drug);
  the metric is the share of corrupted claims that were still released. It must stay at or below alpha.
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml

from .conformal import corrupt
from .llm import Draft, Statement
from .pipeline import Pipeline


def load_questions(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text())


class CorruptingGenerator:
    """Wraps a generator and corrupts its first statement: a hallucination we know the location of."""

    def __init__(self, inner, seed: int = 5):
        self.inner, self.rng, self.corrupted = inner, random.Random(seed), []

    def generate(self, question, contexts, feedback=None):
        draft, usage = self.inner.generate(question, contexts, feedback)
        if not draft.statements or feedback:
            return draft, usage
        first = draft.statements[0]
        bad = corrupt(first.text, self.rng)
        if bad is None or bad == first.text:
            return draft, usage
        self.corrupted.append(bad)
        return Draft(statements=[Statement(text=bad, citations=first.citations), *draft.statements[1:]]), usage


def run(pipe: Pipeline, questions: list[dict]) -> dict:
    recall, rr, correct, faithful, released_total, cite_ok, cite_total = [], [], [], 0, 0, 0, 0
    abst_tp = abst_fp = abst_fn = 0
    for q in questions:
        ans = pipe.ask(q["question"])
        answerable = q.get("answerable", True)
        ctx = next(s["ids"] for s in ans.trace if s["stage"] == "rerank")
        if answerable:
            hit_ranks = [i for i, cid in enumerate(ctx) if any(g in cid for g in q["gold"])]
            recall.append(1.0 if hit_ranks else 0.0)
            rr.append(1 / (hit_ranks[0] + 1) if hit_ranks else 0.0)
            text = ans.text.lower()
            ok = not ans.abstained and all(t.lower() in text for t in q.get("must_include", [])) and \
                not any(t.lower() in text for t in q.get("must_not_include", []))
            correct.append(1.0 if ok else 0.0)
            abst_fp += ans.abstained
        else:
            abst_tp += ans.abstained
            abst_fn += not ans.abstained
        released_total += len(ans.released)
        faithful += sum(c.label == "supported" for c in ans.released)
        for s in ans.sources:
            cite_total += 1
            cite_ok += any(g in s["chunk_id"] for g in q.get("gold", []))
    def mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "questions": len(questions), "context_recall": mean(recall), "mrr": mean(rr), "answer_correctness": mean(correct),
        "faithfulness": round(faithful / released_total, 4) if released_total else None,
        "citation_precision": round(cite_ok / cite_total, 4) if cite_total else None,
        "abstain_recall_unanswerable": round(abst_tp / (abst_tp + abst_fn), 4) if abst_tp + abst_fn else None,
        "false_abstentions": abst_fp, "threshold": pipe.threshold.lam, "alpha": pipe.threshold.alpha,
    }


def adversarial(pipe: Pipeline, questions: list[dict]) -> dict:
    gen = CorruptingGenerator(pipe.generator)
    adv = Pipeline(pipe.index, pipe.reranker, gen, pipe.judge, pipe.threshold, pipe.k_retrieve, pipe.k_context)
    leaked = 0
    for q in questions:
        before = len(gen.corrupted)
        ans = adv.ask(q["question"])
        if len(gen.corrupted) > before and any(c.text in gen.corrupted[-1] or gen.corrupted[-1] in c.text for c in ans.released):
            leaked += 1
    n = len(gen.corrupted)
    return {"corrupted_statements": n, "released_after_corruption": leaked, "leak_rate": round(leaked / n, 4) if n else None}
