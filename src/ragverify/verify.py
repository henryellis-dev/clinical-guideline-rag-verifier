"""Claim-level verification of a drafted answer.

1. Each statement is split into atomic claims (sentences, then ``;``-separated clauses).
2. A claim may only cite passages that were retrieved for this question: any other id is a fabricated
   citation and the claim scores 0.
3. Quantity and entity guards: every number+unit, drug name and alphanumeric code (CHA2DS2-VASc, SGLT2)
   in the claim must appear in a cited passage. These run before the judge and cannot be argued with:
   wrong doses, thresholds and drugs are the errors that harm patients.
4. Strength guard: "must/always/should" over a conditional or weak recommendation is overstated.
5. The judge (LLM or offline) scores entailment against the cited passages; contradicted scores 0.

The resulting score per claim is what the conformal threshold (``conformal.py``) acts on.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .corpus import Chunk
from .llm import Draft
from .text import entities, quantities, sentences

STRONG_WORDS = re.compile(r"\b(must|always|should|is required|is recommended)\b", re.IGNORECASE)


@dataclass
class Claim:
    text: str
    citations: list[str]
    score: float
    label: str
    reasons: list[str]
    evidence_quote: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def decompose(text: str) -> list[str]:
    out = []
    for s in sentences(text):
        out += [p.strip(" ;") for p in s.split("; ") if len(p.strip()) > 3]
    return out


def verify(draft: Draft, cited: dict[str, Chunk], judge) -> list[Claim]:
    claims: list[Claim] = []
    for st in draft.statements:
        for text in decompose(st.text):
            reasons = []
            known = [cited[c] for c in st.citations if c in cited]
            if len(known) < len(st.citations):
                reasons.append(f"cites passages that were not retrieved: {sorted(set(st.citations) - set(cited))}")
            if not known:
                claims.append(Claim(text, st.citations, 0.0, "unsupported", reasons or ["no citation"]))
                continue
            evidence = "\n".join(f"{c.heading}\n{c.text}" for c in known)   # exactly what the generator was shown
            if missing := quantities(text) - quantities(evidence):
                reasons.append(f"quantities not in the cited passages: {sorted(missing)}")
            if foreign := entities(text) - entities(evidence):
                reasons.append(f"drugs or codes not in the cited passages: {sorted(foreign)}")
                missing = missing | foreign
            strengths = [c.meta["strength"] for c in known if c.meta.get("strength")]
            overstated = bool(STRONG_WORDS.search(text) and strengths and all(x in ("conditional", "weak") for x in strengths))
            if overstated:
                reasons.append("states a conditional recommendation as a strong one")
            v = judge.judge(text, evidence)
            if v.label == "contradicted":
                reasons.append("contradicted by the cited passage")
            elif v.label == "neutral":
                reasons.append("not stated by the cited passage")
            fabricated = len(known) < len(st.citations)
            score = 0.0 if missing or fabricated or v.label == "contradicted" else v.score
            if overstated:
                score = min(score, 0.5)
            label = "contradicted" if missing or v.label == "contradicted" else ("supported" if not reasons else "unsupported")
            claims.append(Claim(text, st.citations, round(score, 4), label, reasons, v.evidence_quote))
    return claims
