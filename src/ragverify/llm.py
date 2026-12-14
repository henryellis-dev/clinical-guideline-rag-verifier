"""Providers for structured generation and judging, plus deterministic offline stand-ins.

Hosted providers force structured output (Anthropic: a single forced tool call with the Pydantic schema;
OpenAI: JSON-schema response format). ``ExtractiveGenerator`` and ``LexicalJudge`` implement the same
roles without a model so the whole pipeline, its metrics and its calibration run in CI.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, Field

from .text import content, entities, polarity, quantities, sentences

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


class Provider(Protocol):
    name: str

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None, client: object | None = None, max_tokens: int = 8000):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.max_tokens = client, max_tokens
        self.model = model or os.environ.get("RAG_MODEL", "claude-opus-5-5")

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]:
        tool = {"name": "respond", "description": "Return the structured response.", "input_schema": schema.model_json_schema()}
        msg = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                          messages=[{"role": "user", "content": user}], tools=[tool],
                                          tool_choice={"type": "tool", "name": "respond"})
        block = next(b for b in msg.content if b.type == "tool_use")
        return schema.model_validate(block.input), Usage(msg.usage.input_tokens, msg.usage.output_tokens)


class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str | None = None):
        import openai

        self.client, self.model = openai.OpenAI(), model or os.environ.get("RAG_OPENAI_MODEL", "gpt-4.1")

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]:
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}})
        return schema.model_validate(json.loads(r.choices[0].message.content)), Usage(r.usage.prompt_tokens, r.usage.completion_tokens)


# -- roles ------------------------------------------------------------------------------------------
class Statement(BaseModel):
    text: str
    citations: list[str] = Field(description="ids of the passages (c1, c2, ...) that state this")


class Draft(BaseModel):
    statements: list[Statement]
    abstain: bool = False
    reason: str | None = None


class Verdict(BaseModel):
    label: Literal["entailed", "contradicted", "neutral"]
    score: float = Field(ge=0, le=1, description="how fully the evidence states the claim")
    evidence_quote: str | None = None


GEN_SYSTEM = (
    "You answer clinicians' questions using only the guideline passages provided. Every statement must cite the passage ids that "
    "state it. Copy doses, thresholds and intervals exactly; never convert units or combine numbers. Keep the recommendation's "
    "strength (\"should\" for strong, \"may consider\" for conditional). If the passages do not answer the question, set abstain."
)
JUDGE_SYSTEM = (
    "Decide whether the evidence states the claim. entailed: the evidence says it, including every number and qualifier. "
    "contradicted: the evidence says otherwise. neutral: the evidence does not say it. Quote the sentence you relied on."
)


class LLMGenerator:
    def __init__(self, provider: Provider):
        self.provider = provider

    def generate(self, question: str, contexts: list[tuple[str, str]], feedback: str | None = None) -> tuple[Draft, Usage]:
        passages = "\n\n".join(f'<passage id="{cid}">\n{text}\n</passage>' for cid, text in contexts)
        user = f"Question: {question}\n\n{passages}" + (f"\n\nRevise: {feedback}" if feedback else "")
        return self.provider.structured(GEN_SYSTEM, user, Draft)


class LLMJudge:
    def __init__(self, provider: Provider):
        self.provider = provider

    def judge(self, claim: str, evidence: str) -> Verdict:
        v, _ = self.provider.structured(JUDGE_SYSTEM, f"Claim: {claim}\n\nEvidence:\n{evidence}", Verdict)
        return v


class ExtractiveGenerator:
    """Offline: the best-matching sentences of the top passages, verbatim, each citing its passage."""

    def __init__(self, max_statements: int = 3, min_overlap: int = 2):
        self.max_statements, self.min_overlap = max_statements, min_overlap

    def generate(self, question: str, contexts: list[tuple[str, str]], feedback: str | None = None) -> tuple[Draft, Usage]:
        q = set(content(question))
        scored = []
        for rank, (cid, text) in enumerate(contexts):
            body = text.split("\n", 1)[-1]          # the first line is the heading path
            for s in sentences(body):
                ov = len(q & set(content(s)))
                if ov >= self.min_overlap:
                    scored.append((ov - 0.1 * rank, s, cid))
        scored.sort(key=lambda x: -x[0])
        best = scored[0][0] if scored else 0
        picked, seen = [], set()
        for ov, s, cid in scored:
            if ov < best - 1:                         # only sentences nearly as on-topic as the best one
                break
            if s not in seen:
                picked.append(Statement(text=s, citations=[cid]))
                seen.add(s)
            if len(picked) == self.max_statements:
                break
        return Draft(statements=picked, abstain=not picked, reason=None if picked else "no passage overlaps the question"), Usage()


class LexicalJudge:
    """Offline NLI stand-in: best evidence sentence by content coverage; quantity and polarity must agree."""

    def judge(self, claim: str, evidence: str) -> Verdict:
        c = set(content(claim))
        if not c:
            return Verdict(label="neutral", score=0.0)
        best, cov = None, 0.0
        for s in sentences(evidence):
            v = len(c & set(content(s))) / len(c)
            if v > cov:
                best, cov = s, v
        if best is None:
            return Verdict(label="neutral", score=0.0)
        if not quantities(claim) <= quantities(best):
            return Verdict(label="contradicted" if quantities(best) else "neutral", score=0.0, evidence_quote=best)
        if not entities(claim) <= entities(evidence):
            return Verdict(label="contradicted", score=0.0, evidence_quote=best)
        if polarity(claim) != polarity(best):
            return Verdict(label="contradicted", score=0.0, evidence_quote=best)
        return Verdict(label="entailed" if cov >= 0.8 else "neutral", score=round(cov, 4), evidence_quote=best)
