"""Wiring: build an index and pipeline from the corpus folder and environment."""

from __future__ import annotations

import os
from pathlib import Path

from .conformal import Threshold, calibrate, load
from .corpus import chunk, load_dir
from .embed import HashingEmbedder
from .index import HybridIndex
from .llm import (
    AnthropicProvider,
    ExtractiveGenerator,
    LexicalJudge,
    LLMGenerator,
    LLMJudge,
    OpenAIProvider,
)
from .pipeline import Pipeline
from .rerank import LexicalReranker, LLMReranker

ROOT = Path(os.environ.get("RAG_HOME", Path(__file__).resolve().parents[2]))


def components(mode: str | None = None):
    mode = mode or os.environ.get("RAG_PROVIDER", "offline")
    if mode == "offline":
        return LexicalReranker(), ExtractiveGenerator(), LexicalJudge()
    provider = {"anthropic": AnthropicProvider, "openai": OpenAIProvider}[mode]()
    return LLMReranker(provider), LLMGenerator(provider), LLMJudge(provider)


def build(corpus: Path | None = None, mode: str | None = None, threshold: Threshold | None = None, alpha: float = 0.05) -> Pipeline:
    chunks = [c for g in load_dir(corpus or ROOT / "corpus") for c in chunk(g)]
    embedder = HashingEmbedder()
    index = HybridIndex(chunks, embedder)
    reranker, generator, judge = components(mode)
    if threshold is None:
        path = ROOT / "evals" / f"threshold-{type(judge).__name__}.json"
        threshold = load(path) if path.exists() else calibrate(chunks, judge, alpha)
    return Pipeline(index, reranker, generator, judge, threshold)
