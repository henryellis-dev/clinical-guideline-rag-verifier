"""Embedders. ``HashingEmbedder`` is deterministic and offline (signed feature hashing of unigrams and
bigrams); hosted embedders are drop-in for production indexes."""

from __future__ import annotations

import hashlib
import itertools
import os
from typing import Protocol

import numpy as np

from .text import content


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    name = "hashing-v1"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = content(text)
        for feat in toks + [f"{a}_{b}" for a, b in itertools.pairwise(toks)]:
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)


class BedrockEmbedder:
    """Amazon Titan text embeddings v2 on Bedrock."""

    name = "bedrock-titan-v2"

    def __init__(self, model: str = "amazon.titan-embed-text-v2:0", dim: int = 1024, region: str | None = None):
        import boto3

        self.client = boto3.client("bedrock-runtime", region_name=region or os.environ.get("AWS_REGION", "us-east-1"))
        self.model, self.dim = model, dim

    def embed(self, texts: list[str]) -> np.ndarray:
        import json

        out = []
        for t in texts:
            r = self.client.invoke_model(modelId=self.model, body=json.dumps({"inputText": t, "dimensions": self.dim, "normalize": True}))
            out.append(json.loads(r["body"].read())["embedding"])
        return np.asarray(out, dtype=np.float32)


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536):
        import openai

        self.client, self.model, self.dim = openai.OpenAI(), model, dim

    def embed(self, texts: list[str]) -> np.ndarray:
        r = self.client.embeddings.create(model=self.model, input=texts)
        return np.asarray([d.embedding for d in r.data], dtype=np.float32)
