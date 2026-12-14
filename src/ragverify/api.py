"""Guideline Q&A API (port 8710): answers with verified, cited claims or an explicit abstention."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .app import build


class Ask(BaseModel):
    question: str = Field(min_length=5, max_length=1000)
    population: str | None = "adult"
    specialty: str | None = None
    include_superseded: bool = False


app = FastAPI(title="clinical-guideline-rag-verifier", version="0.1.0")


@lru_cache(maxsize=1)
def pipeline():
    return build()


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask) -> dict:
    flt = {"population": body.population, "specialty": body.specialty, "include_superseded": body.include_superseded}
    return pipeline().ask(body.question, flt).to_dict()


@app.get("/chunks/{chunk_id}")
def get_chunk(chunk_id: str) -> dict:
    c = next((c for c in pipeline().index.chunks if c.id == chunk_id), None)
    if c is None:
        raise HTTPException(404, "no such chunk")
    return {"id": c.id, "citation": c.citation, "text": c.text, "meta": c.meta}


@app.get("/calibration")
def calibration() -> dict:
    t = pipeline().threshold
    return {"lambda": t.lam, "alpha": t.alpha, "n": t.n, "empirical_risk": t.empirical_risk, "true_claim_coverage": t.true_claim_coverage,
            "judge": t.judge}
