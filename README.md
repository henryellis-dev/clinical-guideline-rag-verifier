# clinical-guideline-rag-verifier

A guideline question-answering service for clinicians. Each claim in an answer is checked against the passage it cites before it is released, and the release threshold carries a statistical guarantee.

RAG answers in medicine fail in specific ways:
- a wrong dose or threshold;
- a swapped drug;
- a dropped "not";
- a superseded guideline version;
- a conditional recommendation presented as a firm one;
- a citation that does not say what the sentence claims.

This project treats each of these as something to detect and measure, not something to prompt away.

```
question ─► hybrid retrieval (BM25 + dense, RRF, metadata filters) ─► rerank ─► generate (cited statements)
              │                                                                      │
              └─ superseded versions and wrong populations filtered out              ▼
                                                     verify each atomic claim: citation exists · quantities · drugs/codes
                                                     · polarity · recommendation strength · entailment judge
                                                                      │  one revision with the failures as feedback
                                                                      ▼
                                    release claims with score ≥ λ (conformal risk control) ─► answer, or abstain
```

## Retrieval

- **Structure-aware chunking.** Each recommendation block is kept whole, with its strength and evidence grade as metadata. Narrative sections are windowed with overlap. Chunk ids are stable per section, and every chunk carries its heading path, so a citation reads like `Adult Hypertension Management v2024.1 > Treatment targets > Rec 2.1`.
- **Hybrid search.** BM25 matches exact clinical terms and numbers; dense vectors match paraphrases. The two are fused with Reciprocal Rank Fusion, so neither score needs calibrating.
  - Dense side: `HashingEmbedder` offline, or Titan on Bedrock / OpenAI.
  - Index: in memory, or Pinecone with the same metadata filters pushed down.
- **Filters run before ranking.** Superseded guideline versions are excluded unless explicitly asked for, and population and specialty filters apply as well.
- **Reranking.** Lexical coverage, bigram and quantity overlap offline; listwise LLM ordering otherwise. Ids the LLM invents are dropped, and passages it leaves out keep their first-stage position.

## Verification (`verify.py`)

Each drafted statement is split into atomic claims. Each claim then goes through these checks:

| check | failure means |
|---|---|
| it cites only passages retrieved for this question | fabricated citation → score 0 |
| every number + unit appears in the cited passages | wrong dose or threshold → score 0 |
| every drug name and code (CHA2DS2-VASc, SGLT2) appears in them | swapped drug or criterion → score 0 |
| entailment judge (LLM, or offline lexical) | contradicted → score 0; partial → its coverage |
| strength: "should" / "must" over a conditional recommendation | overstated → score capped at 0.5 |

Claims below the threshold trigger one revision, with the failures sent back as feedback. If nothing is supported after that, the service abstains with a fixed message.

## The release threshold has a guarantee (`conformal.py`)

The threshold λ is chosen by **conformal risk control** (Angelopoulos et al., 2022), using a loss that is 1 when a released claim is false:

> λ̂ = min { λ : (n·R̂(λ) + 1)/(n + 1) ≤ α }  ⇒  E[claim is released and false] ≤ α

The calibration set uses true claims (passage sentences) and controlled corruptions of them (a changed dose or threshold, a flipped negation, a swapped drug), scored by the same verifier that runs in production. Each calibration records λ, α, n, the empirical risk and the **coverage of true claims**, which is the cost of the guarantee. Changing the judge, model or prompt requires recalibration (`ragverify calibrate`). Thresholds are stored per judge in `evals/threshold-<judge>.json`.

## Evaluation (`ragverify eval`)

Ragas-style metrics on the gold set (`evals/questions.yaml`):
- context recall@k and MRR;
- answer correctness: required terms present and superseded values absent;
- faithfulness and citation precision;
- abstention on unanswerable questions.

There is also an **adversarial faithfulness** test. A wrapper corrupts one drafted statement per question, and the leak rate (corrupted claims still released) must stay at or below α. CI fails on correctness, abstention or leak-rate regressions. A manual job recalibrates and evaluates with the real model.

Offline (extractive generator, lexical judge) on the synthetic corpus:

| metric | value |
|---|---|
| context recall | 1.0 |
| answer correctness | 1.0 |
| abstention on unanswerable questions | 1.0 |
| adversarial leak rate | 0 / 15 |
| true-claim coverage at α = 0.05 | 1.0 |

These numbers check the pipeline, not a model. An extractive generator is close to faithful by construction. The figures that matter are the model run's leak rate and coverage at the recalibrated λ.

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
ragverify ask "When is the apixaban dose reduced?"
ragverify calibrate --alpha 0.05
ragverify eval
RAG_PROVIDER=anthropic ragverify calibrate && RAG_PROVIDER=anthropic ragverify eval   # needs ANTHROPIC_API_KEY
ragverify serve        # :8710  POST /ask · GET /chunks/{id} · GET /calibration
pytest -q
```

## Corpus

`corpus/` contains **synthetic** guideline documents. They are written in the structure of real guidelines (versioned, graded recommendations) and include a superseded version as a trap. They are **not clinical guidance**. A deployment mounts the organisation's licensed library at `/app/corpus` and re-runs calibration.

## Layout

```
src/ragverify/  text, corpus (chunking), embed, index (BM25, hybrid, Pinecone), rerank, llm (providers + offline roles),
                verify, conformal, pipeline, evaluate, app, api, cli
corpus/         synthetic guidelines (one superseded version)
evals/          gold questions, calibrated thresholds
docs/adr/       design decisions
```
