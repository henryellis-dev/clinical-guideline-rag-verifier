# 0001: Deterministic guards run before the LLM judge

Status: accepted

## Context

LLM-as-a-judge is good at paraphrase and poor at the errors that matter most here. "5 mg" and "10 mg" read as near-identical, and so do two anticoagulants, or a sentence with and without "not". These errors are also the easiest to check exactly.

## Decision

- Every number with its unit, every drug name from a lexicon, and every alphanumeric clinical code in a claim must appear in the cited passages. Otherwise the claim scores 0, whatever the judge says.
- Citations must refer to passages retrieved for this question.
- Overstated strength ("should" over a conditional recommendation) caps the score at 0.5.
- The judge (LLM or offline) decides what remains: paraphrase and partial support.

## Consequences

- Unit conversions ("2 g" for "2000 mg") are rejected. The generation prompt forbids them, and a rejected claim is cheaper than a wrong dose.
- The drug lexicon needs upkeep. In production it is loaded from the formulary, not hard-coded.
