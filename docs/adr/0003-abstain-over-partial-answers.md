# 0003: Abstain rather than answer from weak support; never answer from superseded versions

Status: accepted

## Context

A clinician reading a confident answer does not see the retrieval scores behind it. Two failures look like normal answers:
- an answer built from loosely related passages;
- an answer from last year's guideline.

## Decision

- Superseded versions are excluded at retrieval time (metadata filter), not by a ranking penalty.
- An answer is released only from claims at or above λ. If none remain after one revision, the response is a fixed abstention message that points to the full guideline.
- Withheld claims, with their reasons, are returned in the response for audit, but never in the answer text.

## Consequences

- Some answerable questions abstain when the generator paraphrases too freely. That cost appears in the eval as false abstentions, and the fix belongs in the prompt or the judge, not the threshold.
