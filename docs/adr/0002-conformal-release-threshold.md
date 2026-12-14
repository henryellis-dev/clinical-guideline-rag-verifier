# 0002: The release threshold comes from conformal risk control, not a hand-picked number

Status: accepted

## Context

Every verifier yields a support score, and every system picks a cut-off such as 0.7. A hand-picked threshold says nothing about how often a false claim gets through. It also goes stale silently when the judge, model or prompt changes.

## Decision

- The threshold is the smallest λ satisfying the conformal risk control bound for the loss "released and false". It is computed on a calibration set of true passage sentences and controlled corruptions, scored by the production verifier.
- The calibration record (λ, α, n, empirical risk, true-claim coverage, judge) is stored per judge. The service reports it at `/calibration`.
- The eval includes an adversarial test that injects corruptions into drafts. Its leak rate must stay at or below α.

## Consequences

- The guarantee holds for claims exchangeable with the calibration set, i.e. corruptions of the kind generated. Novel error types are covered by the deterministic guards, not by the bound.
- Coverage is the price, and it is reported next to the guarantee. A stricter α withholds more true claims, and teams can see that trade-off.
