import numpy as np

from ragverify.conformal import calibrate, corrupt, crc
from ragverify.llm import Draft, LexicalJudge, Statement
from ragverify.verify import decompose, verify


def _verify(text, chunk, cites=("c1",)):
    return verify(Draft(statements=[Statement(text=text, citations=list(cites))]), {"c1": chunk}, LexicalJudge())


def _chunk(chunks, cid):
    return next(c for c in chunks if c.id == cid)


def test_verbatim_claim_is_supported(chunks):
    c = _chunk(chunks, "af@2024.2:anticoagulation-apixaban-dosing:0")
    [cl] = _verify("The standard apixaban dose is 5 mg twice daily.", c)
    assert cl.label == "supported" and cl.score == 1.0


def test_wrong_dose_wrong_drug_and_flipped_negation_score_zero(chunks):
    c = _chunk(chunks, "af@2024.2:anticoagulation-apixaban-dosing:0")
    assert _verify("The standard apixaban dose is 10 mg twice daily.", c)[0].score == 0.0
    assert _verify("The standard rivaroxaban dose is 5 mg twice daily.", c)[0].score == 0.0
    w = _chunk(chunks, "af@2024.2:anticoagulation-warfarin:0")
    assert _verify("Aspirin should be used as an alternative to anticoagulation for stroke prevention.", w)[0].label == "contradicted"


def test_fabricated_citation_scores_zero(chunks):
    c = _chunk(chunks, "af@2024.2:anticoagulation-apixaban-dosing:0")
    [cl] = _verify("The standard apixaban dose is 5 mg twice daily.", c, cites=("c1", "c9"))
    assert cl.score == 0.0 and "not retrieved" in cl.reasons[0]


def test_overstating_a_conditional_recommendation_is_capped(chunks):
    c = _chunk(chunks, "htn@2024.1:treatment-targets:rec-2.2")
    [cl] = _verify("In adults aged 80 years or older with frailty, a target below 140/90 mmHg should always be used.", c)
    assert cl.score <= 0.5 and any("conditional" in r for r in cl.reasons)


def test_decompose_splits_clauses():
    assert decompose("A is 5 mg; B is 10 mg. C follows.") == ["A is 5 mg", "B is 10 mg.", "C follows."]


def test_crc_bound_holds_on_its_own_terms():
    rng = np.random.default_rng(0)
    s = np.concatenate([rng.uniform(0.6, 1, 400), rng.uniform(0, 0.9, 100)])
    f = np.concatenate([np.zeros(400, bool), np.ones(100, bool)])
    lam, risk = crc(s, f, alpha=0.05)
    assert (len(s) * risk + 1) / (len(s) + 1) <= 0.05
    smaller = s[s < lam]
    if len(smaller):
        below = smaller.max()
        assert (len(s) * np.mean((s >= below) & f) + 1) / (len(s) + 1) > 0.05


def test_corrupt_always_changes_the_text():
    import random

    rng = random.Random(1)
    for s in ["The target INR is 2.0 to 3.0.", "Metformin should be stopped.", "Aspirin should not be used."]:
        out = corrupt(s, rng)
        assert out is None or out != s


def test_calibration_releases_true_claims_and_bounds_false_ones(chunks):
    t = calibrate(chunks, LexicalJudge(), alpha=0.05)
    assert t.n > 40 and t.true_claim_coverage >= 0.9 and (t.n * t.empirical_risk + 1) / (t.n + 1) <= 0.05
