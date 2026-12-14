import numpy as np

from ragverify.embed import HashingEmbedder
from ragverify.index import BM25, HybridIndex
from ragverify.text import content, entities, polarity, quantities, stem


def test_text_helpers_keep_clinical_quantities_and_codes():
    assert {"130/80mmhg", "2.5mg"} <= quantities("below 130/80 mmHg; 2.50 mg twice daily")
    assert "30ml/min/1.73m2" in quantities("eGFR below 30 mL/min/1.73 m2")
    assert {"cha2ds2-vasc", "apixaban"} <= entities("CHA2DS2-VASc of 2, start apixaban")
    assert polarity("not yet confirmed, without shock") == 2 and polarity("yet confirmed, without shock") == 1
    assert stem("starting") == stem("started") == "start"
    assert "the" not in content("the target")


def test_recommendations_are_chunked_whole_with_grade(chunks):
    rec = next(c for c in chunks if c.id == "htn@2024.1:treatment-targets:rec-2.1")
    assert rec.meta["strength"] == "strong" and rec.meta["evidence"] == "A"
    assert rec.text.startswith("Recommendation 2.1") and "130/80" in rec.text
    assert rec.citation.endswith("Treatment targets > Rec 2.1")


def test_superseded_versions_are_filtered_unless_asked(chunks):
    idx = HybridIndex(chunks, HashingEmbedder())
    q = "blood pressure treatment target for most adults with hypertension"
    assert all(h.chunk.version != "2019.2" for h in idx.search(q, k=10))
    assert any(h.chunk.version == "2019.2" for h in idx.search(q, k=10, flt={"include_superseded": True}))
    assert idx.search(q, flt={"population": "paediatric"}) == []


def test_hybrid_fusion_uses_both_rankers(chunks):
    idx = HybridIndex(chunks, HashingEmbedder())
    top = idx.search("apixaban dose reduction", k=3)
    assert "apixaban-dosing" in top[0].chunk.id
    assert top[0].bm25_rank is not None and top[0].dense_rank is not None


def test_bm25_prefers_rare_terms():
    bm = BM25([["sepsis", "lactate"], ["sepsis", "fluid"], ["sepsis", "fluid"]])
    s = bm.scores(["lactate"])
    assert s[0] > 0 and s[1] == 0


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(256)
    a, b = e.embed(["metformin dose"]), e.embed(["metformin dose"])
    assert np.allclose(a, b) and abs(np.linalg.norm(a) - 1) < 1e-5
