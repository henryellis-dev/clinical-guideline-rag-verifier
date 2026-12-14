from fastapi.testclient import TestClient

from ragverify.evaluate import adversarial, load_questions, run
from ragverify.llm import Draft, Statement, Usage
from ragverify.pipeline import ABSTAIN, Pipeline

from .conftest import ROOT


def test_answer_cites_current_guideline_not_superseded(pipe):
    a = pipe.ask("What blood pressure target is recommended for most adults with hypertension?")
    assert not a.abstained and "130/80" in a.text and "140/90 mmHg." not in a.text
    assert all("2024.1" in s["chunk_id"] for s in a.sources)
    assert a.sources[0]["strength"] == "strong"


def test_unanswerable_question_abstains(pipe):
    a = pipe.ask("What is the maximum dose of ibuprofen in pregnancy?")
    assert a.abstained and a.text == ABSTAIN and a.released == []


class Hallucinator:
    """Always drafts a wrong dose; the revision repeats it: nothing true can be released."""

    def generate(self, question, contexts, feedback=None):
        return Draft(statements=[Statement(text="The standard apixaban dose is 10 mg twice daily.", citations=["c1"])]), Usage(10, 5)


def test_persistent_hallucination_is_withheld_and_traced(pipe):
    p = Pipeline(pipe.index, pipe.reranker, Hallucinator(), pipe.judge, pipe.threshold)
    a = p.ask("What is the standard apixaban dose?")
    assert a.abstained and a.withheld[0].label == "contradicted"
    assert [s["stage"] for s in a.trace] == ["retrieve", "rerank", "generate", "revise", "verify"]


def test_eval_metrics_and_adversarial_leak(pipe):
    qs = load_questions(ROOT / "evals" / "questions.yaml")
    res = run(pipe, qs)
    assert res["context_recall"] >= 0.9 and res["answer_correctness"] >= 0.8 and res["abstain_recall_unanswerable"] == 1.0
    adv = adversarial(pipe, qs)
    assert adv["corrupted_statements"] >= 10 and adv["leak_rate"] <= pipe.threshold.alpha


def test_api(monkeypatch, pipe):
    from ragverify import api

    monkeypatch.setattr(api, "pipeline", lambda: pipe)
    c = TestClient(api.app)
    r = c.post("/ask", json={"question": "How much intravenous crystalloid should adults with septic shock receive?"}).json()
    assert "30 mL/kg" in r["answer"] and r["sources"]
    assert c.get(f"/chunks/{r['sources'][0]['chunk_id']}").status_code == 200
    assert c.get("/calibration").json()["alpha"] == 0.05
    assert c.post("/ask", json={"question": "hi"}).status_code == 422
