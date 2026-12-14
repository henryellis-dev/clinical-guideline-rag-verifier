"""ragverify CLI: ask | calibrate | eval | serve. RAG_PROVIDER = offline | anthropic | openai."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ragverify")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("question")
    c = sub.add_parser("calibrate", help="conformal threshold for the current judge; writes evals/threshold-<judge>.json")
    c.add_argument("--alpha", type=float, default=0.05)
    e = sub.add_parser("eval")
    e.add_argument("--questions", type=Path, default=None)
    e.add_argument("--min-correctness", type=float, default=0.8)
    e.add_argument("--max-leak", type=float, default=None, help="defaults to alpha")
    sv = sub.add_parser("serve")
    sv.add_argument("--port", type=int, default=8710)
    args = p.parse_args(argv)

    from .app import ROOT, build, components

    if args.cmd == "ask":
        print(json.dumps(build().ask(args.question).to_dict(), indent=2))
    elif args.cmd == "calibrate":
        from .conformal import calibrate, save
        from .corpus import chunk, load_dir

        judge = components()[2]
        t = calibrate([c for g in load_dir(ROOT / "corpus") for c in chunk(g)], judge, args.alpha)
        save(t, ROOT / "evals" / f"threshold-{type(judge).__name__}.json")
        print(json.dumps(t.__dict__, indent=2))
    elif args.cmd == "eval":
        from .evaluate import adversarial, load_questions, run

        pipe = build()
        qs = load_questions(args.questions or ROOT / "evals" / "questions.yaml")
        res = run(pipe, qs) | {"adversarial": adversarial(pipe, qs)}
        print(json.dumps(res, indent=2))
        max_leak = args.max_leak if args.max_leak is not None else pipe.threshold.alpha
        fails = []
        if (res["answer_correctness"] or 0) < args.min_correctness:
            fails.append(f"answer_correctness {res['answer_correctness']} < {args.min_correctness}")
        if (res["adversarial"]["leak_rate"] or 0) > max_leak:
            fails.append(f"adversarial leak rate {res['adversarial']['leak_rate']} > {max_leak}")
        if res["abstain_recall_unanswerable"] is not None and res["abstain_recall_unanswerable"] < 1.0:
            fails.append("an unanswerable question was answered")
        if fails:
            print("\n".join(fails), file=sys.stderr)
            sys.exit(1)
    else:
        import uvicorn

        uvicorn.run("ragverify.api:app", host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
