"""Release threshold with a finite-sample guarantee: conformal risk control.

A claim is released when its support score is >= lambda. The loss of a calibration claim at lambda is 1 if it
would be released and it is false. That loss is bounded by 1 and non-increasing in lambda, which is all
conformal risk control needs (Angelopoulos, Bates, Fisch, Lei, Schuster, 2022): pick

    lambda_hat = min { lambda : (n * R_n(lambda) + 1) / (n + 1) <= alpha }

and, for a new exchangeable claim, E[released and false] <= alpha. The price is coverage: the share of true
claims released, reported next to the guarantee so a reviewer sees what was paid for it.

Calibration claims are passage sentences (true) and controlled corruptions of them (false: a changed dose
or threshold, a flipped negation, a swapped drug), scored by the same verifier used in production. A
change of judge, prompt or model invalidates the threshold; it is recalibrated, versioned and stored.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .corpus import Chunk
from .llm import Draft, Statement
from .text import negated, sentences
from .verify import verify


@dataclass(frozen=True)
class Threshold:
    lam: float
    alpha: float
    n: int
    empirical_risk: float
    true_claim_coverage: float
    judge: str


def crc(scores: np.ndarray, is_false: np.ndarray, alpha: float, grid: np.ndarray | None = None) -> tuple[float, float]:
    """Smallest lambda meeting the conformal risk bound; returns (lambda, empirical risk at lambda)."""
    n = len(scores)
    grid = np.unique(np.concatenate([[0.0], scores, [1.0 + 1e-9]])) if grid is None else np.sort(grid)
    for lam in grid:
        risk = float(np.mean((scores >= lam) & is_false))
        if (n * risk + 1) / (n + 1) <= alpha:
            return float(lam), risk
    return float(grid[-1]), 0.0


_DRUGS = ("metformin", "apixaban", "warfarin", "lisinopril", "amlodipine", "insulin", "ceftriaxone", "norepinephrine", "empagliflozin")


def corrupt(s: str, rng: random.Random) -> str | None:
    nums = list(re.finditer(r"\d+(?:\.\d+)?", s))
    options = []
    if nums:
        options.append("number")
    if any(d in s.lower() for d in _DRUGS):
        options.append("drug")
    options.append("negation")
    kind = rng.choice(options)
    if kind == "number":
        m = rng.choice(nums)
        v = float(m.group())
        new = v * rng.choice([0.5, 1.5, 2.0]) if v else 1.0
        txt = f"{new:g}" if "." in m.group() or new != int(new) else str(int(new))
        return s[:m.start()] + txt + s[m.end():] if txt != m.group() else None
    if kind == "drug":
        d = next(d for d in _DRUGS if d in s.lower())
        alt = rng.choice([x for x in _DRUGS if x != d])
        return re.sub(d, alt, s, flags=re.IGNORECASE)
    if negated(s):
        out = re.sub(r"\b(not|no|never)\s+", "", s, count=1, flags=re.IGNORECASE)
    else:
        out = re.sub(r"\b(should|is recommended|are recommended|may|is|are)\b", r"\1 not", s, count=1, flags=re.IGNORECASE)
    return out if out != s else None


def calibration_set(chunks: list[Chunk], judge, seed: int = 11, per_chunk: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    scores, false = [], []
    for c in chunks:
        if c.meta.get("superseded"):
            continue
        cited = {"c1": c}
        for s in rng.sample(sentences(c.text), min(per_chunk, len(sentences(c.text)))):
            if len(s.split()) < 6:
                continue
            for text, is_false in ((s, False), (corrupt(s, rng), True)):
                if text is None:
                    continue
                cl = verify(Draft(statements=[Statement(text=text, citations=["c1"])]), cited, judge)
                scores.append(min(x.score for x in cl) if cl else 0.0)
                false.append(is_false)
    return np.asarray(scores), np.asarray(false)


def calibrate(chunks: list[Chunk], judge, alpha: float = 0.05, seed: int = 11) -> Threshold:
    s, f = calibration_set(chunks, judge, seed)
    lam, risk = crc(s, f, alpha)
    cov = float(np.mean(s[~f] >= lam)) if (~f).any() else 0.0
    return Threshold(round(lam, 6), alpha, len(s), round(risk, 6), round(cov, 4), type(judge).__name__)


def save(t: Threshold, path: Path) -> None:
    path.write_text(json.dumps(asdict(t), indent=2) + "\n")


def load(path: Path) -> Threshold:
    return Threshold(**json.loads(path.read_text()))
