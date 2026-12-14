"""Tokenisation shared by BM25, the offline embedder, the reranker and the offline judge.

Clinical text is number-heavy: "140/90 mmHg", "2.5 mg", "eGFR < 30". Numbers and their units are kept as
tokens (and extracted separately by ``quantities``) because a wrong dose is the most dangerous error a
guideline assistant can make, and the verifier compares them exactly.
"""

from __future__ import annotations

import re

STOP = frozenset("""a an and are as at be by for from has have if in into is it its of on or that the their then there
these this to was were will with within should may can than not no""".split())  # noqa: SIM905
NEGATIONS = frozenset({"not", "no", "never", "avoid", "without", "contraindicated", "against", "insufficient", "neither", "nor"})
UNITS = r"(?:mg/dl|mmol/l|mmhg|mg|mcg|g|ml/min/1\.73\s?m2|ml/min|ml|units?|%|hours?|h|days?|weeks?|months?|years?|kg|l)"
_TOKEN = re.compile(r"\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?|[a-z][a-z0-9\-]*")
_QTY = re.compile(rf"(?<![\w.])(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)\s*({UNITS})?(?![\w])", re.IGNORECASE)


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def stem(t: str) -> str:
    """Light suffix stripping (started/starting/starts -> start); numbers and codes are left alone."""
    if not t.isalpha() or len(t) <= 4:
        return t
    for suf in ("ations", "ation", "ing", "ies", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def content(text: str) -> list[str]:
    return [stem(t) for t in tokens(text) if t not in STOP]


def quantities(text: str) -> set[str]:
    """Normalised number+unit pairs ("2.5 mg" -> "2.5mg"); bare numbers keep no unit."""
    out = set()
    for num, unit in _QTY.findall(text):
        num = num.rstrip("0").rstrip(".") if "." in num and "/" not in num else num
        out.add(num + (re.sub(r"\s", "", unit.lower()) if unit else ""))
    return out


def negated(text: str) -> bool:
    return bool(NEGATIONS & set(tokens(text)))


def polarity(text: str) -> int:
    """Number of negation cues: "not yet confirmed" and "yet confirmed" differ even when both sentences have "without"."""
    return sum(t in NEGATIONS for t in tokens(text))


# Drug names and other entities whose substitution changes meaning while barely changing word overlap.
DRUGS = frozenset("""metformin apixaban rivaroxaban dabigatran edoxaban warfarin heparin enoxaparin aspirin clopidogrel
lisinopril enalapril ramipril losartan valsartan amlodipine nifedipine diltiazem verapamil hydrochlorothiazide
chlorthalidone indapamide spironolactone furosemide insulin glipizide sitagliptin empagliflozin dapagliflozin canagliflozin
semaglutide liraglutide ceftriaxone piperacillin vancomycin meropenem norepinephrine vasopressin epinephrine dopamine
dobutamine hydrocortisone amoxicillin ibuprofen""".split())  # noqa: SIM905


def entities(text: str) -> set[str]:
    """Drug names and alphanumeric codes (CHA2DS2-VASc, HbA1c, SGLT2) in the text."""
    return {t for t in tokens(text) if t in DRUGS or (any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t))}


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text.strip())
    return [p.strip() for p in parts if p.strip()]
