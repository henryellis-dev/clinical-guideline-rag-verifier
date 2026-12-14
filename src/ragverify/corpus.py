"""Guidelines as versioned documents, chunked along their own structure.

A guideline file is markdown with YAML front matter (id, title, version, effective date, superseded_by,
population, specialty). Chunking follows the heading tree: a recommendation block (a paragraph that starts
with ``Recommendation``) is never split, because its strength and evidence grade belong to its text; long
narrative sections are windowed with overlap. Each chunk carries its heading path, so a citation reads
"Hypertension > Treatment targets > Rec 3.2", not "chunk 41".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from .text import tokens

REC = re.compile(r"^Recommendation\s+([\d.]+)\s*\((strong|conditional|weak)[^)]*?(?:evidence\s+([A-D]|high|moderate|low|very low))?\)",
                 re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    id: str
    guideline_id: str
    version: str
    heading: str
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"{self.meta.get('title', self.guideline_id)} v{self.version} > {self.heading}"


@dataclass(frozen=True)
class Guideline:
    id: str
    title: str
    version: str
    effective: date
    superseded_by: str | None
    population: list[str]
    specialty: str
    body: str


def load(path: Path) -> Guideline:
    raw = path.read_text()
    _, fm, body = raw.split("---", 2)
    m = yaml.safe_load(fm)
    return Guideline(m["id"], m["title"], str(m["version"]), m["effective"] if isinstance(m["effective"], date) else date.fromisoformat(m["effective"]),
                     m.get("superseded_by"), list(m.get("population", [])), m.get("specialty", ""), body.strip())


def load_dir(path: Path) -> list[Guideline]:
    return [load(p) for p in sorted(path.glob("*.md"))]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:80]


def chunk(g: Guideline, max_tokens: int = 160, overlap: int = 40) -> list[Chunk]:
    out: list[Chunk] = []
    path: list[str] = []
    para: list[str] = []
    seq: dict[str, int] = {}   # per-section counter: ids stay stable when other sections change
    base = {"title": g.title, "effective": g.effective.isoformat(), "superseded": g.superseded_by is not None,
            "population": g.population, "specialty": g.specialty}

    def emit(text: str) -> None:
        heading = " > ".join(path) or g.title
        meta = dict(base)
        if m := REC.match(text):
            meta |= {"recommendation": m.group(1), "strength": m.group(2).lower(), "evidence": (m.group(3) or "").upper() or None}
            out.append(Chunk(f"{g.id}@{g.version}:{_slug(heading)}:rec-{m.group(1)}", g.id, g.version, f"{heading} > Rec {m.group(1)}", text, meta))
            return
        words = text.split()

        def cid() -> str:
            key = _slug(heading)
            seq[key] = seq.get(key, -1) + 1
            return f"{g.id}@{g.version}:{key}:{seq[key]}"

        if len(tokens(text)) <= max_tokens:
            out.append(Chunk(cid(), g.id, g.version, heading, text, meta))
            return
        step = max_tokens - overlap
        for i in range(0, len(words), step):
            piece = " ".join(words[i:i + max_tokens])
            out.append(Chunk(cid(), g.id, g.version, heading, piece, meta))
            if i + max_tokens >= len(words):
                break

    def flush() -> None:
        if para:
            emit(" ".join(para).strip())
            para.clear()

    for line in g.body.splitlines():
        if h := re.match(r"^(#{1,4})\s+(.*)", line):
            flush()
            level = len(h.group(1))
            del path[level - 1:]
            path.append(h.group(2).strip())
        elif not line.strip():
            flush()
        else:
            para.append(line.strip())
    flush()
    return out
