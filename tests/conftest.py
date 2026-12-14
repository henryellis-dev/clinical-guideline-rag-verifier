from pathlib import Path

import pytest

from ragverify.app import build
from ragverify.corpus import chunk, load_dir

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def chunks():
    return [c for g in load_dir(ROOT / "corpus") for c in chunk(g)]


@pytest.fixture(scope="session")
def pipe():
    return build(ROOT / "corpus", mode="offline")
