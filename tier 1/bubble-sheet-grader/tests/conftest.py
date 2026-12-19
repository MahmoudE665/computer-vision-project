"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from grader.analytics import AnswerKey  # noqa: E402
from grader.layout import DEFAULT_LAYOUT  # noqa: E402


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic random generator."""
    return np.random.default_rng(1234)


@pytest.fixture
def key() -> AnswerKey:
    """A fixed 20-question answer key."""
    letters = "ABCDE"
    return AnswerKey(answers=tuple(letters[i % 5] for i in range(DEFAULT_LAYOUT.num_questions)))
