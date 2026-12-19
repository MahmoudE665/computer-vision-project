"""Shared pytest fixtures: make ``src/`` and ``tests/`` importable, build mock data once."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

from generate_mock_doc import generate_dataset  # noqa: E402


@pytest.fixture(scope="session")
def mock_dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, dict]]:
    """Twelve synthetic photos plus ground truth, generated once per test session."""
    folder = tmp_path_factory.mktemp("mock_docs")
    generate_dataset(folder, count=12, seed=11)
    truth = json.loads((folder / "ground_truth.json").read_text())
    return folder, truth
