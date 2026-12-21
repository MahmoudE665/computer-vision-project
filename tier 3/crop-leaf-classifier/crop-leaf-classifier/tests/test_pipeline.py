"""Tests for data splitting, features, both models, evaluation and the app.

No test needs network access.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import models

import app
from src.baseline_knn import extract_features, train_knn
from src.data import Dataset, load_dataset, scan_dataset
from src.evaluate import KNN_NAME, comparison_table, compute_metrics, evaluate
from src.train_cnn import build_model, load_checkpoint, train_cnn
from tests.generate_mock_leaves import CLASSES, generate, make_leaf


@pytest.fixture(scope="module")
def mock_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate(tmp_path_factory.mktemp("leaves"), per_class=20, seed=1)


@pytest.fixture(scope="module")
def dataset(mock_root: Path) -> Dataset:
    return load_dataset(mock_root)


@pytest.fixture(scope="module")
def checkpoint_file(dataset: Dataset, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("model") / "cnn.pt"
    torch.save(train_cnn(dataset, epochs=1, batch_size=8, pretrained=False), path)
    return path


def test_generator_is_reproducible() -> None:
    first = make_leaf(True, np.random.default_rng(3))
    second = make_leaf(True, np.random.default_rng(3))
    assert np.array_equal(np.asarray(first), np.asarray(second))


def test_split_is_deterministic_disjoint_and_stratified(mock_root: Path) -> None:
    a, b = load_dataset(mock_root), load_dataset(mock_root)
    assert a.fingerprint() == b.fingerprint()
    parts = [set(s.paths) for s in (a.train, a.val, a.test)]
    assert sum(len(p) for p in parts) == 40
    assert len(set.union(*parts)) == 40
    for split in (a.train, a.val, a.test):
        assert set(split.labels) == {0, 1}
    assert a.is_synthetic
    assert load_dataset(mock_root, seed=7).fingerprint() != a.fingerprint()


def test_crop_filter(mock_root: Path) -> None:
    assert scan_dataset(mock_root, crops=["Mock"])[2] == list(CLASSES)
    with pytest.raises(ValueError):
        scan_dataset(mock_root, crops=["Tomato"])


def test_features_are_fixed_length_and_finite() -> None:
    rng = np.random.default_rng(0)
    first = extract_features(make_leaf(False, rng))
    second = extract_features(Image.new("RGB", (37, 91), "black"))
    assert first.shape == second.shape == (116,)
    assert np.isfinite(first).all() and np.isfinite(second).all()


def test_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    real = models.efficientnet_b0

    def offline(weights=None):
        if weights is not None:
            raise OSError("no network")
        return real(weights=None)

    monkeypatch.setattr(models, "efficientnet_b0", offline)
    model, loaded = build_model(3, pretrained=True)
    assert not loaded
    assert model.classifier[-1].out_features == 3


def test_only_the_head_is_trainable() -> None:
    model, _ = build_model(2, pretrained=False)
    assert not any(p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())


def test_checkpoint_roundtrip(checkpoint_file: Path) -> None:
    model, checkpoint = load_checkpoint(checkpoint_file)
    assert checkpoint["class_names"] == list(CLASSES)
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 2)


def test_metrics_and_delta_table() -> None:
    base = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1], 2)
    better = compute_metrics([0, 0, 1, 1], [0, 0, 1, 1], 2)
    assert base["accuracy"] == 0.75
    assert base["confusion_matrix"] == [[1, 1], [0, 2]]
    assert "+25.0 pts" in comparison_table({KNN_NAME: base, "CNN": better})


def test_evaluate_writes_outputs(
    mock_root: Path, dataset: Dataset, checkpoint_file: Path, tmp_path: Path
) -> None:
    knn_file = tmp_path / "knn.joblib"
    joblib.dump(train_knn(dataset), knn_file)
    report = evaluate(mock_root, knn_file, checkpoint_file, tmp_path / "results")
    assert report["synthetic"] and not report["cnn_pretrained"]
    for name in ("model_comparison.png", "confusion_matrices.png", "comparison_table.md"):
        assert (tmp_path / "results" / name).stat().st_size > 0

    bad = train_knn(dataset)
    bad["fingerprint"] = "different"
    joblib.dump(bad, knn_file)
    with pytest.raises(ValueError, match="same split"):
        evaluate(mock_root, knn_file, checkpoint_file, tmp_path / "results")


def test_app_diagnose(checkpoint_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_PATH", str(checkpoint_file))
    scores, message = app.diagnose(Image.new("RGB", (100, 120), "green"))
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-5)
    assert "Top diagnosis" in message and "not a real diagnosis" in message


def test_app_handles_missing_input_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert app.diagnose(None)[0] == {}
    monkeypatch.setenv("MODEL_PATH", "does/not/exist.pt")
    assert "No model found" in app.diagnose(Image.new("RGB", (10, 10)))[1]
