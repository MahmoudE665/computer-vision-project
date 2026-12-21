"""Unit and end-to-end tests. None of them needs network access."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision import models

import infer
import medscreen.model as model_module
from evaluate import evaluate
from medscreen.dataset import (
    load_image,
    make_loader,
    positive_weight,
    read_manifest,
    split_samples,
)
from medscreen.interpretability import occlusion_map, overlay
from medscreen.metrics import binary_metrics, stratified_recall, threshold_for_recall
from medscreen.model import build_model
from prepare_data import aptos_rows, cxr_rows
from tests.generate_mock_scans import generate
from train import train


@pytest.fixture(scope="module")
def manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate(tmp_path_factory.mktemp("scans"), scale=0.08, seed=1)


@pytest.fixture(scope="module")
def checkpoint(manifest: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("model") / "m.pt"
    train(manifest, path, epochs=1, batch_size=8, size=64, pretrained=False)
    return path


def test_splits_are_deterministic_disjoint_and_imbalanced(manifest: Path) -> None:
    samples = read_manifest(manifest)
    a, b = split_samples(samples), split_samples(samples)
    assert a == b
    ids = [{s.patient_id for s in a[n]} for n in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(len(v) for v in a.values()) == len(samples)
    assert positive_weight(a["train"]) > 2


def test_patient_images_stay_together_and_conflicts_fail(tmp_path: Path) -> None:
    lines = ["image,label,patient_id"]
    lines += [f"{i}_{k}.png,{i % 2},p{i}" for i in range(20) for k in range(3)]
    path = tmp_path / "m.csv"
    path.write_text("\n".join(lines))
    splits = split_samples(read_manifest(path))
    owners = [{s.patient_id for s in v} for v in splits.values()]
    assert sum(len(o) for o in owners) == 20
    path.write_text("image,label,patient_id,split\na.png,0,p,train\nb.png,1,p,test\n")
    with pytest.raises(ValueError, match="several splits"):
        split_samples(read_manifest(path))
    path.write_text("image,label\na.png,2\n")
    with pytest.raises(ValueError, match="label must be"):
        read_manifest(path)


def test_balanced_sampler_draws_both_classes(manifest: Path) -> None:
    train_split = split_samples(read_manifest(manifest))["train"]
    loader = make_loader(train_split, 32, 8, train=True, balanced_sampler=True)
    labels = torch.cat([y for _, y in loader])
    assert 0.3 < labels.float().mean() < 0.7


def test_16_bit_images_keep_contrast(tmp_path: Path) -> None:
    array = np.linspace(1000, 40000, 64 * 64).reshape(64, 64).astype(np.uint16)
    Image.fromarray(array).save(tmp_path / "x.png")
    pixels = np.asarray(load_image(tmp_path / "x.png"))
    assert pixels.min() == 0 and pixels.max() == 255 and 100 < pixels.mean() < 155


def test_metrics_threshold_and_strata() -> None:
    labels, scores = [0, 0, 0, 1, 1], [0.1, 0.2, 0.7, 0.6, 0.9]
    metrics = binary_metrics(labels, scores, 0.5)
    assert metrics["confusion_matrix"] == [[2, 1], [0, 2]]
    assert metrics["precision"] == pytest.approx(2 / 3) and metrics["recall"] == 1.0
    assert metrics["roc_auc"] == pytest.approx(5 / 6)
    assert threshold_for_recall(labels, scores, 1.0) == 0.6
    assert threshold_for_recall(labels, scores, 0.5) == 0.9
    strata = stratified_recall(labels, scores, ["0", "0", "0", "1", "2"], 0.8)
    assert strata["1"]["rate"] == 0.0 and strata["2"]["rate"] == 1.0
    assert strata["0"]["measure"] == "specificity" and strata["0"]["rate"] == 1.0


@pytest.mark.parametrize("backbone", ["densenet121", "convnext_tiny"])
def test_frozen_backbone_and_offline_fallback(
    backbone: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder, weights = model_module.BACKBONES[backbone]

    def offline(weights=None):
        if weights is not None:
            raise OSError("no network")
        return builder(weights=None)

    monkeypatch.setitem(model_module.BACKBONES, backbone, (offline, weights))
    model, loaded = build_model(backbone)
    assert not loaded and not model.frozen
    model, _ = build_model(backbone, freeze="always")
    assert not any(p.requires_grad for p in model.features.parameters())
    assert model.train().features.training is False
    with torch.inference_mode():
        assert model.eval()(torch.zeros(2, 3, 64, 64)).shape == (2,)


def test_auto_freezes_when_weights_load(monkeypatch: pytest.MonkeyPatch) -> None:
    weights = model_module.BACKBONES["densenet121"][1]
    stub = lambda weights=None: models.densenet121(weights=None)  # noqa: E731
    monkeypatch.setitem(model_module.BACKBONES, "densenet121", (stub, weights))
    model, loaded = build_model()
    assert loaded and model.frozen


class _CornerModel(nn.Module):
    """Looks only at the top-left corner."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :16, :16].sum(dim=(1, 2, 3))


def test_occlusion_map_finds_the_region_the_model_uses() -> None:
    image = torch.zeros(3, 64, 64)
    image[:, :16, :16] = 1.0
    heat = occlusion_map(_CornerModel(), image, patch=16, stride=8)
    peak = np.unravel_index(heat.argmax(), heat.shape)
    assert peak[0] < 16 and peak[1] < 16
    assert np.allclose(heat[40:, 40:], 0)
    assert overlay(Image.new("RGB", (64, 64)), heat).size == (64, 64)
    with pytest.raises(ValueError):
        occlusion_map(_CornerModel(), image, patch=100)


def test_evaluate_and_infer(manifest: Path, checkpoint: Path, tmp_path: Path) -> None:
    report = evaluate(manifest, checkpoint, tmp_path, "severity")
    assert report["synthetic"] and set(report["strata"]) == {"0", "1", "2", "3", "4"}
    assert (tmp_path / "eval_metrics.png").stat().st_size > 0
    image = manifest.parent / "images" / "scan00000.png"
    infer.main(["--image", str(image), "--checkpoint", str(checkpoint),
                "--out", str(tmp_path / "o.png")])  # fmt: skip
    assert (tmp_path / "o.png").stat().st_size > 0
    with pytest.raises(ValueError, match="no column"):
        evaluate(manifest, checkpoint, tmp_path, "age")


def test_evaluate_rejects_a_different_split(
    checkpoint: Path, tmp_path: Path
) -> None:
    other = generate(tmp_path / "other", scale=0.1, seed=2)
    with pytest.raises(ValueError, match="training split"):
        evaluate(other, checkpoint, tmp_path)


def test_dataset_preparation(tmp_path: Path) -> None:
    (tmp_path / "train.csv").write_text("id_code,diagnosis\na,0\nb,1\nc,3\n")
    assert [r["label"] for r in aptos_rows(tmp_path)] == [0, 1, 1]
    assert [r["label"] for r in aptos_rows(tmp_path, min_grade=2)] == [0, 0, 1]
    for name in ("train/PNEUMONIA/person1_bacteria_1.jpeg", "test/PNEUMONIA/person1_virus_2.jpeg",
                 "train/NORMAL/IM-0001-0001.jpeg"):  # fmt: skip
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    rows = cxr_rows(tmp_path)
    assert len(rows) == 2  # the training image of a test patient is dropped
    assert {r["subtype"] for r in rows} == {"normal", "virus"}
