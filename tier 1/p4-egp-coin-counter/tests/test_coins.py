import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from coins.counter import Config, classify, colour_class, count_coins, find_card, refine_radius  # noqa: E402
from coins.denominations import load_spec  # noqa: E402
from make_coins import render  # noqa: E402

SPEC = load_spec(legacy=True)


@pytest.mark.parametrize("d,colour,expect", [
    (21.1, "silver", "25pt"), (22.8, "gold", "50pt"), (25.2, "bimetal", "1egp"),
    (24.9, "gold", "50pt_old"),          # same size as 1 EGP: colour decides
    (23.9, "bimetal", "1egp"),           # between 23 and 25: colour tips it
])
def test_classify_size_and_colour(d, colour, expect):
    coin, _ = classify(d, colour, SPEC, Config())
    assert coin.key == expect


def test_size_only_cannot_separate_same_size_coins():
    coin, _ = classify(25.0, "gold", SPEC, Config(use_colour=False))
    assert coin.key == "1egp"  # the old 50 PT is miscounted without colour


def test_unknown_size_is_flagged():
    coin, flag = classify(30.0, "silver", SPEC, Config())
    assert coin is None and "unknown" in flag


def test_colour_classes():
    assert colour_class(40, -1, 14) == "bimetal"
    assert colour_class(38, 37, 14) == "gold"
    assert colour_class(-2, 0, 14) == "silver"


def test_refine_radius_subpixel():
    img = np.full((300, 300), 60, np.uint8)
    cv2.circle(img, (150, 150), 80, 200, -1, cv2.LINE_AA)
    c, r = refine_radius(img, (153, 148), 75)
    assert abs(r - 80) < 0.7 and np.hypot(c[0] - 150, c[1] - 150) < 0.7


def test_card_found_on_tilted_photo():
    img, gt = render(np.random.default_rng(3), 8, 0.0, tilt=0.12)
    q = find_card(img)
    assert q is not None
    from coins.counter import _order
    assert np.abs(_order(q) - _order(np.array(gt["card_corners"]))).max() < 8


@pytest.mark.parametrize("seed,tilt", [(11, 0.04), (12, 0.04), (13, 0.10)])
def test_end_to_end_total(seed, tilt):
    img, gt = render(np.random.default_rng(seed), 12, 0.3, tilt=tilt)
    res = count_coins(img, SPEC)
    assert len(res.coins) == len(gt["coins"])
    assert abs(res.total_egp - gt["total_egp"]) < 1e-6


def _without_card(img, gt):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.array(gt["card_corners"]).astype(np.int32)], 255)
    return cv2.inpaint(img, cv2.dilate(m, np.ones((31, 31), np.uint8)), 7, cv2.INPAINT_TELEA)


@pytest.mark.parametrize("seed", [9391, 9392, 9393])
def test_no_card_is_refused_not_guessed(seed):
    """Without the card there is no scale: refuse instead of taking a coin cluster as the card."""
    img, gt = render(np.random.default_rng(seed), 30, 0.25)   # crowded: many coin-cluster outlines
    with pytest.raises(RuntimeError, match="card not found"):
        count_coins(_without_card(img, gt), SPEC)


def test_crowded_photo_with_grey_card_on_grey_paper():
    """Regression: the hull of a coin cluster was once taken as the card (crowded set, photo 11)."""
    rng = np.random.default_rng(6161)
    for _ in range(11):                                   # advance to photo 11 of that set
        render(rng, int(rng.integers(28, 35)), 0.25)
    img, gt = render(rng, int(rng.integers(28, 35)), 0.25)
    res = count_coins(img, SPEC)
    true = sum(c["value_egp"] for c in gt["coins"])
    assert len(res.coins) == len(gt["coins"])
    assert abs(res.total_egp - true) < 0.51


@pytest.mark.parametrize("scale", [0.5, 2.5])
def test_other_resolutions(scale):
    """800x600 up to a 12 MP phone photo (processed at 2000 px: fast, bounded memory)."""
    img, gt = render(np.random.default_rng(5), 12, 0.25)
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    res = count_coins(big, SPEC)
    assert len(res.coins) == len(gt["coins"])
    assert abs(res.total_egp - sum(c["value_egp"] for c in gt["coins"])) < 0.01
    for c in gt["coins"]:   # centres come back in the photo's own pixels
        assert min(np.hypot(*(d.centre - np.array(c["centre"]) * scale)) for d in res.coins) < 6 * scale


def test_cli_batch_survives_bad_files(tmp_path):
    import count_coins as cli
    img, _ = render(np.random.default_rng(3), 8, 0.0)
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    (tmp_path / "broken.jpg").write_text("not an image")
    cv2.imwrite(str(tmp_path / "blank.png"), np.full((600, 800, 3), 128, np.uint8))
    rc = cli.main(["--folder", str(tmp_path), "-o", str(tmp_path / "out")])
    assert rc == 0
    assert (tmp_path / "out" / "a_coins.json").exists()
    assert cli.main([str(tmp_path / "broken.jpg"), "-o", str(tmp_path / "out")]) == 1



def test_tilted_coin_is_not_taken_as_the_card():
    """A real phone photo (downscaled): one bimetallic 1 EGP coin on a cloth, phone tilted, no card.
    The oval coin's 4-gon outline once passed as the ID card, so the photo was 'counted' as
    0 EGP with no warning. It must be refused instead."""
    img = cv2.imread(str(Path(__file__).parent / "data" / "real_tilted_coin_no_card.jpg"))
    assert img is not None
    for size in ((800, 600), (1280, 960)):      # the false 'card' differed with the photo size
        assert find_card(cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)) is None, size
