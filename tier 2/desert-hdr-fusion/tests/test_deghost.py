import numpy as np
import pytest

from conftest import bracket_from_radiance
from hdr.deghost import detect_ghosts, valid_mask
from hdr.radiance import merge_radiance

TIMES = [1 / 1000, 1 / 250, 1 / 60]


def _scene(obj_x: int | None, background: float = 20.0, obj: float = 6.0) -> np.ndarray:
    rad = np.full((64, 96, 3), background, np.float32)
    if obj_x is not None:
        rad[24:40, obj_x : obj_x + 16] = obj
    return rad


def test_static_scene_has_no_ghosts() -> None:
    frames = bracket_from_radiance(_scene(40), TIMES)
    masks = detect_ghosts(frames, TIMES)
    assert masks.shape == (3, 64, 96)
    assert not masks.any()


def test_moving_object_is_masked_outside_reference() -> None:
    frames = [bracket_from_radiance(_scene(x), [t])[0] for x, t in zip((20, 40, 60), TIMES)]
    masks = detect_ghosts(frames, TIMES)
    assert not masks[1].any()  # reference (middle) frame is never masked
    assert masks[0][28:36, 22:34].all()  # object in frame 0
    assert masks[2][28:36, 62:74].all()  # object in frame 2
    assert not masks[0][:, 85:].any()  # far background untouched


def test_deghosted_merge_matches_reference_scene() -> None:
    frames = [bracket_from_radiance(_scene(x), [t])[0] for x, t in zip((20, 40, 60), TIMES)]
    truth = _scene(40)
    plain = merge_radiance(frames, TIMES)
    clean = merge_radiance(frames, TIMES, masks=detect_ghosts(frames, TIMES))
    err_plain = np.abs(np.log2(plain / truth)).mean()
    err_clean = np.abs(np.log2(clean / truth)).mean()
    assert err_clean < 0.5 * err_plain


def test_clipped_reference_uses_bound() -> None:
    # Background saturates the reference; a dark object only appears in the short frame.
    times = [1 / 1000, 1 / 100]
    frames = [
        bracket_from_radiance(_scene(30, background=500.0, obj=20.0), [times[0]])[0],
        bracket_from_radiance(_scene(None, background=500.0), [times[1]])[0],
    ]
    masks = detect_ghosts(frames, times, reference=1)
    assert masks[0][28:36, 34:42].all()


def test_valid_mask_range() -> None:
    img = np.array([[[0, 0, 0], [128, 128, 128], [255, 10, 10]]], np.uint8)
    assert valid_mask(img).tolist() == [[False, True, False]]


def test_bad_reference_raises() -> None:
    frames = bracket_from_radiance(_scene(None), TIMES)
    with pytest.raises(ValueError):
        detect_ghosts(frames, TIMES, reference=5)
    with pytest.raises(ValueError):
        detect_ghosts(frames, TIMES[:2])
