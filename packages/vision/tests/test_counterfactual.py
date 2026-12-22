"""Counterfactual repair: masks, OpenCV baseline, patches, SSIM (synthetic images only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from skimage.metrics import structural_similarity

from iqs_vision.explain.counterfactual import (
    OpenCVConfig,
    composite,
    load_masks,
    load_patch,
    match_channels,
    opencv_inpaint,
    repair_mask,
    save_masks,
    save_patch,
    ssim_outside,
)

RNG = np.random.default_rng(0)


def _square(size: int = 64, lo: int = 24, hi: int = 40) -> np.ndarray:
    m = np.zeros((size, size), dtype=bool)
    m[lo:hi, lo:hi] = True
    return m


def test_repair_mask_keeps_thin_defects_and_dilates() -> None:
    raw = np.zeros((1024, 1024), dtype=np.uint8)
    raw[:, 501] = 255  # one pixel wide; nearest-neighbour resizing could drop it
    thin = repair_mask(raw, 64, 0)
    assert thin.sum() == 64
    assert repair_mask(raw, 64, 2).sum() == 64 * 5
    assert not repair_mask(np.zeros((900, 900)), 64, 8).any()


@pytest.mark.parametrize("method", ["telea", "ns"])
def test_opencv_repairs_the_defect_and_nothing_else(method: str) -> None:
    good = np.full((64, 64, 3), 120, dtype=np.uint8)
    mask = _square()
    bad = good.copy()
    bad[mask] = 255
    fixed = opencv_inpaint(bad, mask, OpenCVConfig.model_validate({"method": method}))
    assert (fixed[~mask] == bad[~mask]).all()
    assert np.abs(fixed[mask].astype(int) - 120).max() <= 2


def test_composite_leaves_the_original_untouched_outside_the_mask() -> None:
    original = Image.fromarray(RNG.integers(0, 255, (200, 200, 3), dtype=np.uint8))
    mask = _square()
    out = np.asarray(composite(original, np.zeros((64, 64, 3), dtype=np.uint8), mask))
    changed = (out != np.asarray(original)).any(axis=2)
    ys, xs = np.nonzero(changed)
    assert changed.any() and ys.min() >= 74 and ys.max() <= 126
    assert xs.min() >= 74 and xs.max() <= 126


def test_patch_holds_no_pixel_outside_the_mask(tmp_path: Path) -> None:
    generated = RNG.integers(1, 255, (64, 64, 3), dtype=np.uint8)
    mask = _square()
    save_patch(tmp_path / "p.png", generated, mask)
    stored = np.asarray(Image.open(tmp_path / "p.png"))
    assert (stored[~mask] == 0).all()
    rgb, m = load_patch(tmp_path / "p.png")
    assert (m == mask).all() and (rgb[mask] == generated[mask]).all()
    # Pasted at a higher resolution, the patch border does not fade to black.
    white = np.full((64, 64, 3), 200, dtype=np.uint8)
    save_patch(tmp_path / "w.png", white, mask)
    rgb, m = load_patch(tmp_path / "w.png")
    big = np.asarray(composite(Image.fromarray(np.full((256, 256, 3), 200, np.uint8)), rgb, m))
    assert (big == 200).all()


def test_masks_roundtrip(tmp_path: Path) -> None:
    masks = {"a": RNG.random((17, 31)) > 0.5, "b": np.zeros((8, 8), dtype=bool)}
    save_masks(tmp_path / "m.json", masks)
    loaded = load_masks(tmp_path / "m.json")
    assert set(loaded) == {"a", "b"}
    assert all((loaded[k] == masks[k]).all() for k in masks)


def test_gray_photographs_get_gray_repairs() -> None:
    gray = np.repeat(RNG.integers(0, 255, (8, 8, 1), dtype=np.uint8), 3, axis=2)
    color = RNG.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    out = match_channels(color, gray)
    assert (out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()
    assert match_channels(gray, color) is gray


def test_ssim_matches_skimage_and_ignores_the_mask() -> None:
    a = np.repeat(RNG.integers(0, 255, (64, 64, 1), dtype=np.uint8), 3, axis=2)
    noise = RNG.integers(-20, 20, (64, 64, 1))
    b = np.clip(a.astype(int) + noise, 0, 255).astype(np.uint8)
    _, full = structural_similarity(
        a[..., 0], b[..., 0], gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
        data_range=255, full=True,
    )  # fmt: skip
    border = np.ones((64, 64), dtype=bool)  # masks the image border, where padding differs
    border[10:-10, 10:-10] = False
    inner = np.zeros((64, 64), dtype=bool)
    inner[15:-15, 15:-15] = True
    assert ssim_outside(a, b, border) == pytest.approx(full[inner].mean(), abs=1e-6)
    c = a.copy()
    c[_square()] = 0
    assert ssim_outside(a, c, _square()) == pytest.approx(1.0)
    assert np.isnan(ssim_outside(a, b, np.ones((64, 64), dtype=bool)))
