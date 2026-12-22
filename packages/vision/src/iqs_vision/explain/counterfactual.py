"""Counterfactual images, "how it should look" (step 8g, blueprint P2-G).

The defect area (dilated mask) is repaired and the part is scored again by the detector.
Two methods repair the same area: OpenCV inpainting on the CPU (here) and diffusion
inpainting on a cloud GPU (scripts/run_inpainting.py), which returns **only the generated
pixels inside the mask** as RGBA patches. ``composite`` pastes a patch into the local
original, so everything outside the mask is the untouched photograph for both methods.

That makes the similarity outside the mask exactly 1 after compositing. The informative
number is ``ssim_outside`` of the raw model output, measured before anything is pasted.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from iqs_common.assets import Sha256, sha256_file
from iqs_vision.data.mvtec import CATEGORIES
from iqs_vision.data.splits import SplitManifest

MaskSource = Literal["gt", "predicted"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenCVConfig(_Model):
    method: Literal["telea", "ns"] = "telea"
    radius: int = Field(default=5, ge=1)


class DiffusionConfig(_Model):
    model: str
    steps: int = Field(ge=1)
    guidance_scale: float = Field(gt=0)
    strength: float = Field(gt=0, le=1)
    seed: int
    prompt: str
    negative_prompt: str


class PredictedMasksConfig(_Model):
    file: str
    sha256: Sha256 | None


class CounterfactualConfig(_Model):
    version: str = Field(pattern=r"^[a-z0-9_]+$")
    set: str
    size: int = Field(ge=64, multiple_of=8)
    mask_dilation_px: int = Field(ge=0)
    ssim_window: int = Field(ge=3)
    opencv: OpenCVConfig
    diffusion: DiffusionConfig
    predicted_masks: PredictedMasksConfig
    objects: dict[str, str]

    @classmethod
    def load(cls, path: Path) -> CounterfactualConfig:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def prompt(self, category: str) -> str:
        return self.diffusion.prompt.format(object=self.objects[category])


class DefectImage(_Model):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    category: str
    defect_type: str
    image: str  # relative to the dataset root
    mask: str


# -- frozen set ------------------------------------------------------------------------
def select_defects(manifests: Sequence[SplitManifest], per_category: int, seed: int) -> list[Any]:
    """`per_category` defective test images of every category, drawn with a fixed seed."""
    out: list[DefectImage] = []
    for m in sorted(manifests, key=lambda m: m.category):
        pool = sorted(
            (e for e in m.select("test") if e.label == 1 and e.mask), key=lambda e: e.path
        )
        rng = np.random.default_rng([seed, CATEGORIES.index(m.category)])
        for i in sorted(rng.permutation(len(pool))[:per_category].tolist()):
            e = pool[i]
            stem = Path(e.path).stem
            out.append(
                DefectImage(
                    id=f"{m.category}_{e.defect_type}_{stem}".lower(),
                    category=m.category,
                    defect_type=e.defect_type,
                    image=e.path,
                    mask=str(e.mask),
                )
            )
    return out


def load_set(path: Path) -> list[DefectImage]:
    items = [DefectImage.model_validate(d) for d in json.loads(path.read_text())["items"]]
    if len({i.id for i in items}) != len(items):
        raise ValueError(f"{path}: duplicate ids")
    return items


def changed_images(items: Sequence[DefectImage], manifests: Path, root: Path) -> list[str]:
    """Images that are missing or differ from the committed split manifests."""
    known = {
        e.path: e.sha256
        for c in {i.category for i in items}
        for e in SplitManifest.load(manifests / f"{c}.json").select("test")
    }
    return [
        i.image
        for i in items
        if not (root / i.image).is_file() or sha256_file(root / i.image) != known.get(i.image)
    ]


# -- masks -----------------------------------------------------------------------------
def repair_mask(mask: np.ndarray, size: int, dilation_px: int) -> np.ndarray:
    """Boolean (size, size) repair area. Thin defects survive: any covered pixel counts."""
    m: np.ndarray = (np.asarray(mask) > 0).astype(np.float32)
    area = max(m.shape) > size
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA if area else cv2.INTER_NEAREST)
    out: np.ndarray = (m > 0).astype(np.uint8)
    if dilation_px:
        k = 2 * dilation_px + 1
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return out > 0


def save_masks(path: Path, masks: Mapping[str, np.ndarray]) -> None:
    """Predicted masks as packed bits in JSON (no image pixels)."""
    blob = {
        k: {
            "shape": list(m.shape),
            "bits": base64.b64encode(np.packbits(m.astype(bool)).tobytes()).decode("ascii"),
        }
        for k, m in sorted(masks.items())
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blob, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def load_masks(path: Path) -> dict[str, np.ndarray]:
    out = {}
    for k, v in json.loads(path.read_text(encoding="utf-8")).items():
        h, w = v["shape"]
        bits = np.frombuffer(base64.b64decode(v["bits"]), dtype=np.uint8)
        out[k] = np.unpackbits(bits, count=h * w).reshape(h, w).astype(bool)
    return out


# -- repair ----------------------------------------------------------------------------
def to_size(image: Image.Image, size: int) -> np.ndarray:
    """RGB uint8 (size, size, 3)."""
    return np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))


def is_gray(rgb: np.ndarray) -> bool:
    return bool((rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all())


def match_channels(generated: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """A grayscale photograph (grid, screw, zipper) gets a grayscale repair."""
    if not is_gray(reference):
        return generated
    return cv2.cvtColor(cv2.cvtColor(generated, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)


def opencv_inpaint(rgb: np.ndarray, mask: np.ndarray, cfg: OpenCVConfig) -> np.ndarray:
    """Classical baseline: fills the mask from its border, no learned model."""
    flag = cv2.INPAINT_TELEA if cfg.method == "telea" else cv2.INPAINT_NS
    return np.asarray(cv2.inpaint(rgb.copy(), mask.astype(np.uint8), cfg.radius, flag))


def composite(original: Image.Image, repaired: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Paste the repaired mask area into the full-resolution original."""
    base = np.asarray(original.convert("RGB")).copy()
    h, w = base.shape[:2]
    patch = cv2.resize(repaired, (w, h), interpolation=cv2.INTER_LINEAR)
    area = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    base[area] = patch[area]
    return Image.fromarray(base)


def save_patch(path: Path, generated: np.ndarray, mask: np.ndarray) -> None:
    """RGBA PNG: generated pixels where the mask is set, zeros everywhere else."""
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[mask, :3] = generated[mask]
    rgba[mask, 3] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(path)


def load_patch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(rgb, mask). Compositing at a larger size interpolates at the mask border, so pixels
    outside the mask are filled from the nearest generated pixel instead of zeros."""
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    rgb, mask = rgba[..., :3].copy(), rgba[..., 3] > 0
    return extend_patch(rgb, mask), mask


def extend_patch(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any() or mask.all():
        return rgb
    _, labels = cv2.distanceTransformWithLabels(
        (~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    source = np.zeros((labels.max() + 1, 3), dtype=np.uint8)
    source[labels[mask]] = rgb[mask]
    return source[labels]


# -- similarity ------------------------------------------------------------------------
def ssim_outside(a: np.ndarray, b: np.ndarray, mask: np.ndarray, window: int = 11) -> float:
    """Mean SSIM (gray, Gaussian window, sigma 1.5) over windows that do not touch the mask.

    NaN if no such window exists.
    """
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x: np.ndarray) -> np.ndarray:
        return np.asarray(cv2.GaussianBlur(x, (window, window), 1.5))

    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    ssim = (2 * mx * my + c1) * (2 * cov + c2) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    touched = cv2.dilate(mask.astype(np.uint8), np.ones((window, window), np.uint8)) > 0
    return float(ssim[~touched].mean()) if (~touched).any() else float("nan")
