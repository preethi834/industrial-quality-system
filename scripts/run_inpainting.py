"""Diffusion inpainting for the counterfactual experiment (step 8g; GPU, run on Kaggle).

    python scripts/run_inpainting.py --data-root /tmp/iqs/mvtec_ad \
        --out-dir /kaggle/working [--predicted-masks <file>] [--limit 3]

Repairs the frozen defects of configs/vision/counterfactual.yaml and writes one run bundle
(kind inpaint) with the generated pixels inside each mask and scores.json. No dataset image is
written anywhere. Without --predicted-masks only the main result (ground-truth masks) is
produced. --limit is for the smoke run; its bundle is named *_smoke.
The model comes from `scripts/kaggle_session.py fetch sd15_inpainting --approve`.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from iqs_common.assets import load_assets, verify_file
from iqs_common.run_bundle import create_run_bundle
from iqs_vision.data.preprocess import load_image
from iqs_vision.explain.counterfactual import (
    CounterfactualConfig,
    DefectImage,
    changed_images,
    load_masks,
    load_set,
    match_channels,
    repair_mask,
    save_patch,
    ssim_outside,
    to_size,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/vision/counterfactual.yaml"
# (rgb, mask, prompt, seed) -> generated rgb of the same size, before any pasting
Generate = Callable[[np.ndarray, np.ndarray, str, int], np.ndarray]


def load_generator(cfg: CounterfactualConfig, model_dir: Path) -> Generate:
    import torch
    from diffusers import StableDiffusionInpaintPipeline

    cuda = torch.cuda.is_available()
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        str(model_dir),
        variant="fp16",
        torch_dtype=torch.float16 if cuda else torch.float32,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
        local_files_only=True,
    ).to("cuda" if cuda else "cpu")
    pipe.set_progress_bar_config(disable=True)
    d = cfg.diffusion

    def generate(rgb: np.ndarray, mask: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        image = pipe(
            prompt=prompt,
            negative_prompt=d.negative_prompt,
            image=Image.fromarray(rgb),
            mask_image=Image.fromarray(mask.astype(np.uint8) * 255),
            height=cfg.size,
            width=cfg.size,
            strength=d.strength,
            num_inference_steps=d.steps,
            guidance_scale=d.guidance_scale,
            generator=torch.Generator("cpu").manual_seed(seed),
        ).images[0]
        return np.asarray(image.convert("RGB"))

    return generate


def repair_all(
    cfg: CounterfactualConfig,
    items: list[DefectImage],
    data_root: Path,
    predicted: dict[str, np.ndarray] | None,
    generate: Generate,
    out: Path,
) -> list[dict[str, Any]]:
    """Write one patch per (defect, mask source); the seed depends only on the position."""
    rows: list[dict[str, Any]] = []
    for source in ("gt", "predicted"):
        if source == "predicted" and predicted is None:
            continue
        for n, item in enumerate(items):
            rgb = to_size(load_image(data_root / item.image), cfg.size)
            if source == "gt":
                raw = np.asarray(Image.open(data_root / item.mask).convert("L"))
            else:
                assert predicted is not None
                raw = predicted[item.id]
            mask = repair_mask(raw, cfg.size, cfg.mask_dilation_px)
            row: dict[str, Any] = {
                "id": item.id,
                "source": source,
                "mask_fraction": round(float(mask.mean()), 6),
                "patch": None,
                "ssim_outside": None,
                "seconds": None,
            }
            rows.append(row)
            if not mask.any():
                print(f"{source} {item.id}: empty mask, nothing to repair", flush=True)
                continue
            t0 = time.perf_counter()
            generated = generate(rgb, mask, cfg.prompt(item.category), cfg.diffusion.seed + n)
            seconds = time.perf_counter() - t0
            if generated.shape != rgb.shape:
                raise RuntimeError(f"{item.id}: generated {generated.shape}, expected {rgb.shape}")
            similarity = ssim_outside(rgb, generated, mask, cfg.ssim_window)
            row["patch"] = f"patches/{item.id}_{source}.png"
            row["ssim_outside"] = None if math.isnan(similarity) else round(similarity, 6)
            row["seconds"] = round(seconds, 3)
            save_patch(out / row["patch"], match_channels(generated, rgb), mask)
            print(f"{source} {item.id}: {seconds:.1f} s, ssim {similarity:.3f}", flush=True)
    return rows


def summarise(rows: list[dict[str, Any]]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for source in ("gt", "predicted"):
        done = [r for r in rows if r["source"] == source]
        if not done:
            continue
        metrics[f"{source}_n"] = float(len(done))
        metrics[f"{source}_n_empty_mask"] = float(sum(r["patch"] is None for r in done))
        for key in ("ssim_outside", "seconds"):
            values = [r[key] for r in done if r[key] is not None]
            if values:
                metrics[f"{source}_mean_{key}"] = float(np.mean(values))
    return metrics


def main(argv: list[str] | None = None, load: Any = load_generator) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--predicted-masks", type=Path)
    p.add_argument("--models-root", type=Path, default=ROOT)
    p.add_argument("--limit", type=int, help="smoke run: only the first N defects")
    args = p.parse_args(argv)
    cfg = CounterfactualConfig.load(ROOT / CONFIG)
    items = load_set(ROOT / cfg.set)[: args.limit]
    bad = changed_images(items, ROOT / "eval_sets/vision/mvtec_ad", args.data_root)
    if bad:
        print(f"error: {len(bad)} images differ from the manifests: {bad[:3]}", file=sys.stderr)
        return 2
    predicted = None
    if args.predicted_masks is not None:
        if cfg.predicted_masks.sha256 is None:
            print("error: the config pins no predicted masks", file=sys.stderr)
            return 2
        verify_file(args.predicted_masks, cfg.predicted_masks.sha256)
        predicted = load_masks(args.predicted_masks)
    asset = load_assets(ROOT / "configs/assets.yaml").cloud_asset(cfg.diffusion.model)
    generate = load(cfg, args.models_root / asset.target)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()

    import torch

    name = cfg.version + ("" if args.limit is None else "_smoke")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        rows = repair_all(cfg, items, args.data_root, predicted, generate, out)
        (out / "scores.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        members = {"scores.json": out / "scores.json"}
        members.update({r["patch"]: out / r["patch"] for r in rows if r["patch"]})
        bundle = create_run_bundle(
            args.out_dir / f"{name}.zip",
            members,
            kind="inpaint",
            name=name,
            git_commit=commit,
            repo_root=ROOT,
            inputs=[CONFIG, cfg.set, "configs/assets.yaml"],
            config=cfg.model_dump(mode="json"),
            metrics=summarise(rows),
            environment={
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_device": torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "none",
            },
        )
    print(json.dumps({"bundle": str(bundle), **summarise(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
