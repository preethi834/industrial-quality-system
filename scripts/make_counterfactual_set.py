"""Freeze the inputs of the counterfactual experiment (step 8g), before any repair is run.

    uv run python scripts/make_counterfactual_set.py list
    uv run python scripts/make_counterfactual_set.py masks --local-root <repo with data + models>

list   60 defective MVTec AD test images (4 per category, seeded) from the committed split
       manifests -> eval_sets/vision/counterfactual_mvtec_v1.json. Paths only.
masks  PatchCore's own masks for them (anomaly map >= the calibrated threshold) -> a
       git-ignored JSON under data/interim/, to be attached on Kaggle as a private input.
       Prints the SHA-256 that belongs in configs/vision/counterfactual.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from iqs_common.assets import sha256_file
from iqs_vision.data.mvtec import CATEGORIES
from iqs_vision.data.preprocess import image_to_tensor, load_image
from iqs_vision.data.splits import SplitManifest
from iqs_vision.explain.counterfactual import (
    CounterfactualConfig,
    changed_images,
    load_set,
    save_masks,
    select_defects,
)
from iqs_vision.inference.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "eval_sets/vision/mvtec_ad"
PER_CATEGORY = 4
SEED = 8007


def build_list() -> dict[str, object]:
    manifests = [SplitManifest.load(MANIFESTS / f"{c}.json") for c in CATEGORIES]
    items = select_defects(manifests, PER_CATEGORY, SEED)
    return {
        "dataset": "mvtec_ad",
        "per_category": PER_CATEGORY,
        "seed": SEED,
        "items": [i.model_dump() for i in items],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", choices=["list", "masks"])
    p.add_argument("--config", type=Path, default=ROOT / "configs/vision/counterfactual.yaml")
    p.add_argument("--local-root", type=Path, default=ROOT, help="holds data/raw and models/")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/interim/counterfactual")
    args = p.parse_args(argv)
    cfg = CounterfactualConfig.load(args.config)
    if args.command == "list":
        path = ROOT / cfg.set
        path.write_text(json.dumps(build_list(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {path}")
        return 0
    items = load_set(ROOT / cfg.set)
    data = args.local_root / "data/raw/mvtec_ad"
    bad = changed_images(items, MANIFESTS, data)
    if bad:
        print(f"error: {len(bad)} images differ from the manifests: {bad[:3]}", file=sys.stderr)
        return 2
    registry = ModelRegistry(
        args.local_root / "models/patchcore",
        "deploy",
        assets_file=ROOT / "configs/assets.yaml",
        assets_root=args.local_root,
        cache_size=1,
    )
    masks = {}
    for item in items:
        det, info = registry.get(item.category)
        if info.calibration is None or info.threshold is None:
            print(f"error: {item.category} has no calibrated threshold", file=sys.stderr)
            return 2
        x = image_to_tensor(load_image(data / item.image), det.image_size)[None]
        masks[item.id] = det.predict(x).maps[0] >= info.threshold
        print(f"{item.id}: {100 * masks[item.id].mean():.1f} % of the image", flush=True)
    out = args.out_dir / cfg.predicted_masks.file
    save_masks(out, masks)
    empty = [k for k, m in masks.items() if not m.any()]
    print(f"wrote {out}\nempty masks (nothing above the threshold): {empty}")
    print(f"sha256 {sha256_file(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
