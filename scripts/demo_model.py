"""One real detector for the dashboard (``make demo-model CATEGORY=bottle ...``).

    make demo-model CATEGORY=bottle ARCHIVE=~/Downloads/mvtec_anomaly_detection.tar.xz APPROVE=yes

MVTec AD asks for a form before download, so the archive is fetched by hand from
https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads; nothing here downloads it.
Steps, each timed:

1. show the dataset and backbone licences; refuse without approval (``APPROVE=yes``);
2. images: if ``data/raw/mvtec_ad/<category>`` already matches the committed split manifest
   (SHA-256 per image), use it as is (read-only); otherwise verify the archive's SHA-256 in
   place and extract only that category (``ARCHIVE=...``; never into a linked folder);
3. backbone weights (``configs/assets.yaml``): verified if present, else downloaded from the
   allowlisted URL with the same approval;
4. CPU training, deploy protocol (``scripts/train_detector.py``): fit on the ``fit`` split;
5. conformal threshold from the unseen ``calib`` split (``scripts/calibrate.py``).

Writes ``<models-dir>/<category>/deploy/`` (model.pt, metrics.json, scores.json,
calibration.json, demo_model_timing.json) and refuses to replace an existing model unless
``FORCE=yes``. MLflow logging is off. Licence of the images: CC BY-NC-SA 4.0 (non-commercial;
never commit or re-host them).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from iqs_common.assets import AssetError

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "configs/assets.yaml"
CONFIG = REPO / "configs/vision/patchcore.yaml"
MANIFESTS = REPO / "eval_sets/vision/mvtec_ad"
DATASET = "mvtec_ad"
TIMING_FILE = "demo_model_timing.json"


class DemoModelError(RuntimeError):
    """A step cannot run; the message says what to do."""


def log(msg: str) -> None:
    print(f"[demo-model {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_category(category: str) -> Path:
    from iqs_vision.data.mvtec import CATEGORIES

    manifest = MANIFESTS / f"{category}.json"
    if category not in CATEGORIES or not manifest.is_file():
        raise DemoModelError(
            f"unknown MVTec AD category {category!r}; one of: {', '.join(CATEGORIES)}"
        )
    return manifest


def show_licences_and_approve(approve: bool) -> tuple[Any, Any]:
    from iqs_common.assets import load_assets

    assets = load_assets(ASSETS)
    data = assets.dataset(DATASET)
    weights_name = yaml.safe_load(CONFIG.read_text())["weights"]
    weights = assets.model(weights_name)
    print(f"dataset  {data.title}\n  source  {data.source}\n  licence {data.licence}", flush=True)
    print(
        f"backbone {weights_name}\n  source  {weights.url}\n  licence {weights.licence}", flush=True
    )
    if not approve:
        raise DemoModelError(
            "needs explicit approval after reading the licences above: re-run with APPROVE=yes "
            "(make) or --approve"
        )
    return data, weights


def images_present(manifest_path: Path, data_root: Path) -> bool:
    from iqs_vision.data.splits import SplitManifest, verify_on_disk

    manifest = SplitManifest.load(manifest_path)
    category_dir = data_root / manifest.entries[0].path.split("/", 1)[0]
    if not category_dir.is_dir():
        return False
    bad = verify_on_disk(manifest, data_root)
    if bad:
        raise DemoModelError(
            f"{len(bad)} images in {category_dir} are missing or differ from {manifest_path.name} "
            f"(e.g. {bad[0]}): fix or remove that folder, then re-run"
        )
    return True


def import_category(category: str, archive: Path | None, data_root: Path, data: Any) -> None:
    from iqs_common.assets import extract_tar, verify_file

    if archive is None:
        raise DemoModelError(
            f"images for {category!r} are not in {data_root}. Download the MVTec AD archive by "
            f"hand ({data.source}, a form is required), then re-run with ARCHIVE=<path to "
            f"{data.filename}>"
        )
    if not archive.is_file():
        raise DemoModelError(f"archive not found: {archive}")
    if data_root.is_symlink():
        raise DemoModelError(
            f"{data_root} is a link to {data_root.resolve()}: extracting would write there. "
            "Extract into that folder yourself, or remove the link and re-run"
        )
    log(f"verifying the archive's SHA-256 in place ({archive.stat().st_size / 1e9:.2f} GB)")
    verify_file(archive, data.sha256)
    log(f"extracting only {category}/ into {data_root}")
    extract_tar(archive, data_root, only=[category])


def ensure_weights(weights: Any) -> str:
    from iqs_common.assets import download_verified, verify_file

    dest = REPO / weights.target
    if dest.is_file():
        verify_file(dest, weights.sha256)
        return f"present, checksum ok ({dest.relative_to(REPO)})"
    download_verified(weights.url, dest, weights.sha256)
    return f"downloaded, checksum ok ({dest.relative_to(REPO)})"


def cpu_name() -> str:
    """CPU model from /proc/cpuinfo (Linux, WSL2), else what platform knows."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _script(name: str) -> Callable[[list[str] | None], int]:
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    main: Callable[[list[str] | None], int] = mod.main
    return main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--category", required=True)
    ap.add_argument("--archive", type=Path, help="the hand-downloaded MVTec AD archive")
    ap.add_argument("--approve", action="store_true", help="the licences shown are accepted")
    ap.add_argument("--force", action="store_true", help="replace an existing model")
    ap.add_argument("--data-root", type=Path, default=REPO / "data/raw" / DATASET)
    ap.add_argument("--models-dir", type=Path, default=REPO / "models/patchcore")
    args = ap.parse_args(argv)
    out = args.models_dir / args.category / "deploy"
    timing: dict[str, float] = {}
    t_all = time.perf_counter()

    def step(name: str, fn: Callable[[], Any]) -> Any:
        t0 = time.perf_counter()
        result = fn()
        timing[name] = round(time.perf_counter() - t0, 1)
        log(f"{name}: {timing[name]} s")
        return result

    try:
        manifest = check_category(args.category)
        data, weights = show_licences_and_approve(args.approve)
        if (out / "model.pt").exists() and not args.force:
            raise DemoModelError(
                f"a model already exists in {out}: keep it, or re-run with FORCE=yes"
            )
        if step("images_verify", lambda: images_present(manifest, args.data_root)):
            log(f"images for {args.category} already present and verified; not re-imported")
        else:
            step(
                "images_import",
                lambda: import_category(args.category, args.archive, args.data_root, data),
            )
            if not step(
                "images_verify_after_import", lambda: images_present(manifest, args.data_root)
            ):
                raise DemoModelError(f"{args.category}/ not found in the archive's extract")
        log(f"backbone weights: {step('weights', lambda: ensure_weights(weights))}")
        common = ["--categories", args.category, "--data-root", str(args.data_root)]
        common += ["--models-dir", str(args.models_dir), "--no-mlflow"]
        log("training on CPU (deploy protocol: fit split only)")
        if step(
            "train",
            lambda: _script("train_detector")([*common, "--protocol", "deploy", "--no-verify"]),
        ):
            raise DemoModelError("training failed (see above)")
        log("conformal threshold from the unseen calib split")
        if step("calibrate", lambda: _script("calibrate")(common)):
            raise DemoModelError("calibration failed (see above)")
    except (DemoModelError, AssetError) as exc:  # AssetError: checksum or download problem
        print(f"error: {exc}", file=sys.stderr)
        return 1

    import torch

    timing["total"] = round(time.perf_counter() - t_all, 1)
    record = {
        "category": args.category,
        "protocol": "deploy",
        "timing_s": timing,
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / TIMING_FILE).write_text(json.dumps(record, indent=2) + "\n")
    metrics = json.loads((out / "metrics.json").read_text())
    cal = json.loads((out / "calibration.json").read_text())
    log(f"done in {timing['total']} s: {out}")
    print(json.dumps({"timing_s": timing, "metrics": metrics.get("metrics", metrics)}, indent=1))
    print(f"conformal threshold: {cal['threshold']} (alpha policy {cal.get('alpha_policy')})")
    if args.models_dir.resolve() == (REPO / "models/patchcore").resolve():
        print(
            "Next: make up PROFILES=apps, open http://localhost:8501 -> Defect Inspection, "
            f"category {args.category}, upload e.g. {args.data_root / args.category}/test/*/000.png"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
