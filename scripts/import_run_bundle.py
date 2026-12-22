"""Import a run bundle trained on a cloud GPU (finetune/efficientad) and verify it on CPU.

    uv run python scripts/import_run_bundle.py ~/Downloads/efficientad_bottle.zip

Checks the bundle (members, checksums, manifest fingerprint, git commit), installs the
model to models/<detector>/<category>/<protocol>/, re-evaluates it locally on CPU with
the same pipeline as PatchCore, and logs one MLflow run (tag source=cloud) with both
the cloud metrics and the local ones. Exit code 1 if the local image AUROC differs from
the cloud one by more than --tolerance (default 0.005).

A detector bundle must have been trained with the committed --config. A smoke run (fewer
steps) is not a result: --smoke accepts it and installs it to models/<detector>_smoke/.

Bundles of other kinds (inpaint, lora; iqs_common.run_bundle) are checked the same way
(members, checksums, git commit, committed input files) and installed to
models/<kind>/<name>/ with one MLflow run holding the cloud metrics; their local
evaluation is a separate script.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from iqs_common.run_bundle import (
    BUNDLE_FORMAT,
    RunBundleError,
    bundle_format,
    check_inputs,
    read_run_bundle,
)
from iqs_vision.bundles import BundleError, check_against_repo, read_bundle
from iqs_vision.data.splits import SplitManifest
from iqs_vision.detectors.efficientad import EfficientADConfig, EfficientADDetector
from iqs_vision.pipeline import evaluate
from iqs_vision.tracking import mlflow_run

ROOT = Path(__file__).resolve().parents[1]


def commit_known(commit: str) -> bool:
    r = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=ROOT, capture_output=True
    )
    return r.returncode == 0


def import_other(args: argparse.Namespace) -> int:
    """Install a format-2 bundle (inpaint, lora)."""
    try:
        info, members = read_run_bundle(args.bundle)
        check_inputs(info, ROOT, commit_known(info.git_commit))
    except RunBundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out = args.models_root / info.kind / info.name
    if out.exists():
        print(f"error: {out} exists; move it away to import again", file=sys.stderr)
        return 2
    for name, data in members.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    meta = info.model_dump(mode="json")
    (out / "bundle.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    result: dict[str, object] = {"kind": info.kind, "name": info.name, "cloud": info.metrics}
    with mlflow_run(
        f"cloud-{info.kind}",
        f"{info.name}-import",
        tracking_dir=args.mlruns,
        params={**info.config, "bundle_git_commit": info.git_commit},
        tags={"source": "cloud", **{f"cloud_{k}": v for k, v in info.environment.items()}},
        enabled=not args.no_mlflow,
    ) as run:
        if run is not None:
            import mlflow

            mlflow.log_metrics({f"cloud_{k}": v for k, v in info.metrics.items()})
            mlflow.log_dict(meta, "bundle.json")
            result["mlflow_run_id"] = run.info.run_id
    print(f"installed {info.kind}/{info.name} -> {out}")
    print(json.dumps(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("bundle", type=Path)
    p.add_argument("--data-root", type=Path, default=ROOT / "data/raw/mvtec_ad")
    p.add_argument("--manifests", type=Path, default=ROOT / "eval_sets/vision/mvtec_ad")
    p.add_argument("--models-root", type=Path, default=ROOT / "models")
    p.add_argument("--mlruns", type=Path, default=ROOT / "mlruns")
    p.add_argument("--tolerance", type=float, default=0.005)
    p.add_argument("--config", type=Path, default=ROOT / "configs/vision/efficientad.yaml")
    p.add_argument("--smoke", action="store_true", help="accept a smoke run; kept separate")
    p.add_argument("--no-eval", action="store_true", help="install without CPU re-evaluation")
    p.add_argument("--no-mlflow", action="store_true")
    args = p.parse_args(argv)
    try:
        if bundle_format(args.bundle) == BUNDLE_FORMAT:
            return import_other(args)
    except RunBundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        info, model_bytes = read_bundle(args.bundle)
        if info.detector != "efficientad":
            raise BundleError(f"unsupported detector {info.detector!r}")
        manifest = SplitManifest.load(args.manifests / f"{info.category}.json")
        check_against_repo(info, manifest.fingerprint(), commit_known(info.git_commit))
        committed = EfficientADConfig.model_validate(yaml.safe_load(args.config.read_text()))
        changed = {
            k: (info.config.get(k), v)
            for k, v in committed.model_dump(mode="json").items()
            if info.config.get(k) != v
        }
        if changed and not (args.smoke and set(changed) == {"max_steps"}):
            raise BundleError(f"trained with other settings than {args.config.name}: {changed}")
    except (BundleError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    detector_dir = info.detector + ("_smoke" if changed else "")
    out = args.models_root / detector_dir / info.category / info.protocol
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.pt").write_bytes(model_bytes)
    det, _ = EfficientADDetector.load(out / "model.pt")
    print(f"installed {detector_dir}/{info.category}/{info.protocol} -> {out}")
    result: dict[str, object] = {"category": info.category, "cloud": info.metrics}
    status = 0
    with mlflow_run(
        f"{detector_dir}-mvtec_ad",
        f"{info.category}-{info.protocol}-import",
        tracking_dir=args.mlruns,
        params={
            **info.config,
            "category": info.category,
            "protocol": info.protocol,
            "manifest_fingerprint": info.manifest_fingerprint,
            "bundle_git_commit": info.git_commit,
        },
        tags={
            "detector": info.detector,
            "category": info.category,
            "source": "cloud",
            **{f"cloud_{k}": v for k, v in info.environment.items()},
        },
        enabled=not args.no_mlflow,
    ) as run:
        logged = {f"cloud_{k}": v for k, v in info.metrics.items()}
        if not args.no_eval:
            local, _ = evaluate(det, manifest, args.data_root, info.protocol, 8)  # type: ignore[arg-type]
            logged.update({f"local_{k}": v for k, v in local.items()})
            result["local"] = local
            if "image_auroc" in info.metrics:
                diff = abs(local["image_auroc"] - info.metrics["image_auroc"])
                logged["abs_diff_image_auroc"] = diff
                result["reproduced"] = diff <= args.tolerance
                status = 0 if diff <= args.tolerance else 1
        if run is not None:
            import mlflow

            mlflow.log_metrics(logged)
            mlflow.log_dict(info.raw, "bundle.json")
            result["mlflow_run_id"] = run.info.run_id
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(json.dumps(result, default=float))
    return status


if __name__ == "__main__":
    sys.exit(main())
