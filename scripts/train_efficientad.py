"""Train EfficientAD on one MVTec AD category (GPU; run from finetune/efficientad on
Kaggle) and write a run bundle for scripts/import_run_bundle.py.

    python scripts/train_efficientad.py --category bottle

Nothing is downloaded here: the teacher weights and ImageNette (penalty loss) come from
`scripts/kaggle_session.py fetch efficientad_teacher imagenette2 --approve`, and MVTec AD
must already be under --data-root; it is checked against the committed manifest (same
images, same splits). Protocol: official (train images only), evaluated with the same
pipeline as PatchCore. A seeded 10 % of the train images is held out of training and sets
the map normalisation, so no test image influences the model. With --max-steps the bundle
is named *_smoke.zip: it proves the pipeline works and is not a result.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from iqs_vision.bundles import create_bundle
from iqs_vision.data.dataset import ManifestDataset
from iqs_vision.data.mvtec import scan_category
from iqs_vision.data.splits import SplitManifest, verify_on_disk
from iqs_vision.detectors.efficientad import (
    EfficientADConfig,
    EfficientADDetector,
    split_norm_holdout,
)
from iqs_vision.pipeline import evaluate, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def find_teacher(teacher_dir: Path, model_size: str) -> Path:
    hits = sorted(teacher_dir.rglob(f"pretrained_teacher_{model_size}.pth"))
    if not hits:
        raise FileNotFoundError(f"no pretrained_teacher_{model_size}.pth below {teacher_dir}")
    return hits[0]


def train(
    cfg: EfficientADConfig,
    manifest: SplitManifest,
    data_root: Path,
    teacher: Path,
    imagenette_dir: Path,
    work_dir: Path,
) -> tuple[EfficientADDetector, int]:
    """Train on the kept train images; normalise the maps on the held-out ones."""
    import torch
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import EfficientAd
    from lightning.pytorch.callbacks import Callback

    kept, held = split_norm_holdout(manifest, cfg.norm_holdout_fraction, cfg.seed)

    class TrainOnly(MVTecAD):
        """anomalib's datamodule restricted to the kept train images."""

        def _create_val_split(self) -> None:
            full = self.train_data
            # anomalib resolves links; on Kaggle the data root may be one.
            base = data_root.resolve()
            rel = [Path(p).relative_to(base).as_posix() for p in full.samples["image_path"]]
            parts = []
            for entries in (kept, held):
                want = {e.path for e in entries}
                idx = [i for i, p in enumerate(rel) if p in want]
                if len(idx) != len(entries):
                    raise RuntimeError("anomalib's train set differs from the manifest")
                parts.append(full.subsample(idx))
            self.train_data, self.val_data = parts

    class LocalTeacher(EfficientAd):
        """Loads the verified teacher file instead of downloading it."""

        def prepare_pretrained_model(self) -> None:
            state = torch.load(teacher, map_location=self.device, weights_only=True)
            self.model.teacher.load_state_dict(state)

    class Progress(Callback):
        def on_train_start(self, *_: Any) -> None:
            self.t0 = time.perf_counter()

        def on_train_batch_end(self, trainer: Any, *_: Any) -> None:
            step = trainer.global_step
            if step and step % max(1, cfg.max_steps // 20) == 0:
                mins = (time.perf_counter() - self.t0) / 60
                left = mins * (cfg.max_steps - step) / step
                print(f"step {step}/{cfg.max_steps}, {mins:.1f} min, {left:.0f} left", flush=True)

    seed_everything(cfg.seed)
    dm = TrainOnly(
        root=data_root,
        category=manifest.category,
        train_batch_size=cfg.batch_size,
        eval_batch_size=8,
        num_workers=2,
        val_split_mode="from_train",
        seed=cfg.seed,
    )
    model = LocalTeacher(
        imagenet_dir=imagenette_dir,
        model_size=cfg.model_size,
        teacher_out_channels=cfg.teacher_out_channels,
        padding=cfg.padding,
        pad_maps=cfg.pad_maps,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )
    engine = Engine(
        max_steps=cfg.max_steps,
        default_root_dir=work_dir,
        logger=False,
        enable_progress_bar=False,
        callbacks=[Progress()],
        accelerator="auto",
        devices=1,
        # No validation loop: anomalib sets the quantiles only when an epoch ends, so a run
        # that stops between epochs would keep old ones (or none). They are set below.
        limit_val_batches=0,
    )
    engine.fit(model=model, datamodule=dm)
    if model.trainer.global_step != cfg.max_steps:
        raise RuntimeError(f"stopped at step {model.trainer.global_step} of {cfg.max_steps}")

    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    ds = ManifestDataset(held, data_root, cfg.image_size, normalize=False)
    batches: Any = [
        SimpleNamespace(image=ds[i]["image"][None], gt_label=torch.zeros(1)) for i in range(len(ds))
    ]
    model.model.quantiles.update(model.map_norm_quantiles(batches))
    return EfficientADDetector(cfg, model.model.cpu()), len(held)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--category", required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs/vision/efficientad.yaml")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/raw/mvtec_ad")
    p.add_argument("--manifests", type=Path, default=ROOT / "eval_sets/vision/mvtec_ad")
    p.add_argument("--imagenette-dir", type=Path, default=ROOT / "data/raw/imagenette")
    p.add_argument("--teacher-dir", type=Path, default=ROOT / "models/weights/efficientad_teacher")
    p.add_argument("--work-dir", type=Path, default=ROOT / "models/efficientad_work")
    p.add_argument("--out-dir", type=Path, default=ROOT / "release/bundles")
    p.add_argument("--max-steps", type=int, default=None, help="smoke run: fewer steps")
    args = p.parse_args(argv)

    import torch

    raw = yaml.safe_load(args.config.read_text())
    if args.max_steps is not None:
        raw["max_steps"] = args.max_steps
    cfg = EfficientADConfig.model_validate(raw)
    scan_category(args.data_root, args.category)  # raises instead of letting anomalib download
    manifest = SplitManifest.load(args.manifests / f"{args.category}.json")
    bad = verify_on_disk(manifest, args.data_root)
    if bad:
        print(f"error: {len(bad)} images differ from the manifest, e.g. {bad[0]}", file=sys.stderr)
        return 2
    if not (args.imagenette_dir / "imagenette2").is_dir():
        print(
            f"error: ImageNette not found in {args.imagenette_dir}; run "
            "scripts/kaggle_session.py fetch efficientad_teacher imagenette2 --approve",
            file=sys.stderr,
        )
        return 2
    try:
        teacher = find_teacher(args.teacher_dir, cfg.model_size)
    except FileNotFoundError as exc:
        print(f"error: {exc}; run scripts/kaggle_session.py fetch first", file=sys.stderr)
        return 2

    work = args.work_dir / args.category
    t0 = time.perf_counter()
    det, n_held = train(cfg, manifest, args.data_root, teacher, args.imagenette_dir, work)
    minutes = (time.perf_counter() - t0) / 60
    metrics, _ = evaluate(det, manifest, args.data_root, "official", 8)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "train_minutes": f"{minutes:.1f}",
        "n_norm_holdout": str(n_held),
    }
    model_file = work / "model.pt"
    det.save(model_file, metadata={"category": args.category, "metrics": metrics})
    suffix = "" if args.max_steps is None else "_smoke"
    bundle = create_bundle(
        args.out_dir / f"efficientad_{args.category}{suffix}.zip",
        model_file,
        detector="efficientad",
        category=args.category,
        protocol="official",
        git_commit=commit,
        manifest_fingerprint=manifest.fingerprint(),
        config=cfg.model_dump(mode="json"),
        metrics=metrics,
        environment=env,
    )
    print(json.dumps({"bundle": str(bundle), **metrics}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
