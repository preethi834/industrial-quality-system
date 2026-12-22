"""Steps shared by the Kaggle notebooks in finetune/ (run on Kaggle, not locally).

    python scripts/kaggle_session.py data  --out /tmp/iqs/mvtec_ad
    python scripts/kaggle_session.py fetch efficientad_teacher imagenette2 --approve
    python scripts/kaggle_session.py check-output

data          finds the private MVTec AD input below /kaggle/input and leaves a folder with
              the categories at --out: the archive is SHA-256 checked and extracted; a folder
              Kaggle already unpacked is linked (the split manifests check every image later).
fetch         downloads assets from the `cloud` section of configs/assets.yaml. Refuses outside
              Kaggle and without --approve; verifies size and checksum of every file.
check-output  fails if /kaggle/working holds anything but valid run bundles, so that no
              dataset image can end up in the notebook's output.
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

from iqs_common.assets import (
    AssetError,
    ChecksumMismatchError,
    CloudAsset,
    download_cloud_file,
    extract_tar,
    load_assets,
    require_approval,
    verify_file,
)
from iqs_common.run_bundle import BUNDLE_FORMAT, RunBundleError, bundle_format, read_run_bundle

ROOT = Path(__file__).resolve().parents[1]
INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
DATASET = "mannarupreethi/mvtec-ad-private"
# Written into /kaggle/working by Kaggle itself, not by us.
KAGGLE_FILES = {"__notebook__.ipynb", "__output__.json", ".virtual_documents"}


def on_kaggle() -> bool:
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def find_dataset_root(base: Path) -> Path | None:
    """The folder that directly holds the MVTec AD categories, if one was unpacked."""
    # Bounded depth: a full walk would list thousands of images.
    for depth in range(6):
        for hit in sorted(base.glob("*/" * depth + "bottle/train/good")):
            return hit.parents[2]
    return None


def prepare_data(base: Path, out: Path, assets_file: Path) -> str:
    asset = load_assets(assets_file).dataset("mvtec_ad")
    if (out / "bottle/train/good").is_dir():
        return f"{out} is already prepared"
    archives = [p for p in sorted(base.rglob(asset.filename)) if p.is_file()]
    if archives:
        print(f"verifying {archives[0]} (about a minute)", flush=True)
        verify_file(archives[0], asset.sha256)
        print("sha256 ok; extracting (several minutes)", flush=True)
        extract_tar(archives[0], out)
        return f"extracted to {out}"
    root = find_dataset_root(base)
    if root is None:
        raise AssetError(
            f"no {asset.filename} and no unpacked MVTec AD below {base}: attach the private "
            f"dataset {DATASET} (Add Input -> Your Datasets)"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.symlink_to(root, target_is_directory=True)
    return f"{out} -> {root} (unpacked by Kaggle: images are checked against the manifests)"


def _extract(archive: Path, target: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)  # drops absolute paths and '..' components
    else:
        extract_tar(archive, target)


def fetch(name: str, asset: CloudAsset, root: Path) -> None:
    target = root / asset.target
    done = target / ".extracted"
    if asset.extract and done.is_file():
        print("  already extracted")
        return
    for f in asset.files:
        dest = target.with_name(target.name + "_archives") / f.path if asset.extract else None
        dest = dest or target / f.path
        if dest.is_file():
            f.verify(dest)
        else:
            download_cloud_file(asset.url(f), dest, f)
        print(f"  {f.path}: {f.size_bytes:,} B, checksum ok", flush=True)
        if asset.extract:
            _extract(dest, target)
            dest.unlink()
    if asset.extract:
        done.touch()
    print(f"  {name} ready in {target}")


def check_output(working: Path) -> list[str]:
    """Problems with the notebook output; empty when it holds only valid bundles."""
    problems: list[str] = []
    n_bundles = 0
    for p in sorted(q for q in working.rglob("*") if not q.is_dir()):
        rel = p.relative_to(working)
        if rel.parts[0] in KAGGLE_FILES:
            continue
        if p.is_symlink() or p.suffix != ".zip":
            problems.append(f"{rel}: not a run bundle")
            continue
        try:
            fmt = bundle_format(p)
            if fmt == BUNDLE_FORMAT:
                read_run_bundle(p)
            elif fmt == 1:
                with zipfile.ZipFile(p) as z:
                    if sorted(z.namelist()) != ["bundle.json", "model.pt"]:
                        raise RunBundleError("unexpected members in a detector bundle")
            else:
                raise RunBundleError(f"unknown bundle format {fmt}")
        except RunBundleError as exc:
            problems.append(f"{rel}: {exc}")
        else:
            n_bundles += 1
            print(f"ok {rel} ({p.stat().st_size / 1e6:.1f} MB)")
    if not n_bundles:
        problems.append("no valid run bundle found")
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--assets", type=Path, default=ROOT / "configs" / "assets.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("data")
    d.add_argument("--input", type=Path, default=INPUT)
    d.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("fetch")
    f.add_argument("names", nargs="+")
    f.add_argument("--approve", action="store_true")
    f.add_argument("--root", type=Path, default=ROOT)
    c = sub.add_parser("check-output")
    c.add_argument("--working", type=Path, default=WORKING)
    args = p.parse_args(argv)
    try:
        if args.command == "data":
            print(prepare_data(args.input, args.out, args.assets))
        elif args.command == "fetch":
            assets = load_assets(args.assets)
            chosen = {n: assets.cloud_asset(n) for n in args.names}
            for name, a in chosen.items():
                print(f"{name}: {a.title}\n  {a.base_url} @ {a.revision}")
                print(f"  {a.size_bytes / 1e6:.1f} MB, licence {a.licence}")
            require_approval(args.approve, f"downloading {', '.join(chosen)}")
            if not on_kaggle():
                raise AssetError("these downloads are approved for Kaggle sessions only")
            for name, a in chosen.items():
                print(f"fetching {name}", flush=True)
                fetch(name, a, args.root)
        else:
            problems = check_output(args.working)
            for problem in problems:
                print(f"error: {problem}", file=sys.stderr)
            return 1 if problems else 0
    except (AssetError, ChecksumMismatchError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
