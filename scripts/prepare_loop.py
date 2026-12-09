"""Prepare the quality-loop data for the dev stack (``make loop-data``), or check it (``--check``).

    uv run --frozen python scripts/prepare_loop.py           # build IQS_LOOP_DIR
    uv run --frozen python scripts/prepare_loop.py --check   # used by `make up-loop`

Same world as ``scripts/demo_loop.py --phase demo``:
- case library from the reference simulator scenarios (minus the two novel ones);
- one SIMULATED ``tool_wear_m1`` run, linked SYNTHETICALLY (``iqs_sim.linker``) to REAL
  MVTec AD ``metal_nut`` images in ``data/raw/mvtec_ad`` (read-only; never downloaded here).

Layout (``IQS_LOOP_DIR``: environment, then ``.env``, else ``./data/interim/quality_loop``):
    <loop>/library/library.jsonl          mounted read-only into diagnosis
    <loop>/runs/<run-id>/observed/        mounted read-only into diagnosis
    <loop>_world/<run-id>/                full run incl. ground truth + linkage (never mounted)
    <loop>_world/loop_demo.json           what ``scripts/stream_loop_demo.py`` streams
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SCENARIOS = REPO / "configs/simulator/scenarios"
NOVEL_SCENARIOS = ("drive_fault_m1", "handling_error_shift_b")
DEFAULT_LOOP_DIR = "./data/interim/quality_loop"
DEFAULT_POOL = REPO / "data/raw/mvtec_ad"
CATEGORY = "metal_nut"
LIBRARY = Path("library/library.jsonl")


def loop_dir(env_file: Path = REPO / ".env") -> Path:
    """IQS_LOOP_DIR as compose resolves it: shell environment, then .env, then the default."""
    value = os.environ.get("IQS_LOOP_DIR")
    if not value and env_file.is_file():
        from dotenv import dotenv_values

        value = dotenv_values(env_file).get("IQS_LOOP_DIR")
    path = Path(value or DEFAULT_LOOP_DIR)
    return path if path.is_absolute() else (REPO / path).resolve()


def world_dir(loop: Path) -> Path:
    return loop.with_name(f"{loop.name}_world")


def check_message(loop: Path) -> str | None:
    """``None`` when the loop data is in place, else what to do (one clear message)."""
    runs = loop / "runs"
    if (loop / LIBRARY).is_file() and any(runs.glob("*/observed")):
        return None
    return (
        f"quality-loop data missing in {loop} (no {LIBRARY} or runs/<id>/observed): "
        "run `make loop-data` first (see README, 'Quality loop in the dashboard')."
    )


def build_library(path: Path, root: Path) -> int:
    """Case library from the reference scenarios (simulator ground-truth causes)."""
    from iqs_common.taxonomy import load_taxonomy
    from iqs_diagnosis.evaluation.labels import load_case_label
    from iqs_diagnosis.ingestion.simulator import load_case
    from iqs_diagnosis.retrieval.library import LibraryRecord, write_library_file
    from iqs_diagnosis.symptoms import extract_profile
    from iqs_diagnosis.symptoms.vocabulary import load_vocabulary
    from iqs_sim.pipeline import run_scenario
    from iqs_sim.scenarios import load_scenario

    taxonomy = load_taxonomy(REPO / "configs/taxonomy/causes.yaml")
    vocab = load_vocabulary(REPO / "configs/diagnosis/symptoms.yaml")
    records = []
    for sc in sorted(SCENARIOS.glob("*.yaml")):
        if sc.stem in NOVEL_SCENARIOS:
            continue
        run = root / sc.stem
        run_scenario(load_scenario(sc), run, taxonomy)
        case, label = load_case(run), load_case_label(run)
        if case is not None and label is not None:
            records.append(
                LibraryRecord(
                    profile=extract_profile(case, vocab),
                    cause_code=label.cause_code,
                    source="simulator",
                    confirmed_by="simulator_ground_truth",
                )
            )
    write_library_file(path, records)
    return len(records)


def build_world(
    loop: Path, world_root: Path, scenario_name: str, seed: int, run_id: str, pool: Path
) -> dict[str, Any]:
    """Library + one linked run. Only ``observed/`` is copied under ``loop`` (mounted)."""
    from iqs_common.taxonomy import load_taxonomy
    from iqs_sim.linker import LinkageConfig, write_linkage
    from iqs_sim.pipeline import run_scenario
    from iqs_sim.scenarios import load_scenario

    for d in (loop / "library", loop / "runs", world_root):
        if d.exists():
            shutil.rmtree(d)
    loop.mkdir(parents=True, exist_ok=True)
    n_lib = build_library(loop / LIBRARY, world_root / "library_runs")
    taxonomy = load_taxonomy(REPO / "configs/taxonomy/causes.yaml")
    scenario = load_scenario(SCENARIOS / f"{scenario_name}.yaml").with_overrides(seed=seed)
    world = world_root / run_id
    run_scenario(scenario, world, taxonomy)
    cfg = LinkageConfig.load(REPO / "configs/simulator/image_linkage.yaml")
    info = write_linkage(world, pool, CATEGORY, cfg)  # writes into the world dir only
    shutil.copytree(world / "observed", loop / "runs" / run_id / "observed")
    # Containers run as uid 10001: the mounted tree must be world-readable.
    for p in [loop, *loop.rglob("*")]:
        p.chmod(0o755 if p.is_dir() else 0o644)
    return {
        "world": world,
        "library_cases": n_lib,
        "linkage_info": {k: v for k, v in info.items() if isinstance(v, str | int | float)},
    }


def build_synthetic_world(
    loop: Path, world_root: Path, category: str, seed: int, run_id: str
) -> dict[str, Any]:
    """Zero-download world (``make demo``): SYNTHETIC stripe images (``iqs_vision.testing``),
    a tiny random-init PatchCore fitted on them, the same case library and a SIMULATED
    ``tool_wear_m1`` run linked SYNTHETICALLY with the linkage config's ``toy`` rules.

    Images stay in ``<world_root>/images`` (host side; the demo sends them over HTTP); the
    model goes to ``<loop>/models/patchcore`` (mounted read-only into vision)."""
    from iqs_common.taxonomy import load_taxonomy
    from iqs_sim.linker import LinkageConfig, write_linkage
    from iqs_sim.pipeline import run_scenario
    from iqs_sim.scenarios import load_scenario
    from iqs_vision.testing import make_tiny_model

    for d in (loop / "library", loop / "runs", loop / "models", world_root):
        if d.exists():
            shutil.rmtree(d)
    loop.mkdir(parents=True, exist_ok=True)
    n_lib = build_library(loop / LIBRARY, world_root / "library_runs")
    pool = world_root / "images"
    make_tiny_model(loop / "models/patchcore", pool, category)  # also writes the images
    taxonomy = load_taxonomy(REPO / "configs/taxonomy/causes.yaml")
    scenario = load_scenario(SCENARIOS / "tool_wear_m1.yaml").with_overrides(seed=seed)
    world = world_root / run_id
    run_scenario(scenario, world, taxonomy)
    cfg = LinkageConfig.load(REPO / "configs/simulator/image_linkage.yaml")
    cfg = cfg.model_copy(update={"categories": {category: cfg.categories["toy"]}})
    write_linkage(world, pool, category, cfg)
    shutil.copytree(world / "observed", loop / "runs" / run_id / "observed")
    for p in [loop, *loop.rglob("*")]:  # containers run as uid 10001
        p.chmod(0o755 if p.is_dir() else 0o644)
    return {"world": world, "pool": pool, "library_cases": n_lib}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check that the data is in place")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pool", type=Path, default=DEFAULT_POOL, help="image root (read-only)")
    args = ap.parse_args()
    loop = loop_dir()
    if args.check:
        msg = check_message(loop)
        if msg:
            print(f"error: {msg}", file=sys.stderr)
            return 1
        return 0
    if not (args.pool / CATEGORY).is_dir():
        print(
            f"error: images missing: {args.pool / CATEGORY}. Link MVTec AD read-only to "
            f"{args.pool} (see data/README.md); nothing is downloaded here.",
            file=sys.stderr,
        )
        return 1
    run_id = f"run-de{args.seed:010x}"
    world_root = world_dir(loop)
    try:
        w = build_world(loop, world_root, "tool_wear_m1", args.seed, run_id, args.pool)
    except PermissionError as exc:
        print(
            f"error: {exc}. A folder Docker created as root (from a failed `make up-loop`) "
            "cannot be written: remove it or set IQS_LOOP_DIR elsewhere in .env.",
            file=sys.stderr,
        )
        return 1
    (world_root / "loop_demo.json").write_text(
        json.dumps(
            {"run_id": run_id, "category": CATEGORY, "pool": str(args.pool.resolve())}, indent=2
        )
        + "\n"
    )
    print(
        f"loop data ready: {loop} (library {w['library_cases']} cases, run {run_id}; "
        f"ground truth in {world_root}, not mounted). Next: make up-loop && make loop-demo"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
