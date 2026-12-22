"""Train EfficientAD categories in the committed order, one process per GPU (Kaggle).

    python scripts/run_efficientad_queue.py --data-root /tmp/iqs/mvtec_ad \
        --out-dir /kaggle/working [--done bottle toothbrush] [--smoke]

The order is configs/vision/efficientad_queue.yaml. A new category starts only if it should
still finish inside --budget-hours (estimate: the slowest category so far, or
--first-estimate-hours before one has finished), because Kaggle may drop the output of a
session that hits its time limit. Whatever still runs --grace-hours after the budget is
stopped. The summary lists every category as finished, failed or not run.
Exit code 1 if nothing finished.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "configs/vision/efficientad_queue.yaml"
SMOKE_STEPS = 200


@dataclass
class Summary:
    finished: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    not_run: list[str] = field(default_factory=list)


def load_order(path: Path = QUEUE) -> list[str]:
    order: list[str] = yaml.safe_load(path.read_text(encoding="utf-8"))["order"]
    return order


def count_gpus() -> int:
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    return sum(line.startswith("GPU ") for line in out.splitlines())


def run_queue(
    todo: list[str],
    n_gpus: int,
    start: Callable[[str, int], subprocess.Popen[bytes]],
    *,
    budget_s: float,
    grace_s: float,
    first_estimate_s: float,
    poll_s: float = 5.0,
) -> Summary:
    t0 = time.monotonic()
    summary = Summary()
    queue = list(todo)
    running: dict[int, tuple[str, subprocess.Popen[bytes], float]] = {}
    longest = 0.0
    while True:
        now = time.monotonic() - t0
        for gpu, (cat, proc, began) in list(running.items()):
            if proc.poll() is None:
                if now <= budget_s + grace_s:
                    continue
                print(f"{cat}: stopped, out of time", flush=True)
                proc.kill()
                proc.wait()
            took = now - began
            del running[gpu]
            if proc.returncode == 0:
                longest = max(longest, took)
                summary.finished.append(cat)
            else:
                summary.failed.append(cat)
            state = "finished" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
            print(f"{cat}: {state} after {took / 60:.1f} min", flush=True)
        for gpu in range(n_gpus):
            if gpu in running or not queue:
                continue
            if now + (longest or first_estimate_s) > budget_s:
                print(f"no time left for another category; not run: {queue}", flush=True)
                summary.not_run, queue = queue, []
                break
            cat = queue.pop(0)
            print(f"{cat}: started on GPU {gpu}", flush=True)
            running[gpu] = (cat, start(cat, gpu), now)
        if not running and not queue:
            return summary
        time.sleep(poll_s)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--log-dir", type=Path, default=Path("/tmp/iqs/logs"))
    p.add_argument("--done", nargs="*", default=[], help="finished in earlier sessions")
    p.add_argument("--smoke", action="store_true", help=f"first category, {SMOKE_STEPS} steps")
    p.add_argument("--budget-hours", type=float, default=10.0)
    p.add_argument("--grace-hours", type=float, default=0.75)
    p.add_argument("--first-estimate-hours", type=float, default=2.0)
    args = p.parse_args(argv)
    order = load_order()
    unknown = sorted(set(args.done) - set(order))
    if unknown:
        print(f"error: --done has unknown categories {unknown}", file=sys.stderr)
        return 2
    todo = order[:1] if args.smoke else [c for c in order if c not in args.done]
    args.log_dir.mkdir(parents=True, exist_ok=True)

    def start(cat: str, gpu: int) -> subprocess.Popen[bytes]:
        cmd = [sys.executable, str(ROOT / "scripts/train_efficientad.py"), "--category", cat]
        cmd += ["--data-root", str(args.data_root), "--out-dir", str(args.out_dir)]
        cmd += ["--max-steps", str(SMOKE_STEPS)] if args.smoke else []
        with (args.log_dir / f"{cat}.log").open("wb") as log:
            return subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
            )

    summary = run_queue(
        todo,
        count_gpus(),
        start,
        budget_s=args.budget_hours * 3600,
        grace_s=args.grace_hours * 3600,
        first_estimate_s=args.first_estimate_hours * 3600,
    )
    for cat in summary.finished + summary.failed:
        lines = (args.log_dir / f"{cat}.log").read_text(errors="replace").splitlines()
        print(
            f"\n== {cat}, end of log ==",
            *lines[-(4 if cat in summary.finished else 40) :],
            sep="\n",
        )
    print(f"\nfinished earlier: {args.done}")
    print(f"finished: {summary.finished}\nfailed: {summary.failed}\nnot run: {summary.not_run}")
    return 0 if summary.finished else 1


if __name__ == "__main__":
    raise SystemExit(main())
