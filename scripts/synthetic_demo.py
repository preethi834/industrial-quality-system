"""Zero-download SYNTHETIC demo (``make demo``; ``make demo-down`` removes it).

Builds a SYNTHETIC world in ``.synthetic-demo/`` (git-ignored): stripe images with "spot" and
"scratch" defects (``iqs_vision.testing``), a tiny PatchCore with a random-init ResNet-18
fitted on them (no weight download), the simulator case library and a SIMULATED tool-wear run
linked SYNTHETICALLY to those images. Then it starts the quality-loop stack as its own compose
project ``iqs-synth`` (own volumes; ``models/``, ``data/`` and the dev databases are never
touched), applies the migrations and streams images until a new-defect case awaits
confirmation. It never confirms: the engineer does that on the dashboard.

This shows the plumbing only. Synthetic images and a random-init model say nothing about
detection quality on real parts.

Uses the passwords and API key from ``.env`` (created with ``make env`` if missing) and the
same host ports as the dev stack, so the dev stack must be stopped first (``make down``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import httpx
import make_env
import prepare_loop
import stream_loop_demo
from dotenv import dotenv_values

REPO = prepare_loop.REPO
WORK = REPO / ".synthetic-demo"
LOOP = WORK / "loop"
WORLD = WORK / "world"
PROJECT = "iqs-synth"
COMPOSE_FILES = ("deploy/compose/docker-compose.yml", "deploy/compose/docker-compose.loop.yml")
CATEGORY = "synthetic"
SEED = 7
RUN_ID = f"run-5e{SEED:010x}"
LABEL = (
    "SYNTHETIC images, random-init tiny PatchCore, SIMULATED process data, SYNTHETIC "
    "image-to-part linkage: plumbing demo, no detection-quality claim"
)
FRESH_START = "make demo-down, then make demo."


def log(msg: str) -> None:
    print(f"[demo {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def compose_cmd() -> list[str]:
    cmd = ["docker", "compose", "--project-directory", str(REPO), "-p", PROJECT]
    for f in COMPOSE_FILES:
        cmd += ["-f", str(REPO / f)]
    return cmd


def compose_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("COMPOSE_")}
    env.update(
        COMPOSE_PROFILES="apps",
        IQS_LOOP_DIR=str(LOOP),
        IQS_LOOP_MODELS_DIR=str(LOOP / "models"),
    )
    return env


def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*compose_cmd(), *args],
        env=compose_env(),
        cwd=REPO,
        check=check,
        capture_output=True,
        text=True,
    )


def dev_stack_running() -> bool:
    out = subprocess.run(
        ["docker", "ps", "-q", "--filter", "label=com.docker.compose.project=iqs"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return bool(out.strip())


def setting(name: str, default: str = "") -> str:
    return os.environ.get(name) or dotenv_values(REPO / ".env").get(name) or default


def migrate() -> None:
    subprocess.run(
        ["uv", "run", "--frozen", "alembic", "-c", "infrastructure/database/alembic.ini"]
        + ["upgrade", "head"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )


def wait_ready(c: httpx.Client, timeout_s: float = 300) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if c.get("/ready").status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(f"{c.base_url} not ready after {timeout_s:.0f} s")


def world_ready() -> bool:
    meta = WORLD / "synthetic_demo.json"
    return meta.is_file() and prepare_loop.check_message(LOOP) is None


def build() -> None:
    t0 = time.perf_counter()
    w = prepare_loop.build_synthetic_world(LOOP, WORLD, CATEGORY, SEED, RUN_ID)
    (WORLD / "synthetic_demo.json").write_text(
        json.dumps({"run_id": RUN_ID, "category": CATEGORY, "label": LABEL}, indent=2) + "\n"
    )
    log(
        f"synthetic world built in {time.perf_counter() - t0:.0f} s "
        f"(library {w['library_cases']} cases, run {RUN_ID})"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="rebuild .synthetic-demo/ first")
    ap.add_argument("--timeout", type=float, default=600, help="seconds to wait for the agent")
    args = ap.parse_args()
    t_start = time.perf_counter()
    log(LABEL)

    created, _ = make_env.create_env(REPO / ".env.example", REPO / ".env")
    if created:
        log("created .env with random passwords and API key (make env)")
    key = setting("IQS_API__KEYS").split(",")[0].strip()
    if not key:
        print(
            "error: IQS_API__KEYS is empty in .env (see README, Troubleshooting)", file=sys.stderr
        )
        return 1
    if dev_stack_running():
        print(
            "error: the dev stack (compose project iqs) is running and uses the same ports: "
            "run `make down` first. Its volumes are kept.",
            file=sys.stderr,
        )
        return 1

    if args.rebuild or not world_ready():
        build()
    else:
        log("reusing the synthetic world in .synthetic-demo/ (--rebuild to make it again)")

    try:
        t0 = time.perf_counter()
        compose("up", "-d", "--wait", "postgres", "neo4j")
        migrate()
        compose("up", "-d", "--wait")
        h = {"X-API-Key": key}
        v = httpx.Client(
            base_url=f"http://127.0.0.1:{setting('IQS_VISION_HOST_PORT', '8001')}",
            headers=h,
            timeout=120,
        )
        d = httpx.Client(
            base_url=f"http://127.0.0.1:{setting('IQS_DIAGNOSIS_HOST_PORT', '8002')}",
            headers=h,
            timeout=300,
        )
        wait_ready(v)
        wait_ready(d)
        log(f"stack {PROJECT} up in {time.perf_counter() - t0:.0f} s")
    except subprocess.CalledProcessError as exc:
        print(f"error: {' '.join(exc.cmd[-4:])} failed:\n{exc.stderr}", file=sys.stderr)
        print(
            "Ports in use? See README, Troubleshooting. Logs: "
            f"docker compose -p {PROJECT} logs --tail 50",
            file=sys.stderr,
        )
        return 1

    try:
        case, existed = stream_loop_demo.stream_until_case(
            v,
            d,
            world=WORLD / RUN_ID,
            pool=WORLD / "images",
            category=CATEGORY,
            run_id=RUN_ID,
            data_label="SYNTHETIC images, SIMULATED process data",
            fresh_start=FRESH_START,
            timeout_s=args.timeout,
        )
    except stream_loop_demo.StreamError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    state = "a case already awaits confirmation" if existed else "case awaits confirmation"
    port = setting("IQS_DASHBOARD_HOST_PORT", "8501")
    samples = WORLD / "images" / CATEGORY / "test"
    log(f"{state}: {case['title']} ({case['case_id']})")
    log(f"done in {time.perf_counter() - t_start:.0f} s. Open http://localhost:{port}")
    print(
        f"""
  Quality Loop:     pick the case, choose a cause, enter your name, "Confirm root cause".
  Defect Inspection: category "{CATEGORY}", upload e.g.
                     {samples / "good/000.png"}
                     {samples / "scratch/000.png"}
  Data: {LABEL}.
  Stop and remove the demo (containers and its volumes): make demo-down
""",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
