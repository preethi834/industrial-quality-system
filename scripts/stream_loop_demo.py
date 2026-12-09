"""Stream the prepared run into the running dev loop stack until a new-defect cluster opens a
diagnosis case that awaits confirmation (``make loop-demo``). It does NOT confirm the case:
the engineer does that on the dashboard's Quality Loop page (http://localhost:8501).

Needs ``make loop-data`` and ``make up-loop`` first. Talks only to the vision and diagnosis
HTTP APIs (``IQS_VISION_HOST_PORT`` / ``IQS_DIAGNOSIS_HOST_PORT``, default 8001 / 8002) with
the first key of ``IQS_API__KEYS`` from ``.env``. Reads ground truth only to start streaming
shortly before the fault onset (the script plays the world, never the services).

Data: REAL MVTec AD metal_nut images, SIMULATED process data, SYNTHETIC image-to-part linkage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import prepare_loop  # scripts/ is on sys.path when run as a script
from dotenv import dotenv_values

REPO = prepare_loop.REPO


def _setting(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name) or dotenv_values(REPO / ".env").get(name) or default


def _awaiting(d: httpx.Client) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = d.get("/v1/cases", params={"source": "vision"}).json()
    return [c for c in cases if c["phase"] == "awaiting_confirmation"]


class StreamError(RuntimeError):
    """The stream ended without a case awaiting confirmation (message says what to do)."""


def stream_until_case(
    v: httpx.Client,
    d: httpx.Client,
    *,
    world: Path,
    pool: Path,
    category: str,
    run_id: str,
    data_label: str,
    fresh_start: str,
    pre_onset: int = 30,
    timeout_s: float = 600,
) -> tuple[dict[str, Any], bool]:
    """Stream the linked run until a new-defect case awaits confirmation; never confirms.

    Returns (case, already_waiting): a case that already awaits confirmation is returned as
    is, without streaming. ``world`` is the full run (manifest + ground truth, host side).
    """
    waiting = _awaiting(d)
    if waiting:
        return waiting[0], True

    from iqs_sim.linker import read_manifest

    m = read_manifest(world).sort_values("seq").reset_index(drop=True)
    faults = pd.read_parquet(world / "ground_truth/faults.parquet")
    onset = pd.Timestamp(faults["onset_ts"].iloc[0])
    start = max(0, int((m["inspected_ts"] < onset).sum()) - pre_onset)
    print(f"streaming run {run_id} from part {start} ({data_label})", flush=True)
    alert: dict[str, Any] | None = None
    for n, row in enumerate(m.iloc[start:].itertuples(), 1):
        r = v.post(
            "/v1/discovery/inspect",
            files={"file": (Path(row.image).name, (pool / row.image).read_bytes(), "image/png")},
            data={
                "category": category,
                "part_id": row.part_id,
                "run_id": run_id,
                "line_id": "L1",
                "inspected_at": pd.Timestamp(row.inspected_ts).isoformat(),
            },
        )
        r.raise_for_status()
        res = r.json()
        if res.get("alert_event_id"):
            alert = res
            print(f"alert after {n} parts: cluster {res['cluster_id']}", flush=True)
            break
    if alert is None:
        raise StreamError(
            "no new cluster alert in the whole run (a cluster from an earlier demo may "
            f"already be named). For a fresh start: {fresh_start}"
        )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        waiting = [c for c in _awaiting(d) if c["source_cluster_id"] == alert["cluster_id"]]
        if waiting:
            return waiting[0], False
        time.sleep(1)
    raise StreamError("no case reached awaiting_confirmation in time (check the service logs)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pre-onset", type=int, default=30, help="parts streamed before the fault")
    ap.add_argument("--timeout", type=float, default=600, help="seconds to wait for the agent")
    args = ap.parse_args()

    loop = prepare_loop.loop_dir()
    msg = prepare_loop.check_message(loop)
    meta_path = prepare_loop.world_dir(loop) / "loop_demo.json"
    if msg or not meta_path.is_file():
        print(f"error: {msg or f'{meta_path} missing'}", file=sys.stderr)
        return 1
    meta = json.loads(meta_path.read_text())
    keys = _setting("IQS_API__KEYS") or ""
    key = keys.split(",")[0].strip()
    if not key:
        print("error: IQS_API__KEYS is empty in .env", file=sys.stderr)
        return 1
    h = {"X-API-Key": key}
    v = httpx.Client(
        base_url=f"http://127.0.0.1:{_setting('IQS_VISION_HOST_PORT', '8001')}",
        headers=h,
        timeout=120,
    )
    d = httpx.Client(
        base_url=f"http://127.0.0.1:{_setting('IQS_DIAGNOSIS_HOST_PORT', '8002')}",
        headers=h,
        timeout=300,
    )
    try:
        for c in (v, d):
            if c.get("/ready").status_code != 200:
                print(f"error: {c.base_url} not ready: run `make up-loop`", file=sys.stderr)
                return 1
    except httpx.HTTPError:
        print("error: APIs not reachable: run `make up-loop` first", file=sys.stderr)
        return 1

    run_id = meta["run_id"]
    try:
        case, existed = stream_until_case(
            v,
            d,
            world=prepare_loop.world_dir(loop) / run_id,
            pool=Path(meta["pool"]),
            category=meta["category"],
            run_id=run_id,
            data_label="REAL images, SIMULATED process data",
            fresh_start=(
                "make down, remove the iqs_pg_data and iqs_neo4j_data volumes, then make up, "
                "make db-migrate, make up-loop."
            ),
            pre_onset=args.pre_onset,
            timeout_s=args.timeout,
        )
    except StreamError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    state = "a case already awaits confirmation" if existed else "case awaits confirmation"
    print(f"{state}: {case['title']} ({case['case_id']})")
    port = _setting("IQS_DASHBOARD_HOST_PORT", "8501")
    print(f"open http://localhost:{port} -> Quality Loop and confirm it there.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
