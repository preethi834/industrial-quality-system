"""Dev loop stack setup: the dashboard reaches diagnosis on the loop stack, and missing loop
data gives one clear "run make loop-data first" message instead of a crash."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "deploy/compose/docker-compose.yml"
LOOP = REPO / "deploy/compose/docker-compose.loop.yml"


def _prepare_loop() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_loop", REPO / "scripts/prepare_loop.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_loop_file_points_the_dashboard_at_diagnosis() -> None:
    dashboard = yaml.safe_load(LOOP.read_text())["services"]["dashboard"]
    assert dashboard["environment"]["IQS_DASHBOARD__DIAGNOSIS_URL"] == "http://diagnosis:8002"
    assert dashboard["depends_on"]["diagnosis"]["condition"] == "service_healthy"


def test_loop_dir_default_is_git_ignored() -> None:
    text = LOOP.read_text()
    assert "${IQS_LOOP_DIR:-./data/interim/quality_loop}/library" in text
    assert "./data/quality_loop" not in text
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "data/interim/quality_loop/library/library.jsonl"],
        cwd=REPO,
    )
    assert ignored.returncode == 0


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI not installed")
def test_resolved_compose_config_dashboard_url_and_healthchecks(tmp_path: Path) -> None:
    """`docker compose config` (no daemon needed) with dummy values, as `make up-loop` runs it."""
    env_file = tmp_path / "dummy.env"
    env_file.write_text(
        "\n".join(
            f"{k}=x"
            for k in (
                "IQS_DATABASE__NAME",
                "IQS_DATABASE__USER",
                "IQS_DATABASE__PASSWORD",
                "IQS_DATABASE__PORT",
                "IQS_API__KEYS",
                "IQS_NEO4J__USER",
                "IQS_NEO4J__PASSWORD",
            )
        )
        + "\nIQS_DATABASE__PORT=5433\n"
    )
    r = subprocess.run(
        [
            "docker",
            "compose",
            "--project-directory",
            str(REPO),
            "--env-file",
            str(env_file),
            "-f",
            str(BASE),
            "-f",
            str(LOOP),
            "--profile",
            "apps",
            "config",
            "--format",
            "json",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0 and "is not a docker command" in r.stderr:
        pytest.skip("docker compose plugin not installed")
    assert r.returncode == 0, r.stderr
    services = json.loads(r.stdout)["services"]
    env = services["dashboard"]["environment"]
    assert env["IQS_DASHBOARD__DIAGNOSIS_URL"] == "http://diagnosis:8002"
    assert env["IQS_DASHBOARD__VISION_URL"] == "http://vision:8001"  # base value kept
    # `make up-loop` and `make demo` run `up --wait`: some Compose versions refuse to wait on
    # a container whose healthcheck is disabled ("has no healthcheck configured").
    disabled = [n for n, svc in services.items() if svc.get("healthcheck", {}).get("disable")]
    assert disabled == []
    for worker in ("vision-worker", "diagnosis-worker"):
        hc = services[worker]["healthcheck"]
        beat = services[worker]["environment"]["IQS_WORKER_HEARTBEAT_FILE"]
        assert beat in " ".join(hc["test"])


def test_workers_have_a_heartbeat_healthcheck() -> None:
    from iqs_common.outbox_worker import HEARTBEAT_ENV, HEARTBEAT_EVERY_S

    services = yaml.safe_load(LOOP.read_text())["services"]
    for worker in ("vision-worker", "diagnosis-worker"):
        svc = services[worker]
        beat = svc["environment"][HEARTBEAT_ENV]
        test = " ".join(svc["healthcheck"]["test"])
        assert "disable" not in svc["healthcheck"]
        assert f"getmtime('{beat}')" in test
        # the stale limit (120 s) leaves room for many missed touches
        assert "> 120" in test and HEARTBEAT_EVERY_S * 10 <= 120


def test_check_names_make_loop_data_when_library_missing(tmp_path: Path) -> None:
    pl = _prepare_loop()
    msg = pl.check_message(tmp_path / "quality_loop")
    assert msg is not None
    assert "run `make loop-data` first" in msg
    assert str(tmp_path / "quality_loop") in msg


def test_check_passes_when_library_and_run_exist(tmp_path: Path) -> None:
    pl = _prepare_loop()
    loop = tmp_path / "quality_loop"
    (loop / "library").mkdir(parents=True)
    (loop / "library/library.jsonl").write_text("")
    assert pl.check_message(loop) is not None  # library alone is not enough
    (loop / "runs/run-x/observed").mkdir(parents=True)
    assert pl.check_message(loop) is None


def test_check_cli_exits_1_with_message(tmp_path: Path) -> None:
    r = subprocess.run(
        ["uv", "run", "--frozen", "python", "scripts/prepare_loop.py", "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={**_path_env(), "IQS_LOOP_DIR": str(tmp_path / "empty")},
    )
    assert r.returncode == 1
    assert "run `make loop-data` first" in r.stderr
    assert "Traceback" not in r.stderr


def test_loop_dir_resolution_env_then_dotenv_then_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pl = _prepare_loop()
    env_file = tmp_path / ".env"
    monkeypatch.delenv("IQS_LOOP_DIR", raising=False)
    assert pl.loop_dir(env_file) == (REPO / "data/interim/quality_loop").resolve()
    env_file.write_text("IQS_LOOP_DIR=/srv/loop\n")
    assert pl.loop_dir(env_file) == Path("/srv/loop")
    monkeypatch.setenv("IQS_LOOP_DIR", str(tmp_path / "shell"))
    assert pl.loop_dir(env_file) == tmp_path / "shell"


def _path_env() -> dict[str, str]:
    import os

    return {k: v for k, v in os.environ.items() if not k.startswith("IQS_")}
