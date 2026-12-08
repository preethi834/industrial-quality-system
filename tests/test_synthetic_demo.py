"""`make demo`: the synthetic world mounts only what the services may see, and the demo stack
is its own compose project (never the dev project iqs or its volumes)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"


def _script(name: str) -> ModuleType:
    # synthetic_demo imports its sibling scripts by name, as when run as a script.
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict[str, object]]:
    pl = _script("prepare_loop")
    root = tmp_path_factory.mktemp("synthetic")
    loop, world_root = root / "loop", root / "world"
    info = pl.build_synthetic_world(loop, world_root, "synthetic", 7, "run-5e0000000007")
    return loop, world_root, info


def test_loop_dir_has_only_what_services_may_see(
    world: tuple[Path, Path, dict[str, object]],
) -> None:
    loop, _, info = world
    pl = _script("prepare_loop")
    assert pl.check_message(loop) is None
    assert {p.name for p in loop.iterdir()} == {"library", "runs", "models"}
    run = loop / "runs/run-5e0000000007"
    assert [p.name for p in run.iterdir()] == ["observed"]  # no ground truth, no linkage
    assert (loop / "models/patchcore/synthetic/deploy/model.pt").is_file()
    assert info["library_cases"] == 8
    assert not list(loop.rglob("*.png"))  # images stay on the host side


def test_every_linked_image_exists_and_faults_show_scratches(
    world: tuple[Path, Path, dict[str, object]],
) -> None:
    from iqs_sim.linker import read_manifest

    _, world_root, info = world
    m = read_manifest(world_root / "run-5e0000000007")
    pool = Path(str(info["pool"]))
    assert all((pool / img).is_file() for img in m["image"])
    defects = m[m["shown_as"] == "defect"]["image"]
    assert len(defects) > 0
    assert all("/test/scratch/" in img for img in defects)  # tool wear -> scratch (toy rules)


def test_mounted_tree_is_world_readable(world: tuple[Path, Path, dict[str, object]]) -> None:
    loop, _, _ = world
    for p in [loop, *loop.rglob("*")]:
        need = 0o005 if p.is_dir() else 0o004  # others: read (+ enter for directories)
        assert p.stat().st_mode & need == need, p


def test_demo_stack_is_its_own_project_and_labelled_synthetic() -> None:
    sd = _script("synthetic_demo")
    assert sd.PROJECT == "iqs-synth"
    cmd = sd.compose_cmd()
    assert cmd[cmd.index("-p") + 1] == "iqs-synth"
    env = sd.compose_env()
    assert Path(env["IQS_LOOP_DIR"]).is_relative_to(REPO / ".synthetic-demo")
    assert Path(env["IQS_LOOP_MODELS_DIR"]).is_relative_to(REPO / ".synthetic-demo")
    assert "SYNTHETIC" in sd.LABEL and "no detection-quality claim" in sd.LABEL


def test_demo_down_removes_only_the_demo_project() -> None:
    makefile = (REPO / "Makefile").read_text()
    recipe = makefile.split("\ndemo-down:", 1)[1].split("\n\n", 1)[0]
    assert "-p iqs-synth down -v" in recipe


def test_synthetic_demo_dir_is_git_ignored() -> None:
    import subprocess

    r = subprocess.run(
        ["git", "check-ignore", "-q", ".synthetic-demo/loop/library/library.jsonl"], cwd=REPO
    )
    assert r.returncode == 0


def test_workflow_runs_on_pull_request_and_dispatch_only() -> None:
    import yaml

    wf = yaml.safe_load((REPO / ".github/workflows/fresh-clone.yml").read_text())
    triggers = wf[True]  # YAML 1.1 reads the key `on` as True
    assert set(triggers) == {"pull_request", "workflow_dispatch"}
    steps = [s.get("run", "") for s in wf["jobs"]["fresh-clone"]["steps"]]
    order = ["make setup", "make env", "make build", "make demo", "make smoke"]
    idx = [next(i for i, s in enumerate(steps) if s.startswith(o)) for o in order]
    assert idx == sorted(idx)
    assert json.dumps(steps).count("make demo-down") == 1
