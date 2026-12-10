"""`make demo-model`: approval-gated, never downloads the dataset, never writes into a linked
data folder, never replaces an existing model by accident. No dataset needed."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]


def _demo_model() -> ModuleType:
    spec = importlib.util.spec_from_file_location("demo_model", REPO / "scripts/demo_model.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--category",
        "bottle",
        "--data-root",
        str(tmp_path / "data"),
        "--models-dir",
        str(tmp_path / "models"),
        *extra,
    ]


def test_refuses_without_approval_and_shows_both_licences(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _demo_model().main(_run(tmp_path)) == 1
    out = capsys.readouterr()
    assert "CC BY-NC-SA 4.0" in out.out and "BSD-3-Clause" in out.out
    assert "APPROVE=yes" in out.err


def test_unknown_category(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = _run(tmp_path, "--approve")
    argv[1] = "nut"
    assert _demo_model().main(argv) == 1
    assert "unknown MVTec AD category 'nut'" in capsys.readouterr().err


def test_never_replaces_a_model_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = tmp_path / "models/bottle/deploy/model.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"mine")
    assert _demo_model().main(_run(tmp_path, "--approve")) == 1
    assert "FORCE=yes" in capsys.readouterr().err
    assert model.read_bytes() == b"mine"


def test_missing_images_without_archive_points_to_the_manual_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "data").mkdir()
    assert _demo_model().main(_run(tmp_path, "--approve")) == 1
    err = capsys.readouterr().err
    assert "a form is required" in err and "ARCHIVE=" in err
    assert "mvtec.com" in err


def test_missing_archive_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "data").mkdir()
    argv = _run(tmp_path, "--approve", "--archive", str(tmp_path / "nope.tar.xz"))
    assert _demo_model().main(argv) == 1
    assert "archive not found" in capsys.readouterr().err


def test_never_extracts_into_a_linked_data_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    elsewhere = tmp_path / "other-checkout"
    elsewhere.mkdir()
    (tmp_path / "data").symlink_to(elsewhere)
    archive = tmp_path / "mvtec_anomaly_detection.tar.xz"
    archive.write_bytes(b"not checked: refused before reading")
    assert _demo_model().main(_run(tmp_path, "--approve", "--archive", str(archive))) == 1
    assert "is a link to" in capsys.readouterr().err
    assert list(elsewhere.iterdir()) == []


def test_changed_images_are_reported_not_used(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "data/bottle/train/good/000.png"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not the manifest's image")
    assert _demo_model().main(_run(tmp_path, "--approve")) == 1
    assert "missing or differ from bottle.json" in capsys.readouterr().err


def test_make_target_maps_variables_to_flags() -> None:
    def dry(*args: str) -> str:
        r = subprocess.run(
            ["make", "-n", "demo-model", *args], cwd=REPO, capture_output=True, text=True
        )
        return r.stdout

    full = dry("CATEGORY=bottle", "ARCHIVE=/a.tar.xz", "APPROVE=yes", "FORCE=yes", "MODELS_DIR=/m")
    for flag in ('--category "bottle"', '--archive "/a.tar.xz"', "--approve", "--force"):
        assert flag in full
    assert '--models-dir "/m"' in full
    bare = dry("CATEGORY=bottle", "APPROVE=no")
    assert "--approve" not in bare and "--force" not in bare and "--archive" not in bare
