"""scripts/kaggle_session.py: input lookup, Kaggle-only downloads, output check (no network)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import subprocess
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from iqs_common.assets import load_assets
from iqs_common.run_bundle import create_run_bundle

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "configs/assets.yaml"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def ks() -> ModuleType:
    return _script("kaggle_session")


def _tgz(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config(tmp_path: Path, archive: Path, base_url: str = "https://example.invalid") -> Path:
    cfg = {
        "version": 1,
        "datasets": {
            "mvtec_ad": {
                "title": "Toy",
                "source": "https://example.invalid",
                "filename": "mvtec_anomaly_detection.tar.xz",
                "sha256": _sha(archive),
                "licence": "x",
                "target": "data/raw/mvtec_ad",
                "approved": "2026-12-22",
            }
        },
        "cloud": {
            "toy": {
                "title": "Toy",
                "base_url": base_url,
                "revision": "pinned by SHA-256",
                "licence": "x",
                "target": "models/weights/toy",
                "approved": "2026-12-22",
                "extract": True,
                "files": [
                    {
                        "path": archive.name,
                        "size_bytes": archive.stat().st_size,
                        "sha256": _sha(archive),
                    }
                ],
            }
        },
    }
    path = tmp_path / "assets.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_cloud_assets_are_the_four_approved_and_pinned() -> None:
    cloud = load_assets(ASSETS).cloud
    assert set(cloud) == {
        "efficientad_teacher",
        "imagenette2",
        "sd15_inpainting",
        "qwen2_5_1_5b_instruct",
    }
    # Every weight file or archive is pinned by SHA-256; only small text files by git blob.
    for a in cloud.values():
        for f in a.files:
            assert f.sha256 is not None or f.size_bytes < 10_000_000, f.path
    sd = cloud["sd15_inpainting"]
    assert not any("safety_checker" in f.path for f in sd.files)
    assert sd.url(sd.files[0]).startswith(
        "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/resolve/8a4288a7"
    )


def test_git_blob_id_matches_git(tmp_path: Path) -> None:
    from iqs_common.assets import git_blob_id

    f = tmp_path / "x"
    f.write_bytes(b"hello\n")
    # `printf 'hello\n' | git hash-object --stdin`
    assert git_blob_id(f) == "ce013625030ba8dba906f756967f9e9ca394464a"  # pragma: allowlist secret


def test_data_from_archive(ks: ModuleType, tmp_path: Path) -> None:
    archive = tmp_path / "input/datasets/owner/set/mvtec_anomaly_detection.tar.xz"
    _tgz(archive, {"bottle/train/good/000.png": b"x"})
    args = ["--assets", str(_config(tmp_path, archive)), "data", "--input", str(tmp_path / "input")]
    assert ks.main([*args, "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out/bottle/train/good/000.png").read_bytes() == b"x"
    archive.write_bytes(archive.read_bytes() + b"x")
    assert ks.main([*args, "--out", str(tmp_path / "out2")]) == 2
    assert not (tmp_path / "out2").exists()


def test_data_from_unpacked_folder(ks: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "input/mvtec-ad-private/mvtec_anomaly_detection"
    (root / "bottle/train/good").mkdir(parents=True)
    args = ["data", "--input", str(tmp_path / "input"), "--out", str(tmp_path / "out")]
    assert ks.main(args) == 0
    assert (tmp_path / "out").resolve() == root.resolve()


def test_data_missing(ks: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "input").mkdir()
    args = ["data", "--input", str(tmp_path / "input"), "--out", str(tmp_path / "out")]
    assert ks.main(args) == 2
    assert "mannarupreethi/mvtec-ad-private" in capsys.readouterr().err


def test_fetch_needs_approval_and_kaggle(
    ks: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    args = ["fetch", "imagenette2", "--root", str(tmp_path)]
    assert ks.main(args) == 2
    assert "--approve" in capsys.readouterr().err
    assert ks.main([*args, "--approve"]) == 2
    assert "Kaggle sessions only" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def test_fetch_verifies_and_extracts(
    ks: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    archive = tmp_path / "src/toy.tgz"
    _tgz(archive, {"toy/a.txt": b"a"})
    cfg = _config(tmp_path, archive, base_url=archive.parent.as_uri())
    args = ["--assets", str(cfg), "fetch", "toy", "--approve", "--root"]
    assert ks.main([*args, str(tmp_path / "r")]) == 0
    assert (tmp_path / "r/models/weights/toy/toy/a.txt").read_bytes() == b"a"
    data = bytearray(archive.read_bytes())
    data[-1] ^= 1  # same size, other content
    archive.write_bytes(bytes(data))
    assert ks.main([*args, str(tmp_path / "r")]) == 0  # already extracted
    assert ks.main([*args, str(tmp_path / "r2")]) == 2
    assert not (tmp_path / "r2/models/weights/toy").exists()


def test_check_output(ks: ModuleType, tmp_path: Path) -> None:
    working = tmp_path / "working"
    working.mkdir()
    assert ks.check_output(working) == ["no valid run bundle found"]
    (tmp_path / "s.json").write_text("{}")
    create_run_bundle(
        working / "b.zip",
        {"scores.json": tmp_path / "s.json"},
        kind="inpaint",
        name="toy",
        git_commit="a" * 40,
        repo_root=REPO,
        inputs=["configs/assets.yaml"],
        config={},
        metrics={},
        environment={},
    )
    (working / "__notebook__.ipynb").write_text("{}")
    assert ks.check_output(working) == []
    (working / "000.png").write_bytes(b"x")
    with zipfile.ZipFile(working / "images.zip", "w") as z:
        z.writestr("000.png", b"x")
    problems = ks.check_output(working)
    assert len(problems) == 2 and problems[0].startswith("000.png")


def test_importer_installs_a_format_2_bundle(tmp_path: Path) -> None:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    (tmp_path / "s.json").write_text("{}")
    bundle = create_run_bundle(
        tmp_path / "b.zip",
        {"scores.json": tmp_path / "s.json"},
        kind="inpaint",
        name="toy",
        git_commit=head,
        repo_root=REPO,
        inputs=["configs/assets.yaml"],
        config={},
        metrics={"m": 1.0},
        environment={},
    )
    args = [str(bundle), "--models-root", str(tmp_path / "models"), "--no-mlflow"]
    imp = _script("import_run_bundle")
    assert imp.main(args) == 0
    assert (tmp_path / "models/inpaint/toy/scores.json").is_file()
    assert imp.main(args) == 2  # never overwrites an earlier import


@pytest.mark.parametrize("path", ["release/bundles/b.zip", "efficientad_bottle.zip"])
def test_bundles_are_git_ignored(path: str) -> None:
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=REPO).returncode == 0
