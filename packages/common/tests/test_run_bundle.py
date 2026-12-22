"""Run bundles, format 2: allowed members, checksums, commit and input checks."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from iqs_common.run_bundle import (
    RunBundleError,
    bundle_format,
    check_inputs,
    create_run_bundle,
    read_run_bundle,
)

COMMIT = "a" * 40


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "eval_sets").mkdir(parents=True)
    (root / "eval_sets/m.json").write_text("{}")
    return root


def _bundle(tmp_path: Path, repo: Path, member: str = "scores.json") -> Path:
    src = tmp_path / "member"
    src.write_bytes(b"{}")
    return create_run_bundle(
        tmp_path / "b.zip",
        {member: src},
        kind="inpaint",
        name="toy",
        git_commit=COMMIT,
        repo_root=repo,
        inputs=["eval_sets/m.json"],
        config={"steps": 1},
        metrics={"ssim": 0.9},
        environment={"python": "3"},
    )


def _rewrite(path: Path, changes: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path) as z:
        members = {n: z.read(n) for n in z.namelist()}
    with zipfile.ZipFile(path, "w") as z:
        for name, data in {**members, **changes}.items():
            z.writestr(name, data)


def test_roundtrip(tmp_path: Path, repo: Path) -> None:
    path = _bundle(tmp_path, repo)
    assert bundle_format(path) == 2
    info, members = read_run_bundle(path)
    assert info.kind == "inpaint" and info.metrics == {"ssim": 0.9}
    assert members == {"scores.json": b"{}"}
    check_inputs(info, repo, commit_known=True)


@pytest.mark.parametrize("member", ["image.png", "patches/../x.png", "patches/A.jpg", "model.pt"])
def test_members_outside_the_kind_are_refused(tmp_path: Path, repo: Path, member: str) -> None:
    with pytest.raises(RunBundleError, match="may not contain"):
        _bundle(tmp_path, repo, member)


def test_tampering_is_rejected(tmp_path: Path, repo: Path) -> None:
    path = _bundle(tmp_path, repo)
    _rewrite(path, {"scores.json": b"[]"})
    with pytest.raises(RunBundleError, match="checksum"):
        read_run_bundle(path)
    path = _bundle(tmp_path, repo)
    _rewrite(path, {"extra.txt": b"x"})
    with pytest.raises(RunBundleError, match="do not match"):
        read_run_bundle(path)


def test_forbidden_member_listed_in_the_metadata_is_rejected(tmp_path: Path, repo: Path) -> None:
    path = _bundle(tmp_path, repo)
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("bundle.json"))
    meta["files"]["image.png"] = meta["files"]["scores.json"]
    _rewrite(path, {"bundle.json": json.dumps(meta).encode(), "image.png": b"{}"})
    with pytest.raises(RunBundleError, match="may not contain"):
        read_run_bundle(path)


def test_changed_inputs_and_unknown_commit(tmp_path: Path, repo: Path) -> None:
    info, _ = read_run_bundle(_bundle(tmp_path, repo))
    with pytest.raises(RunBundleError, match="not in this repository"):
        check_inputs(info, repo, commit_known=False)
    (repo / "eval_sets/m.json").write_text("[]")
    with pytest.raises(RunBundleError, match="differs"):
        check_inputs(info, repo, commit_known=True)
    outside = info.model_copy(update={"inputs": {"../x": "0" * 64}})
    with pytest.raises(RunBundleError, match="inside the repository"):
        check_inputs(outside, repo, commit_known=True)


def test_not_a_bundle(tmp_path: Path) -> None:
    (tmp_path / "x.zip").write_bytes(b"nope")
    with pytest.raises(RunBundleError, match="not a zip"):
        bundle_format(tmp_path / "x.zip")
