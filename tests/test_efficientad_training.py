"""EfficientAD cloud run: queue logic, committed order and a two-step CPU training run on
synthetic images with a random teacher (no GPU, no download)."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from iqs_vision.bundles import read_bundle
from iqs_vision.data.mvtec import CATEGORIES, scan_category
from iqs_vision.data.splits import build_manifest
from iqs_vision.detectors.efficientad import EfficientADConfig, build_model, split_norm_holdout
from iqs_vision.testing import make_mvtec_like

REPO = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def queue() -> ModuleType:
    return _script("run_efficientad_queue")


def test_order_follows_the_committed_rule(queue: ModuleType) -> None:
    order = queue.load_order()
    assert order[0] == "bottle" and sorted(order) == sorted(CATEGORIES)
    report = (REPO / "reports/patchcore_mvtec_ad_official.md").read_text()
    auroc = {
        m[1]: float(m[2]) for m in re.finditer(r"^\| (\w+)(?: ⚠)? \| ([\d.]+) \|", report, re.M)
    }
    assert order[1:] == sorted(set(CATEGORIES) - {"bottle"}, key=lambda c: (auroc[c], c))


def test_committed_config_matches_the_defaults() -> None:
    raw = yaml.safe_load((REPO / "configs/vision/efficientad.yaml").read_text())
    assert EfficientADConfig.model_validate(raw) == EfficientADConfig()


def _proc(code: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-c", code])


def test_queue_order_failures_and_one_process_per_gpu(queue: ModuleType) -> None:
    started: list[tuple[str, int]] = []
    live: dict[int, subprocess.Popen[bytes]] = {}

    def start(cat: str, gpu: int) -> subprocess.Popen[bytes]:
        assert gpu not in live or live[gpu].poll() is not None
        started.append((cat, gpu))
        live[gpu] = _proc(f"raise SystemExit({int(cat == 'b')})")
        return live[gpu]

    s = queue.run_queue(
        ["a", "b", "c"], 2, start, budget_s=60, grace_s=0, first_estimate_s=0, poll_s=0.02
    )
    assert [c for c, _ in started] == ["a", "b", "c"]
    assert sorted(s.finished) == ["a", "c"] and s.failed == ["b"] and s.not_run == []


def test_queue_stops_at_the_budget(queue: ModuleType) -> None:
    def start(cat: str, gpu: int) -> subprocess.Popen[bytes]:
        return _proc("import time; time.sleep(60)")

    s = queue.run_queue(["a"], 1, start, budget_s=1, grace_s=9, first_estimate_s=2, poll_s=0.02)
    assert s.not_run == ["a"] and s.failed == []
    s = queue.run_queue(
        ["a", "b"], 1, start, budget_s=0.2, grace_s=0.1, first_estimate_s=0.1, poll_s=0.02
    )
    assert s.failed == ["a"] and s.not_run == ["b"] and s.finished == []


def test_queue_rejects_unknown_done(queue: ModuleType, tmp_path: Path) -> None:
    args = ["--data-root", str(tmp_path), "--out-dir", str(tmp_path), "--done", "botle"]
    assert queue.main(args) == 2


def test_notebook_has_no_outputs_and_asks_before_downloads() -> None:
    nb = json.loads((REPO / "finetune/efficientad/train_efficientad.ipynb").read_text())
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in cells:
        assert c["outputs"] == []
        compile("".join(c["source"]), "cell", "exec")
    assert "APPROVE_DOWNLOADS = False" in "".join(cells[0]["source"])


def test_two_training_steps_use_no_test_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_root = make_mvtec_like(tmp_path / "real", "toy", n_train=6, n_test_good=2, n_test_defect=1)
    root = tmp_path / "mvtec"  # a link, as when Kaggle has already unpacked the archive
    root.symlink_to(real_root, target_is_directory=True)
    manifest = build_manifest(
        scan_category(root, "toy"), root=root, dataset="synthetic", category="toy"
    )
    (tmp_path / "manifests").mkdir()
    manifest.save(tmp_path / "manifests/toy.json")
    kept, held = split_norm_holdout(manifest, 0.1, 42)
    assert len(held) == 1 and len(kept) == 5
    assert not {e.path for e in kept} & {e.path for e in held}
    assert all(e.path.startswith("toy/train/good/") for e in kept + held)
    assert split_norm_holdout(manifest, 0.1, 42) == (kept, held)

    torch.manual_seed(0)
    teacher = tmp_path / "teacher/any/pretrained_teacher_small.pth"
    teacher.parent.mkdir(parents=True)
    torch.save(build_model(EfficientADConfig()).teacher.state_dict(), teacher)
    images = tmp_path / "imagenette/imagenette2"
    images.mkdir(parents=True)
    for i in range(2):
        noise = np.random.default_rng(i).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(noise).save(images / f"{i}.png")

    args = ["--category", "toy", "--data-root", str(root), "--max-steps", "2"]
    args += ["--manifests", str(tmp_path / "manifests"), "--out-dir", str(tmp_path / "out")]
    args += ["--imagenette-dir", str(tmp_path / "imagenette")]
    args += ["--teacher-dir", str(tmp_path / "teacher"), "--work-dir", str(tmp_path / "work")]
    train = _script("train_efficientad")
    assert train.main([*args[:-4], "--teacher-dir", str(tmp_path / "none")]) == 2
    # The test images are only needed for the evaluation after training.
    seen: list[str] = []
    real = train.ManifestDataset

    def spy(entries: list[Any], *a: Any, **k: Any) -> Any:
        seen.extend(e.path for e in entries)
        return real(entries, *a, **k)

    monkeypatch.setattr(train, "ManifestDataset", spy)
    assert train.main(args) == 0
    assert seen == [e.path for e in held]

    bundle = tmp_path / "out/efficientad_toy_smoke.zip"
    info, _ = read_bundle(bundle)
    assert info.config["max_steps"] == 2 and info.environment["n_norm_holdout"] == "1"
    imp = _script("import_run_bundle")
    base = [str(bundle), "--data-root", str(root), "--no-mlflow"]
    base += ["--manifests", str(tmp_path / "manifests"), "--models-root", str(tmp_path / "m")]
    assert imp.main(base) == 2  # a smoke run is not a result
    assert imp.main([*base, "--smoke"]) == 0
    installed = tmp_path / "m/efficientad_smoke/toy/official"
    assert json.loads((installed / "metrics.json").read_text())["reproduced"] is True
    q = torch.load(installed / "model.pt", weights_only=True)["state_dict"]
    assert float(q["quantiles.qb_st"]) > float(q["quantiles.qa_st"]) > 0
