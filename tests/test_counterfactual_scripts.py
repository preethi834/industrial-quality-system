"""Counterfactual experiment end to end on synthetic images: frozen inputs, GPU script with a
fake generator, bundle import, local scoring with a tiny PatchCore."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from iqs_common.assets import load_assets
from iqs_vision.data.mvtec import CATEGORIES
from iqs_vision.data.splits import SplitManifest
from iqs_vision.explain.counterfactual import CounterfactualConfig, load_set

REPO = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cfg() -> CounterfactualConfig:
    return CounterfactualConfig.load(REPO / "configs/vision/counterfactual.yaml")


def test_frozen_set_is_reproducible_and_complete(cfg: CounterfactualConfig) -> None:
    committed = json.loads((REPO / cfg.set).read_text())
    assert _script("make_counterfactual_set").build_list() == committed
    items = load_set(REPO / cfg.set)
    assert len(items) == 60 and {i.category for i in items} == set(CATEGORIES)
    for c in CATEGORIES:
        test = {e.path: e for e in SplitManifest.load(
            REPO / f"eval_sets/vision/mvtec_ad/{c}.json").select("test")}  # fmt: skip
        for i in (i for i in items if i.category == c):
            assert test[i.image].label == 1 and test[i.image].mask == i.mask


def test_config_covers_all_categories_and_pins_its_inputs(cfg: CounterfactualConfig) -> None:
    assert set(cfg.objects) == set(CATEGORIES)
    assert cfg.predicted_masks.sha256 is not None
    assert cfg.diffusion.model in load_assets(REPO / "configs/assets.yaml").cloud
    assert "glass bottle" in cfg.prompt("bottle")


def test_notebook_has_no_outputs_and_asks_before_downloads() -> None:
    nb = json.loads((REPO / "finetune/inpainting/inpaint.ipynb").read_text())
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in cells:
        assert c["outputs"] == []
        compile("".join(c["source"]), "cell", "exec")
    assert "APPROVE_DOWNLOADS = False" in "".join(cells[0]["source"])


def test_summary_counts_only_flagged_defects() -> None:
    ev = _script("evaluate_counterfactual")
    row = {"source": "gt", "threshold": 1.0, "empty_mask": False}
    rows = [
        {**row, "original": 2.0, "opencv": 0.5, "diffusion": 0.5},
        {**row, "original": 2.0, "opencv": 1.5, "diffusion": 0.5},
        {**row, "original": 2.0, "opencv": 1.5, "diffusion": 1.5},
        {**row, "original": 0.9, "opencv": 0.9, "diffusion": 0.9},  # never flagged
    ]
    s = ev.summarise(rows, {"gt": 0.8})["gt"]
    assert s["n_not_flagged_before"] == 1
    assert (s["flagged"]["opencv"]["accepted"], s["flagged"]["opencv"]["n"]) == (1, 3)
    assert s["flagged"]["diffusion"]["accepted"] == 2 and s["all"]["diffusion"]["accepted"] == 3
    assert s["mcnemar_flagged"] == {"only_opencv": 0, "only_diffusion": 1, "p_value": 1.0}
    assert "1/3 = 0.33" in ev.markdown({"summary": {"gt": s}})


def test_run_import_and_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cfg: CounterfactualConfig
) -> None:
    from iqs_vision.data.mvtec import scan_category
    from iqs_vision.data.splits import build_manifest
    from iqs_vision.explain.counterfactual import save_masks, select_defects
    from iqs_vision.testing import make_mvtec_like, make_tiny_model

    # A synthetic "bottle" world in place of the repository's data, manifests and models.
    data = make_mvtec_like(tmp_path / "data/raw/mvtec_ad", "bottle", n_train=15, n_test_defect=2)
    model_dir = make_tiny_model(tmp_path / "models/patchcore", data, "bottle")
    (model_dir / "calibration.json").write_text(
        json.dumps({"active": {"threshold": 0.0, "method": "marginal", "alpha": 0.1}})
    )
    manifest = build_manifest(
        scan_category(data, "bottle"), root=data, dataset="synthetic", category="bottle"
    )
    manifests = tmp_path / "eval_sets/vision/mvtec_ad"
    manifests.mkdir(parents=True)
    manifest.save(manifests / "bottle.json")
    items = select_defects([manifest], 3, 1)
    (tmp_path / cfg.set).write_text(json.dumps({"items": [i.model_dump() for i in items]}))
    for f in ("configs/vision/counterfactual.yaml", "configs/assets.yaml"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text((REPO / f).read_text())
    masks = {i.id: np.zeros((256, 256), dtype=bool) for i in items}
    masks[items[0].id][100:140, 100:140] = True  # the other two stay empty
    save_masks(tmp_path / "masks.json", masks)

    calls: list[int] = []

    def fake_loader(cfg: CounterfactualConfig, model_dir: Path) -> Any:
        def generate(rgb: np.ndarray, mask: np.ndarray, prompt: str, seed: int) -> np.ndarray:
            calls.append(seed)
            return np.full_like(rgb, 7)

        return generate

    run = _script("run_inpainting")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "a" * 40}))
    monkeypatch.setattr(run, "verify_file", lambda *a: None)
    args = ["--data-root", str(data), "--out-dir", str(tmp_path / "out")]
    args += ["--predicted-masks", str(tmp_path / "masks.json")]
    assert run.main(args, load=fake_loader) == 0
    assert calls == [42, 43, 44, 42]  # same seed for both mask types; empty masks skipped

    bundle = tmp_path / "out/counterfactual_v1.zip"
    with zipfile.ZipFile(bundle) as z:
        assert len([n for n in z.namelist() if n.startswith("patches/")]) == 4
    imp = _script("import_run_bundle")
    monkeypatch.setattr(imp, "ROOT", tmp_path)
    monkeypatch.setattr(imp, "commit_known", lambda c: True)
    assert imp.main([str(bundle), "--models-root", str(tmp_path / "models"), "--no-mlflow"]) == 0

    ev = _script("evaluate_counterfactual")
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    args = ["--config", str(tmp_path / "configs/vision/counterfactual.yaml")]
    args += ["--local-root", str(tmp_path), "--manifests", str(manifests)]
    args += ["--out", str(tmp_path / "report")]
    assert ev.main(args) == 0
    result = json.loads((tmp_path / "report.json").read_text())
    assert result["summary"]["gt"]["n"] == 3
    assert result["summary"]["predicted"]["n_empty_mask"] == 2
    empty = [r for r in result["rows"] if r["empty_mask"]]
    assert all(r["opencv"] == r["original"] == r["diffusion"] for r in empty)

    # A changed image is refused before anything is generated.
    (data / items[0].image).write_bytes(b"x")
    again = ["--data-root", str(data), "--out-dir", str(tmp_path / "again")]
    assert run.main(again, load=fake_loader) == 2
    assert len(calls) == 4
