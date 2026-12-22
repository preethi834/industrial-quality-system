"""Recompute the metrics of an imported LoRA bundle on the CPU, without the model (step 8f).

    uv run python scripts/evaluate_lora.py --corpus ~/iqs-data/sim/dx_corpus_v2

Uses the bundle's test-set predictions and the local corpus: the examples are built again
from the local cases and labels, must have the pinned SHA-256, and the metrics must equal the
ones reported by the cloud run. Writes reports/diagnosis/lora_v1_test.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

from iqs_common.taxonomy import load_taxonomy
from iqs_diagnosis.evaluation.lora import (
    Example,
    LoraConfig,
    Prediction,
    dump_examples,
    evaluate,
    flat,
    novel_causes,
    sha256,
)
from iqs_diagnosis.evaluation.metrics import Proportion

ROOT = Path(__file__).resolve().parents[1]


def local_examples(corpus: Path) -> list[Example]:
    spec = importlib.util.spec_from_file_location(
        "build_lora_data", ROOT / "scripts/build_lora_data.py"
    )
    assert spec and spec.loader
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    runs = corpus / "runs"
    out: list[Example] = builder.examples_from_runs(
        [runs / "test", runs / "test-pairs"], corpus=corpus
    )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--corpus", type=Path, default=Path.home() / "iqs-data/sim/dx_corpus_v2")
    p.add_argument("--bundle-dir", type=Path, default=ROOT / "models/lora/diagnosis_lora_v1")
    p.add_argument("--out", type=Path, default=ROOT / "reports/diagnosis/lora_v1_test.json")
    args = p.parse_args(argv)
    cfg = LoraConfig.load(ROOT / "configs/diagnosis/lora_v1.yaml")
    if not (args.bundle_dir / "bundle.json").is_file():
        print(f"error: no imported bundle in {args.bundle_dir}", file=sys.stderr)
        return 2
    examples = local_examples(args.corpus)
    if sha256(dump_examples(examples)) != cfg.data.test.sha256:
        print("error: the local corpus does not give the pinned test examples", file=sys.stderr)
        return 2
    lines = (args.bundle_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    predictions = [Prediction.model_validate_json(line) for line in lines]
    if len(predictions) != len(examples):
        print("error: the bundle does not cover the test split (a smoke run?)", file=sys.stderr)
        return 2
    taxonomy = load_taxonomy(ROOT / "configs/taxonomy/causes.yaml")
    metrics = evaluate(predictions, examples, taxonomy, novel_causes(cfg, taxonomy))
    bundle: dict[str, Any] = json.loads((args.bundle_dir / "bundle.json").read_text())
    different = {
        k: (v, bundle["metrics"].get(k))
        for k, v in flat(metrics).items()
        if not math.isclose(v, bundle["metrics"].get(k, math.nan), abs_tol=1e-9)
    }
    if different:
        print(f"error: metrics differ from the bundle: {different}", file=sys.stderr)
        return 1
    result = {
        "version": cfg.version,
        "corpus": "dx_corpus_v2",
        "split": "test",
        "note": "Simulator cases only; not real-world accuracy. Held-out causes were never in "
        "the training data.",
        "bundle_git_commit": bundle["git_commit"],
        "environment": bundle["environment"],
        "data_sha256": bundle["config"]["data_sha256"],
        "metrics": {
            k: v.model_dump() if isinstance(v, Proportion) else v for k, v in metrics.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"reproduced from the predictions; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
