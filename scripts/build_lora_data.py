"""Build the examples for the small diagnosis model (step 8f). CPU only.

    python scripts/build_lora_data.py --out /kaggle/working/lora_data_v1 --work /tmp/iqs/sim \
        --workers 4                      # all splits: in a Kaggle CPU session
    uv run python scripts/build_lora_data.py --out <dir> --test-from ~/iqs-data/sim/dx_corpus_v2
                                         # test split only, from the existing local corpus

Simulates the train and val families of configs/diagnosis/lora_v1.yaml and the dx_corpus_v2
test split, and writes {train,val,test}.jsonl + data.json (counts and hashes). The test
examples must have the SHA-256 pinned in the config; otherwise nothing is written.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from iqs_common.taxonomy import load_taxonomy
from iqs_diagnosis.evaluation.corpus import SplitConfig, build_split, load_corpus_config, load_split
from iqs_diagnosis.evaluation.lora import (
    Example,
    LoraConfig,
    dump_examples,
    make_example,
    novel_causes,
    sha256,
)
from iqs_diagnosis.ingestion.simulator import iter_run_dirs, load_case
from iqs_diagnosis.symptoms.vocabulary import load_vocabulary
from iqs_sim.faults import FaultType
from iqs_sim.pipeline import run_family
from iqs_sim.scenarios import generate_family, generate_pair_family, write_family

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/diagnosis/lora_v1.yaml"
TAXONOMY = ROOT / "configs/taxonomy/causes.yaml"
VOCABULARY = ROOT / "configs/diagnosis/symptoms.yaml"


def simulate(
    sc: SplitConfig,
    out: Path,
    *,
    start: datetime,
    hours: float,
    types: tuple[FaultType, ...],
    workers: int,
) -> list[Path]:
    """Run one family (and its pair family) exactly as scripts/build_sim_corpus.py does."""
    families = {
        sc.family: generate_family(
            family=sc.family,
            seed=sc.seed,
            n_per_fault=sc.n_per_fault,
            start=start,
            duration_hours=hours,
            fault_types=types,
            near_limit=sc.magnitudes == "near_limit",
        )
    }
    if sc.pairs is not None:
        families[sc.pairs.family] = generate_pair_family(
            family=sc.pairs.family,
            seed=sc.pairs.seed,
            n_pairs=sc.pairs.n,
            start=start,
            duration_hours=hours,
            fault_types=types,
            near_limit=sc.pairs.magnitudes == "near_limit",
        )
    dirs = []
    for name, scenarios in families.items():
        t0 = time.perf_counter()
        write_family(scenarios, out / "families" / name)
        runs = out / "runs" / name
        paths = sorted((out / "families" / name).glob("*.yaml"))
        index = run_family(paths, runs, TAXONOMY, workers=workers)
        took = time.perf_counter() - t0
        print(f"{name}: {index['n_runs']} runs, {index['n_cases']} cases, {took:.0f} s", flush=True)
        dirs.append(runs)
    return dirs


def examples_from_runs(run_dirs: list[Path], corpus: Path | None = None) -> list[Example]:
    """Examples of every run that raised a case; profiles come from `corpus` if given."""
    taxonomy, vocab = load_taxonomy(TAXONOMY), load_vocabulary(VOCABULARY)
    names = {s.code: s.name_en for s in vocab.symptoms}
    if corpus is None:
        profiles, labels = [], []
        for d in run_dirs:
            p, lab = build_split(d, vocab)
            profiles += p
            labels += lab
    else:
        profiles, labels = load_split(corpus, "test")
    by_id = {p.case_id: (p, lab) for p, lab in zip(profiles, labels, strict=True)}
    out = []
    for d in run_dirs:
        for run in iter_run_dirs(d):
            case = load_case(run)
            if case is not None:
                out.append(make_example(run.name, case, *by_id[case.case_id], taxonomy, names))
    if len(out) != len(by_id) or len({e.id for e in out}) != len(out):
        raise ValueError(f"{len(out)} examples for {len(by_id)} cases")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, help="scratch folder for the simulated runs")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--test-from", type=Path, help="existing dx_corpus_v2: test split only")
    args = p.parse_args(argv)
    cfg = LoraConfig.load(args.config)
    if args.out.exists() and any(args.out.iterdir()):
        print(f"error: {args.out} is not empty", file=sys.stderr)
        return 2
    if (args.work is None) == (args.test_from is None):
        print("error: give exactly one of --work and --test-from", file=sys.stderr)
        return 2

    # The test split comes first: if it cannot be reproduced, the rest is not worth building.
    if args.test_from is not None:
        runs = args.test_from / "runs"
        test = examples_from_runs([runs / "test", runs / "test-pairs"], corpus=args.test_from)
    else:
        corpus = load_corpus_config(ROOT / cfg.data.test.corpus)
        dirs = simulate(
            corpus.splits["test"],
            args.work / "test",
            start=corpus.start,
            hours=corpus.duration_hours,
            types=tuple(FaultType),
            workers=args.workers,
        )
        test = examples_from_runs(dirs)
    data = {"test": dump_examples(test)}
    digest = sha256(data["test"])
    print(f"test: {len(test)} examples, sha256 {digest}", flush=True)
    if digest != cfg.data.test.sha256 or len(test) != cfg.data.test.n_cases:
        print(f"error: the config pins {cfg.data.test}", file=sys.stderr)
        return 1

    if args.test_from is None:
        held_out = novel_causes(cfg, load_taxonomy(TAXONOMY))
        types = tuple(f for f in FaultType if f.value not in cfg.data.novel_faults)
        for split, configs in (("train", cfg.data.train), ("val", cfg.data.val)):
            dirs = []
            for sc in configs:
                dirs += simulate(
                    sc,
                    args.work / split,
                    start=cfg.data.start,
                    hours=cfg.data.duration_hours,
                    types=types,
                    workers=args.workers,
                )
            examples = examples_from_runs(dirs)
            if any(held_out & {e.cause_code, *e.secondary_causes} for e in examples):
                raise RuntimeError(f"a held-out cause is in {split}")
            data[split] = dump_examples(examples)

    args.out.mkdir(parents=True, exist_ok=True)
    info = {}
    for split, blob in data.items():
        (args.out / f"{split}.jsonl").write_bytes(blob)
        info[split] = {"n": blob.count(b"\n"), "sha256": sha256(blob)}
    meta = {"version": cfg.version, "splits": info}
    (args.out / "data.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
