#!/usr/bin/env python
"""Fit the cause-symptom network on dx_corpus_v2 train; choose smoothing and tau on dev.

Usage (from the repository root)::

    uv run python scripts/fit_bayes_network.py

- CPTs: v2 train profiles and their primary causes (the 8 known causes).
- Smoothing: lowest mean NLL of the true cause given every symptom, v2 dev known-cause
  cases, grid below.
- tau (owner decision 2026-12-10): smallest grid value whose EIG wrong-stop rate on v2
  dev known-cause cases is <= 5 %, free evidence = alarm + reject reason, exact answers.

The evaluation family qa_eval_v1 is never read here. Output:
``configs/diagnosis/bayes/bn_dx_corpus_v2.json`` (network + tau + selection tables).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from iqs_diagnosis.bayes.network import fit_network
from iqs_diagnosis.bayes.questions import load_questions
from iqs_diagnosis.evaluation.corpus import load_split
from iqs_diagnosis.evaluation.questions_eval import (
    build_eval_cases,
    select_smoothing,
    select_tau,
)
from iqs_diagnosis.symptoms.vocabulary import load_vocabulary

REPO_ROOT = Path(__file__).resolve().parents[1]
VOCABULARY = REPO_ROOT / "configs/diagnosis/symptoms.yaml"
QUESTIONS = REPO_ROOT / "configs/diagnosis/questions.yaml"
CORPUS_MANIFEST = REPO_ROOT / "eval_sets/diagnosis/sim/dx_corpus_v2.json"
SMOOTHING_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)  # 10, 30 added: first optimum was the edge
TAU_GRID = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99)
MAX_WRONG_STOP = 0.05


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", type=Path, default=Path.home() / "iqs-data/sim/dx_corpus_v2")
    ap.add_argument(
        "--out", type=Path, default=REPO_ROOT / "configs/diagnosis/bayes/bn_dx_corpus_v2.json"
    )
    args = ap.parse_args()

    manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    for split in ("train", "dev"):
        got = _sha(args.corpus / "profiles" / f"{split}.jsonl")
        if got != manifest["splits"][split]["profiles_sha256"]:
            print(f"error: {split} profiles do not match {CORPUS_MANIFEST.name}", file=sys.stderr)
            return 1

    vocab = load_vocabulary(VOCABULARY)
    questions = load_questions(QUESTIONS)
    questions.check_against(vocab)
    symptoms = vocab.codes

    train_p, train_l = load_split(args.corpus, "train")
    dev_p, dev_l = load_split(args.corpus, "dev")
    fit_sets = [set(p.codes) for p in train_p]
    fit_labels = [lab.cause_code for lab in train_l]
    known = sorted(set(fit_labels))
    dev_known, dev_novel = build_eval_cases(dev_p, dev_l, vocab, known)

    smoothing, smoothing_table = select_smoothing(
        fit_sets, fit_labels, symptoms, dev_known, SMOOTHING_GRID
    )
    network = fit_network(fit_sets, fit_labels, symptoms, smoothing=smoothing)
    tau, rule_met, tau_table = select_tau(
        network,
        dev_known,
        free=questions.free_codes(),
        candidates=questions.candidates(),
        grid=TAU_GRID,
        max_wrong_stop=MAX_WRONG_STOP,
    )

    out = {
        "network": network.to_json(),
        "network_fingerprint": network.fingerprint(),
        "tau": tau,
        "tau_rule": f"smallest tau in grid with EIG wrong-stop rate <= {MAX_WRONG_STOP} on dev",
        "tau_rule_met": rule_met,
        "selection": {
            "smoothing_grid": list(SMOOTHING_GRID),
            "smoothing_table": smoothing_table,
            "tau_grid": list(TAU_GRID),
            "tau_table": tau_table,
        },
        "fitted_on": {
            "corpus": manifest["corpus"],
            "train_profiles_sha256": manifest["splits"]["train"]["profiles_sha256"],
            "dev_profiles_sha256": manifest["splits"]["dev"]["profiles_sha256"],
            "n_train": len(train_p),
            "n_dev_known": len(dev_known),
            "n_dev_novel": len(dev_novel),
            "vocabulary_version": vocab.version,
            "vocabulary_sha256": _sha(VOCABULARY),
            "questions_version": questions.version,
            "questions_sha256": _sha(QUESTIONS),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"causes {len(network.causes)}, symptoms {len(symptoms)}, n_fit {dict(network.n_fit)}")
    for row in smoothing_table:
        print(f"  smoothing {row['smoothing']:<5} dev NLL {row['dev_nll']:.4f}")
    print(f"smoothing = {smoothing}")
    for row in tau_table:
        print(
            f"  tau {row['tau']:<5} wrong-stop {row['wrong_stop']:.3f} "
            f"success {row['success']:.3f} exhausted {row['exhausted']:.3f} "
            f"mean q {row['mean_questions_to_success']:.2f}"
        )
    print(f"tau = {tau} (rule met: {rule_met}); written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
