#!/usr/bin/env python
"""Evaluate smart questions on the frozen qa_eval_v1 family (step 8a; simulator only).

Usage (from the repository root)::

    nice -n 19 uv run python scripts/evaluate_questions.py --workers 2

1. Refuses to run unless the scenario family on disk matches the committed manifest
   ``eval_sets/diagnosis/sim/qa_eval_v1_family.json`` (written before this script
   was first run).
2. Simulates the family into ``<root>/runs`` and extracts profiles and labels, once.
3. Loads the network, smoothing and tau chosen on dx_corpus_v2 train/dev
   (``scripts/fit_bayes_network.py``); nothing here is fitted or tuned.
4. Runs EIG, fixed order (mutual information) and random order (20 orders per case)
   under: exact answers (main), concentration codes free, answer noise, and perturbed
   symptom rules (misspecification); plus the all-symptoms ceiling and the new-problem
   stress test.
5. One exploratory run, added after the first results were seen: perturbed symptom
   rules with sigma = 0.5 (same seeds). It is labelled as such in the report.

Writes ``reports/diagnosis/questions_qa_eval_v1.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from iqs_diagnosis.bayes.answerer import perturb_vocabulary
from iqs_diagnosis.bayes.network import CauseSymptomNetwork
from iqs_diagnosis.bayes.policy import EigPolicy, FixedOrderPolicy, mutual_information_order
from iqs_diagnosis.bayes.questions import load_questions
from iqs_diagnosis.domain.case import SymptomProfile
from iqs_diagnosis.evaluation.corpus import build_split, read_jsonl, write_jsonl
from iqs_diagnosis.evaluation.labels import CaseLabel
from iqs_diagnosis.evaluation.questions_eval import (
    OUTCOMES,
    EvalCase,
    build_eval_cases,
    paired_bootstrap,
    per_cause,
    random_policy_factory,
    run_policy,
    summarise,
)
from iqs_diagnosis.symptoms.vocabulary import Vocabulary, load_vocabulary
from iqs_sim.pipeline import run_family

REPO_ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = REPO_ROOT / "configs/taxonomy/causes.yaml"
VOCABULARY = REPO_ROOT / "configs/diagnosis/symptoms.yaml"
QUESTIONS = REPO_ROOT / "configs/diagnosis/questions.yaml"
NETWORK = REPO_ROOT / "configs/diagnosis/bayes/bn_dx_corpus_v2.json"
FAMILY_MANIFEST = REPO_ROOT / "eval_sets/diagnosis/sim/qa_eval_v1_family.json"

RANDOM_REPEATS = 20
RANDOM_SEED = 8101
N_BOOT = 10_000
BOOT_SEED = 0
NOISE_LEVELS = (0.05, 0.10)
NOISE_SEED = 8102
MISSPEC_SIGMA = 0.25
MISSPEC_SEEDS = (0, 1, 2, 3, 4)
# Added after the first results were seen (the sigma = 0.25 rules changed only ~2.5 %
# of answers); reported separately and never used for the gate.
EXPLORATORY_SIGMA = 0.5
EXPLORATORY_LABEL = "added after seeing the results (exploratory)"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_family(family_dir: Path) -> dict[str, Any]:
    committed = json.loads(FAMILY_MANIFEST.read_text(encoding="utf-8"))
    files = {p.name: _sha(p) for p in sorted(family_dir.glob("*.yaml"))}
    if files != committed["files"]:
        raise SystemExit("error: scenario family on disk does not match the committed manifest")
    overall = hashlib.sha256(
        "\n".join(f"{k} {v}" for k, v in sorted(files.items())).encode("utf-8")
    ).hexdigest()
    if overall != committed["family_sha256"]:
        raise SystemExit("error: family_sha256 mismatch")
    return committed


def _prepare(
    root: Path, vocab: Vocabulary, workers: int, previous: dict[str, Any]
) -> dict[str, Any]:
    """Simulate and extract once; when reused, keep the timings of the run that made them."""
    runs = root / "runs"
    prof_path, lab_path = root / "profiles" / "eval.jsonl", root / "labels" / "eval.jsonl"
    seconds = {k: previous.get(k) for k in ("seconds_simulate", "seconds_profiles")}
    t0 = time.perf_counter()
    if not runs.exists():
        run_family(sorted((root / "family").glob("*.yaml")), runs, TAXONOMY, workers=workers)
        seconds["seconds_simulate"] = round(time.perf_counter() - t0, 1)
    t1 = time.perf_counter()
    if not prof_path.exists():
        profiles, labels = build_split(runs, vocab)
        write_jsonl(prof_path, profiles)
        write_jsonl(lab_path, labels)
        seconds["seconds_profiles"] = round(time.perf_counter() - t1, 1)
    info = {"profiles_sha256": _sha(prof_path), "labels_sha256": _sha(lab_path), **seconds}
    if previous and any(info[k] != previous.get(k) for k in ("profiles_sha256", "labels_sha256")):
        raise SystemExit("error: profiles or labels differ from the previous report")
    return info


def _compare(
    network: CauseSymptomNetwork,
    cases: list[EvalCase],
    free: tuple[str, ...],
    candidates: tuple[str, ...],
    tau: float,
    *,
    with_per_cause: bool = False,
) -> dict[str, Any]:
    order = mutual_information_order(network, candidates)
    fixed_policy = FixedOrderPolicy(order)
    kw: dict[str, Any] = {"free": free, "candidates": candidates, "tau": tau}
    runs = {
        "eig": run_policy(network, cases, lambda _c, _r: EigPolicy(), **kw),
        "fixed": run_policy(network, cases, lambda _c, _r: fixed_policy, **kw),
        "random": run_policy(
            network, cases, random_policy_factory(RANDOM_SEED), repeats=RANDOM_REPEATS, **kw
        ),
    }
    out: dict[str, Any] = {
        "n_cases": len(cases),
        "q_max": len(candidates),
        "censored_value": len(candidates) + 1,
        "free": list(free),
        "fixed_order": list(order),
        "policies": {k: summarise(r, n_boot=N_BOOT, seed=BOOT_SEED) for k, r in runs.items()},
        "paired": {
            "eig_minus_random": paired_bootstrap(
                runs["eig"].metric, runs["random"].metric, n_boot=N_BOOT, seed=BOOT_SEED
            ),
            "eig_minus_fixed": paired_bootstrap(
                runs["eig"].metric, runs["fixed"].metric, n_boot=N_BOOT, seed=BOOT_SEED
            ),
            "fixed_minus_random": paired_bootstrap(
                runs["fixed"].metric, runs["random"].metric, n_boot=N_BOOT, seed=BOOT_SEED
            ),
        },
    }
    if with_per_cause:
        out["per_cause"] = {k: per_cause(r, cases) for k, r in runs.items()}
    return out


def _ceiling(network: CauseSymptomNetwork, cases: list[EvalCase], tau: float) -> dict[str, Any]:
    top1 = confident_right = confident_wrong = 0
    for c in cases:
        post = network.posterior_dict({s: c.answers[s] for s in network.symptoms})
        best = max(post, key=lambda k: (post[k], -network.causes.index(k)))
        top1 += best == c.true_cause
        if post[best] >= tau:
            confident_right += best == c.true_cause
            confident_wrong += best != c.true_cause
    n = len(cases)
    return {
        "n": n,
        "top1": top1 / n,
        "top1_with_posterior_ge_tau": confident_right / n,
        "wrong_with_posterior_ge_tau": confident_wrong / n,
    }


def _novel(
    network: CauseSymptomNetwork,
    cases: list[EvalCase],
    free: tuple[str, ...],
    candidates: tuple[str, ...],
    tau: float,
) -> dict[str, Any]:
    """New-problem cases: every stop names a cause the network does not have."""
    order = FixedOrderPolicy(mutual_information_order(network, candidates))
    kw: dict[str, Any] = {"free": free, "candidates": candidates, "tau": tau}
    runs = {
        "eig": run_policy(network, cases, lambda _c, _r: EigPolicy(), **kw),
        "fixed": run_policy(network, cases, lambda _c, _r: order, **kw),
        "random": run_policy(
            network, cases, random_policy_factory(RANDOM_SEED), repeats=RANDOM_REPEATS, **kw
        ),
    }
    by_cause = sorted({c.true_cause for c in cases})
    return {
        "n": len(cases),
        "n_by_cause": {k: sum(c.true_cause == k for c in cases) for k in by_cause},
        "note": "stress test: the true cause has no state in the network, so any stop is wrong",
        "policies": {
            k: {
                "confident_stop_share": float(r.shares["wrong_stop"].mean()),
                "exhausted_share": float(r.shares["exhausted"].mean()),
                "mean_questions_asked": float(r.asked.mean()),
            }
            for k, r in runs.items()
        },
    }


def _row(name: str, res: dict[str, Any]) -> str:
    p, d = res["policies"], res["paired"]
    cells = []
    for k in ("eig", "fixed", "random"):
        s = p[k]
        cells.append(
            f"{s['mean_questions_to_success']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}] "
            f"(ok {s['share']['success']:.2f} / wrong {s['share']['wrong_stop']:.2f} / "
            f"exh {s['share']['exhausted']:.2f})"
        )
    diffs = [
        f"{d[k]['mean_diff']:+.2f} [{d[k]['ci_low']:+.2f}, {d[k]['ci_high']:+.2f}]"
        for k in ("eig_minus_random", "eig_minus_fixed")
    ]
    return f"| {name} | {res['n_cases']} | " + " | ".join(cells + diffs) + " |"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path.home() / "iqs-data/sim/qa_eval_v1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--out", type=Path, default=REPO_ROOT / "reports/diagnosis/questions_qa_eval_v1.json"
    )
    args = ap.parse_args()

    t_all = time.perf_counter()
    family = _check_family(args.root / "family")
    vocab = load_vocabulary(VOCABULARY)
    questions = load_questions(QUESTIONS)
    questions.check_against(vocab)
    previous = (
        json.loads(args.out.read_text(encoding="utf-8")).get("data", {})
        if args.out.exists()
        else {}
    )
    data_info = _prepare(args.root, vocab, args.workers, previous)

    fitted = json.loads(NETWORK.read_text(encoding="utf-8"))
    network = CauseSymptomNetwork.from_json(fitted["network"])
    if network.fingerprint() != fitted["network_fingerprint"]:
        raise SystemExit("error: network fingerprint mismatch")
    tau = float(fitted["tau"])

    profiles = read_jsonl(args.root / "profiles" / "eval.jsonl", SymptomProfile)
    labels = read_jsonl(args.root / "labels" / "eval.jsonl", CaseLabel)
    known_causes = set(network.causes)
    free, cands = questions.free_codes(), questions.candidates()
    free_c = questions.free_codes(concentration_free=True)
    cands_c = questions.candidates(concentration_free=True)

    known, novel = build_eval_cases(profiles, labels, vocab, known_causes)
    print(f"qa_eval_v1: {len(known)} known-cause cases, {len(novel)} new-problem cases", flush=True)

    results: dict[str, Any] = {}
    results["main"] = _compare(network, known, free, cands, tau, with_per_cause=True)
    print("main done", flush=True)
    results["concentration_free"] = _compare(network, known, free_c, cands_c, tau)
    for eps in NOISE_LEVELS:
        k_noisy, _ = build_eval_cases(
            profiles, labels, vocab, known_causes, noise=eps, noise_seed=NOISE_SEED
        )
        results[f"noise_{eps:.2f}"] = _compare(network, k_noisy, free, cands, tau)

    def misspec(sigma: float, seed: int) -> dict[str, Any]:
        pert = perturb_vocabulary(vocab, sigma, seed)
        k_pert, _ = build_eval_cases(profiles, labels, pert, known_causes)
        flips = sum(
            a.answers[s] != b.answers[s]
            for a, b in zip(known, k_pert, strict=True)
            for s in a.answers
        )
        res = _compare(network, k_pert, free, cands, tau)
        res["answers_changed_share"] = flips / (len(known) * len(vocab.codes))
        return res

    misspec_runs = []
    for seed in MISSPEC_SEEDS:
        res = misspec(MISSPEC_SIGMA, seed)
        results[f"misspec_sigma{MISSPEC_SIGMA}_seed{seed}"] = res
        misspec_runs.append(res)
    print("sensitivity runs done", flush=True)
    exploratory: dict[str, Any] = {}
    for seed in MISSPEC_SEEDS:
        res = misspec(EXPLORATORY_SIGMA, seed)
        res["label"] = EXPLORATORY_LABEL
        exploratory[f"misspec_sigma{EXPLORATORY_SIGMA}_seed{seed}"] = res
    print("exploratory runs done", flush=True)

    report = {
        "evaluation": "step 8a smart questions",
        "simulator_only": True,
        "family": family["name"],
        "family_sha256": family["family_sha256"],
        "family_manifest": str(FAMILY_MANIFEST.relative_to(REPO_ROOT)),
        "data": data_info,
        "network_file": str(NETWORK.relative_to(REPO_ROOT)),
        "network_fingerprint": fitted["network_fingerprint"],
        "smoothing": network.smoothing,
        "tau": tau,
        "metric": (
            "questions until the true cause is top-1 with posterior >= tau; wrong stops and "
            "exhausted cases censored at q_max + 1"
        ),
        "random_repeats": RANDOM_REPEATS,
        "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "level": 0.95, "method": "percentile"},
        "noise_seed": NOISE_SEED,
        "misspecification": {"sigma": MISSPEC_SIGMA, "seeds": list(MISSPEC_SEEDS)},
        "results": results,
        "exploratory": {
            "label": EXPLORATORY_LABEL,
            "misspecification": {"sigma": EXPLORATORY_SIGMA, "seeds": list(MISSPEC_SEEDS)},
            "results": exploratory,
        },
        "ceiling_all_symptoms": _ceiling(network, known, tau),
        "new_problems": _novel(network, novel, free, cands, tau),
        "outcomes": list(OUTCOMES),
        "seconds_total": round(time.perf_counter() - t_all, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        "| run | n | EIG | fixed | random (20 orders) | EIG - random | EIG - fixed |\n"
        "| --- | --- | --- | --- | --- | --- | --- |"
    )
    for name, res in results.items():
        print(_row(name, res))
    for name, res in exploratory.items():
        print(_row(f"{name} ({EXPLORATORY_LABEL})", res))
    mean_changed = float(np.mean([r["answers_changed_share"] for r in misspec_runs]))
    print(f"misspecification: mean share of answers changed {mean_changed:.3f}")
    mean_changed_x = float(np.mean([r["answers_changed_share"] for r in exploratory.values()]))
    print(f"exploratory sigma {EXPLORATORY_SIGMA}: mean share changed {mean_changed_x:.3f}")
    print(f"ceiling: {report['ceiling_all_symptoms']}")
    print(f"new problems: {json.dumps(report['new_problems']['policies'])}")
    print(f"written {args.out} in {report['seconds_total']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
