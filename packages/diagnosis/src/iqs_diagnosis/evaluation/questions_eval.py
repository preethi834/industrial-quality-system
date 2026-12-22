"""Evaluation of the smart-question policies (step 8a, simulator only).

Per known-cause case and policy, one episode (``bayes.policy.run_episode``) ends as:

- ``success``    the loop stopped (top cause >= tau) on the true cause;
- ``wrong_stop`` the loop stopped on a wrong cause;
- ``exhausted``  every question was asked and no cause reached tau.

Metric (owner decision 2026-12-10): questions until the true cause is top-1 with
posterior >= tau = the number asked for a success; wrong stops and exhausted cases are
censored at ``Q_max + 1``. Shares of each outcome are reported next to the mean.

The random policy is run ``repeats`` times per case with a per-case generator and
averaged per case, so all comparisons stay paired by case. Confidence intervals are
percentile bootstrap intervals over cases.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from iqs_diagnosis.bayes.answerer import answer_table, case_rng
from iqs_diagnosis.bayes.network import CauseSymptomNetwork, fit_network
from iqs_diagnosis.bayes.policy import (
    EigPolicy,
    Episode,
    QuestionPolicy,
    RandomPolicy,
    run_episode,
)
from iqs_diagnosis.domain.case import SymptomProfile
from iqs_diagnosis.evaluation.labels import CaseLabel
from iqs_diagnosis.symptoms.vocabulary import Vocabulary

Outcome = Literal["success", "wrong_stop", "exhausted"]
OUTCOMES: tuple[Outcome, ...] = ("success", "wrong_stop", "exhausted")


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    true_cause: str
    answers: Mapping[str, bool]


def outcome_of(episode: Episode, true_cause: str) -> Outcome:
    if not episode.stopped:
        return "exhausted"
    return "success" if episode.top_cause == true_cause else "wrong_stop"


def questions_metric(episode: Episode, true_cause: str, q_max: int) -> int:
    return episode.n_questions if outcome_of(episode, true_cause) == "success" else q_max + 1


@dataclass(frozen=True)
class PolicyRun:
    """Per-case results of one policy (case order = input order)."""

    policy: str
    metric: NDArray[np.float64]  # questions-to-success, censored at q_max + 1
    asked: NDArray[np.float64]  # questions actually asked
    shares: Mapping[Outcome, NDArray[np.float64]]  # per case, share of repeats


def run_policy(
    network: CauseSymptomNetwork,
    cases: Sequence[EvalCase],
    make_policy: Callable[[EvalCase, int], QuestionPolicy],
    *,
    free: Sequence[str],
    candidates: Sequence[str],
    tau: float,
    repeats: int = 1,
) -> PolicyRun:
    q_max = len(candidates)
    metric = np.zeros(len(cases))
    asked = np.zeros(len(cases))
    shares = {o: np.zeros(len(cases)) for o in OUTCOMES}
    name = ""
    for i, case in enumerate(cases):
        for r in range(repeats):
            policy = make_policy(case, r)
            name = policy.name
            ep = run_episode(
                network, case.answers, free=free, candidates=candidates, policy=policy, tau=tau
            )
            metric[i] += questions_metric(ep, case.true_cause, q_max) / repeats
            asked[i] += ep.n_questions / repeats
            shares[outcome_of(ep, case.true_cause)][i] += 1.0 / repeats
    return PolicyRun(policy=name, metric=metric, asked=asked, shares=shares)


def bootstrap_mean_ci(
    x: NDArray[np.float64], *, n_boot: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval over cases."""
    if len(x) == 0:
        raise ValueError("no cases")
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, float]:
    """Mean of a - b over cases with a percentile bootstrap CI (cases resampled jointly)."""
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same shape")
    mean, lo, hi = bootstrap_mean_ci(a - b, n_boot=n_boot, seed=seed, level=level)
    return {"mean_diff": mean, "ci_low": lo, "ci_high": hi, "n": len(a)}


def summarise(run: PolicyRun, *, n_boot: int = 10_000, seed: int = 0) -> dict[str, Any]:
    mean, lo, hi = bootstrap_mean_ci(run.metric, n_boot=n_boot, seed=seed)
    return {
        "policy": run.policy,
        "n": len(run.metric),
        "mean_questions_to_success": mean,
        "ci95": [lo, hi],
        "mean_questions_asked": float(run.asked.mean()),
        "share": {o: float(run.shares[o].mean()) for o in OUTCOMES},
    }


def per_cause(run: PolicyRun, cases: Sequence[EvalCase]) -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    for cause in sorted({c.true_cause for c in cases}):
        m = np.array([c.true_cause == cause for c in cases])
        out[cause] = {
            "n": int(m.sum()),
            "mean_questions_to_success": float(run.metric[m].mean()),
            "success": float(run.shares["success"][m].mean()),
            "wrong_stop": float(run.shares["wrong_stop"][m].mean()),
        }
    return out


# -- model selection on dev ---------------------------------------------------------


def mean_nll_all_evidence(network: CauseSymptomNetwork, cases: Sequence[EvalCase]) -> float:
    """Mean -log P(true cause | every symptom answered) over known-cause cases."""
    total = 0.0
    for c in cases:
        post = network.posterior_dict({s: c.answers[s] for s in network.symptoms})
        total -= float(np.log(max(post[c.true_cause], 1e-300)))
    return total / len(cases)


def select_smoothing(
    fit_sets: Sequence[set[str]],
    fit_labels: Sequence[str],
    symptoms: Sequence[str],
    dev_cases: Sequence[EvalCase],
    grid: Sequence[float],
) -> tuple[float, list[dict[str, float]]]:
    """Smoothing with the lowest dev NLL (all symptoms known); ties go to the smaller."""
    table = []
    for a in grid:
        net = fit_network(fit_sets, fit_labels, symptoms, smoothing=a)
        table.append({"smoothing": a, "dev_nll": mean_nll_all_evidence(net, dev_cases)})
    best = min(table, key=lambda r: (r["dev_nll"], r["smoothing"]))
    return best["smoothing"], table


def select_tau(
    network: CauseSymptomNetwork,
    dev_cases: Sequence[EvalCase],
    *,
    free: Sequence[str],
    candidates: Sequence[str],
    grid: Sequence[float],
    max_wrong_stop: float = 0.05,
) -> tuple[float, bool, list[dict[str, float]]]:
    """Smallest tau whose EIG wrong-stop rate on dev is <= ``max_wrong_stop``.

    Returns (tau, rule_met, table). If no grid value meets the rule, the largest is
    returned with ``rule_met = False``.
    """
    table = []
    for tau in sorted(grid):
        run = run_policy(
            network,
            dev_cases,
            lambda _c, _r: EigPolicy(),
            free=free,
            candidates=candidates,
            tau=tau,
        )
        s = summarise(run, n_boot=200)
        table.append(
            {
                "tau": tau,
                "wrong_stop": s["share"]["wrong_stop"],
                "success": s["share"]["success"],
                "exhausted": s["share"]["exhausted"],
                "mean_questions_to_success": s["mean_questions_to_success"],
            }
        )
    for row in table:
        if row["wrong_stop"] <= max_wrong_stop:
            return row["tau"], True, table
    return table[-1]["tau"], False, table


def random_policy_factory(seed: int) -> Callable[[EvalCase, int], QuestionPolicy]:
    """Random policy with one generator per (seed, case, repeat), independent of order."""

    def make(case: EvalCase, repeat: int) -> QuestionPolicy:
        return RandomPolicy(case_rng(seed * 1000 + repeat, case.case_id))

    return make


# -- cases from a corpus split --------------------------------------------------------


def build_eval_cases(
    profiles: Sequence[SymptomProfile],
    labels: Sequence[CaseLabel],
    answer_vocabulary: Vocabulary,
    known_causes: Collection[str],
    *,
    noise: float = 0.0,
    noise_seed: int = 0,
) -> tuple[list[EvalCase], list[EvalCase]]:
    """(known-cause cases, new-problem cases) with one answer table per case.

    Answers come from the observed features through ``answer_vocabulary`` (the exact or
    a perturbed rule set), flipped with probability ``noise``; case-level symptoms are
    the ones the profile reports.
    """
    case_level = {s.code for s in answer_vocabulary.symptoms if s.source == "case"}
    known: list[EvalCase] = []
    novel: list[EvalCase] = []
    for prof, lab in zip(profiles, labels, strict=True):
        if prof.case_id != lab.case_id:
            raise ValueError("profiles and labels are not aligned")
        answers = answer_table(
            answer_vocabulary,
            prof.features,
            case_level & set(prof.codes),
            noise=noise,
            rng=case_rng(noise_seed, prof.case_id) if noise > 0 else None,
        )
        case = EvalCase(prof.case_id, lab.cause_code, answers)
        (known if lab.cause_code in known_causes else novel).append(case)
    return known, novel
