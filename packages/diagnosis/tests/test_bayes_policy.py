"""Question policies, the ask-until-confident loop and the evaluation helpers (step 8a)."""

from __future__ import annotations

import numpy as np
import pytest

from iqs_diagnosis.bayes import CauseSymptomNetwork
from iqs_diagnosis.bayes.policy import (
    EigPolicy,
    FixedOrderPolicy,
    RandomPolicy,
    mutual_information_order,
    run_episode,
)
from iqs_diagnosis.evaluation.questions_eval import (
    EvalCase,
    bootstrap_mean_ci,
    outcome_of,
    paired_bootstrap,
    per_cause,
    questions_metric,
    random_policy_factory,
    run_policy,
    select_tau,
    summarise,
)

SYMPTOMS = ("free", "weak", "split_ab", "split_cd", "flat")
# Four causes. "split_ab" separates {A, B} from {C, D}; "split_cd" separates C from D
# and A from B in the same way; "weak" is weakly informative; "flat" carries nothing.
P = np.array(
    [
        # free  weak  split_ab split_cd flat
        [0.5, 0.6, 0.99, 0.99, 0.5],  # A
        [0.5, 0.6, 0.99, 0.01, 0.5],  # B
        [0.5, 0.4, 0.01, 0.99, 0.5],  # C
        [0.5, 0.4, 0.01, 0.01, 0.5],  # D
    ]
)
NET = CauseSymptomNetwork(
    causes=("A", "B", "C", "D"),
    symptoms=SYMPTOMS,
    prior=np.full(4, 0.25),
    p_present=P,
    smoothing=1.0,
    n_fit=dict.fromkeys("ABCD", 10),
)
CANDIDATES = ("weak", "split_ab", "split_cd", "flat")
ANSWERS = {"A": (True, True), "B": (True, False), "C": (False, True), "D": (False, False)}


def _answers(cause: str) -> dict[str, bool]:
    ab, cd = ANSWERS[cause]
    return {"free": True, "weak": cause in "AB", "split_ab": ab, "split_cd": cd, "flat": False}


def _cases() -> list[EvalCase]:
    return [EvalCase(f"c{i}-{k}", k, _answers(k)) for i in range(3) for k in "ABCD"]


# -- loop -----------------------------------------------------------------------------


def test_eig_asks_the_two_splitting_questions_and_stops() -> None:
    ep = run_episode(
        NET, _answers("C"), free=("free",), candidates=CANDIDATES, policy=EigPolicy(), tau=0.9
    )
    assert [s.question for s in ep.steps] == ["split_ab", "split_cd"]
    assert ep.stopped and ep.top_cause == "C" and ep.top_probability >= 0.9
    assert ep.n_questions == 2
    assert ep.posterior["C"] == pytest.approx(ep.top_probability)


def test_fixed_order_follows_its_order() -> None:
    policy = FixedOrderPolicy(("flat", "weak", "split_ab", "split_cd"))
    ep = run_episode(NET, _answers("B"), free=(), candidates=CANDIDATES, policy=policy, tau=0.9)
    assert [s.question for s in ep.steps] == ["flat", "weak", "split_ab", "split_cd"]
    assert ep.top_cause == "B"


def test_mutual_information_order_puts_flat_last() -> None:
    order = mutual_information_order(NET, CANDIDATES)
    assert set(order[:2]) == {"split_ab", "split_cd"}
    assert order[-1] == "flat"


def test_stops_before_any_question_when_free_evidence_suffices() -> None:
    ep = run_episode(
        NET, _answers("A"), free=("split_ab", "split_cd"), candidates=("weak", "flat"),
        policy=EigPolicy(), tau=0.9,
    )  # fmt: skip
    assert ep.stopped and ep.n_questions == 0 and ep.top_cause == "A"


def test_exhausts_when_tau_is_unreachable() -> None:
    ep = run_episode(
        NET, _answers("A"), free=(), candidates=CANDIDATES, policy=EigPolicy(), tau=1.0
    )
    assert not ep.stopped and ep.n_questions == len(CANDIDATES)


def test_budget_limits_questions() -> None:
    ep = run_episode(
        NET, _answers("A"), free=(), candidates=CANDIDATES, policy=EigPolicy(), tau=1.0,
        max_questions=1,
    )  # fmt: skip
    assert ep.n_questions == 1 and not ep.stopped


def test_loop_input_checks() -> None:
    with pytest.raises(ValueError, match="tau"):
        run_episode(NET, _answers("A"), free=(), candidates=CANDIDATES, policy=EigPolicy(), tau=0)
    with pytest.raises(ValueError, match="cannot be asked"):
        run_episode(
            NET, _answers("A"), free=("weak",), candidates=CANDIDATES, policy=EigPolicy(), tau=0.9
        )
    with pytest.raises(ValueError, match="answers missing"):
        run_episode(
            NET, {"weak": True}, free=(), candidates=CANDIDATES, policy=EigPolicy(), tau=0.9
        )


def test_random_policy_is_reproducible() -> None:
    def order(seed: int) -> list[str]:
        ep = run_episode(
            NET, _answers("A"), free=(), candidates=CANDIDATES,
            policy=RandomPolicy(np.random.default_rng(seed)), tau=1.0,
        )  # fmt: skip
        return [s.question for s in ep.steps]

    assert order(1) == order(1)
    assert sorted(order(1)) == sorted(CANDIDATES)
    assert len({tuple(order(s)) for s in range(20)}) > 1


# -- outcomes and metric --------------------------------------------------------------


def test_outcomes_and_censoring() -> None:
    kw = {"free": (), "candidates": CANDIDATES, "policy": EigPolicy()}
    ok = run_episode(NET, _answers("C"), tau=0.9, **kw)  # type: ignore[arg-type]
    assert outcome_of(ok, "C") == "success"
    assert questions_metric(ok, "C", q_max=4) == 2
    assert outcome_of(ok, "D") == "wrong_stop"
    assert questions_metric(ok, "D", q_max=4) == 5
    out = run_episode(NET, _answers("C"), tau=1.0, **kw)  # type: ignore[arg-type]
    assert outcome_of(out, "C") == "exhausted"
    assert questions_metric(out, "C", q_max=4) == 5


def test_run_policy_eig_vs_fixed_bad_order() -> None:
    cases = _cases()
    eig = run_policy(
        NET, cases, lambda _c, _r: EigPolicy(), free=(), candidates=CANDIDATES, tau=0.9
    )
    bad = FixedOrderPolicy(("flat", "weak", "split_ab", "split_cd"))
    fixed = run_policy(NET, cases, lambda _c, _r: bad, free=(), candidates=CANDIDATES, tau=0.9)
    np.testing.assert_array_equal(eig.metric, np.full(len(cases), 2.0))
    np.testing.assert_array_equal(fixed.metric, np.full(len(cases), 4.0))
    assert summarise(eig)["share"] == {"success": 1.0, "wrong_stop": 0.0, "exhausted": 0.0}
    d = paired_bootstrap(eig.metric, fixed.metric)
    assert d["mean_diff"] == pytest.approx(-2.0)
    assert d["ci_low"] == pytest.approx(-2.0) and d["ci_high"] == pytest.approx(-2.0)
    assert set(per_cause(eig, cases)) == set("ABCD")


def test_random_runs_are_paired_and_order_independent() -> None:
    cases = _cases()
    make = random_policy_factory(seed=3)
    kw = {"free": (), "candidates": CANDIDATES, "tau": 0.9, "repeats": 5}
    a = run_policy(NET, cases, make, **kw)  # type: ignore[arg-type]
    b = run_policy(NET, cases[::-1], make, **kw)  # type: ignore[arg-type]
    np.testing.assert_array_equal(a.metric, b.metric[::-1])
    total = sum(a.shares[o] for o in ("success", "wrong_stop", "exhausted"))
    np.testing.assert_allclose(total, 1.0)
    assert np.all(a.metric >= 2.0)  # random can never beat the two splitting questions


def test_bootstrap_helpers() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    mean, lo, hi = bootstrap_mean_ci(x, seed=1)
    assert mean == 2.5 and 1.0 <= lo < mean < hi <= 4.0
    assert bootstrap_mean_ci(x, seed=1) == (mean, lo, hi)
    with pytest.raises(ValueError, match="same shape"):
        paired_bootstrap(x, x[:2])
    with pytest.raises(ValueError, match="no cases"):
        bootstrap_mean_ci(np.array([]))


def test_select_tau_takes_the_smallest_value_meeting_the_rule() -> None:
    # A noisy case set: half of the C cases answer like D on split_cd.
    cases = _cases() + [EvalCase(f"n{i}", "C", _answers("D")) for i in range(2)]
    tau, met, table = select_tau(
        NET, cases, free=(), candidates=CANDIDATES, grid=(0.5, 0.9, 0.999999), max_wrong_stop=0.2
    )
    assert met and tau == 0.5
    assert [r["tau"] for r in table] == [0.5, 0.9, 0.999999]
    tau2, met2, _ = select_tau(
        NET, cases, free=(), candidates=CANDIDATES, grid=(0.5, 0.9), max_wrong_stop=0.0
    )
    assert not met2 and tau2 == 0.9
