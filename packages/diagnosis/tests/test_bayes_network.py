"""Cause-symptom network and expected information gain (step 8a)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from iqs_diagnosis.bayes import (
    CauseSymptomNetwork,
    entropy_bits,
    fit_network,
    mutual_information,
    rank_questions,
    score_question,
)


def _net(
    prior: list[float], p_present: list[list[float]], symptoms: tuple[str, ...]
) -> CauseSymptomNetwork:
    causes = tuple(f"C{i}" for i in range(len(prior)))
    return CauseSymptomNetwork(
        causes=causes,
        symptoms=symptoms,
        prior=np.asarray(prior),
        p_present=np.asarray(p_present),
        smoothing=1.0,
        n_fit=dict.fromkeys(causes, 1),
    )


TWO = _net([0.5, 0.5], [[0.9, 0.5], [0.1, 0.5]], ("s", "flat"))


def _random_net(seed: int, n_causes: int = 5, n_symptoms: int = 6) -> CauseSymptomNetwork:
    rng = np.random.default_rng(seed)
    prior = rng.dirichlet(np.ones(n_causes))
    p = rng.uniform(0.02, 0.98, size=(n_causes, n_symptoms))
    return _net(list(prior), p.tolist(), tuple(f"s{j}" for j in range(n_symptoms)))


# -- fit ------------------------------------------------------------------------------


def test_fit_hand_computed_with_smoothing() -> None:
    sets = [{"a"}, {"a", "b"}, set(), {"b", "not_listed"}]
    labels = ["X", "X", "X", "Y"]
    net = fit_network(sets, labels, ["a", "b"], smoothing=1.0)
    assert net.causes == ("X", "Y")
    # X: 3 cases, a in 2, b in 1 -> (2+1)/(3+2), (1+1)/(3+2); Y: 1 case, b in 1.
    np.testing.assert_allclose(net.p_present, [[3 / 5, 2 / 5], [1 / 3, 2 / 3]])
    np.testing.assert_allclose(net.prior, [0.5, 0.5])
    assert net.n_fit == {"X": 3, "Y": 1}


def test_fit_refuses_bad_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        fit_network([{"a"}], ["X", "Y"], ["a"])
    with pytest.raises(ValueError, match="without fit cases"):
        fit_network([{"a"}, set()], ["X", "Y"], ["a"], causes=["X", "Y", "Z"])
    with pytest.raises(ValueError, match="not in the cause list"):
        fit_network([{"a"}, set()], ["X", "Y"], ["a"], causes=["X", "Z"])
    with pytest.raises(ValueError, match="smoothing"):
        fit_network([{"a"}, set()], ["X", "Y"], ["a"], smoothing=0.0)


def test_network_validates_parameters() -> None:
    with pytest.raises(ValueError, match="strictly between"):
        _net([0.5, 0.5], [[1.0], [0.5]], ("s",))
    with pytest.raises(ValueError, match="sum to 1"):
        _net([0.5, 0.6], [[0.5], [0.5]], ("s",))


# -- posterior ------------------------------------------------------------------------


def test_posterior_hand_computed() -> None:
    np.testing.assert_allclose(TWO.posterior({}), [0.5, 0.5])
    np.testing.assert_allclose(TWO.posterior({"s": True}), [0.9, 0.1])
    np.testing.assert_allclose(TWO.posterior({"s": False}), [0.1, 0.9])
    np.testing.assert_allclose(TWO.posterior({"s": True, "flat": False}), [0.9, 0.1])
    assert TWO.posterior_dict({"s": True}) == pytest.approx({"C0": 0.9, "C1": 0.1})
    with pytest.raises(KeyError, match="unknown symptom"):
        TWO.posterior({"nope": True})


def test_posterior_survives_many_unlikely_answers() -> None:
    net = _net([0.5, 0.5], [[1e-6] * 200, [2e-6] * 200], tuple(f"s{j}" for j in range(200)))
    post = net.posterior(dict.fromkeys(net.symptoms, True))
    assert np.isfinite(post).all()
    assert post.sum() == pytest.approx(1.0)
    assert post[1] > 0.999


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_posterior_agrees_with_pgmpy(seed: int) -> None:
    from pgmpy.inference import VariableElimination

    net = _random_net(seed)
    infer = VariableElimination(net.to_pgmpy())
    rng = np.random.default_rng(100 + seed)
    for k in (0, 1, 3, 6):
        chosen = rng.choice(net.symptoms, size=k, replace=False)
        evidence = {str(s): bool(rng.integers(2)) for s in chosen}
        ours = net.posterior(evidence)
        theirs = infer.query(
            ["cause"], evidence={s: int(v) for s, v in evidence.items()}, show_progress=False
        )
        ref = [theirs.get_value(cause=c) for c in net.causes]
        np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-12)


def test_prior_counts_dirichlet_mean() -> None:
    net = TWO.with_prior_counts({"C0": 3, "unknown_cause": 50}, alpha0=1.0)
    np.testing.assert_allclose(net.prior, [4 / 5, 1 / 5])
    np.testing.assert_allclose(net.p_present, TWO.p_present)
    with pytest.raises(ValueError, match="alpha0"):
        TWO.with_prior_counts({}, alpha0=0)
    with pytest.raises(ValueError, match=">= 0"):
        TWO.with_prior_counts({"C0": -1})


def test_json_round_trip_and_fingerprint(tmp_path: Path) -> None:
    net = _random_net(7)
    path = tmp_path / "net.json"
    net.save(path)
    back = CauseSymptomNetwork.load(path)
    assert back.causes == net.causes and back.symptoms == net.symptoms
    np.testing.assert_array_equal(back.p_present, net.p_present)
    assert back.fingerprint() == net.fingerprint()
    assert net.with_prior_counts({"C0": 1}).fingerprint() != net.fingerprint()


# -- EIG ------------------------------------------------------------------------------


def test_entropy_bits() -> None:
    assert entropy_bits(np.array([0.5, 0.5])) == pytest.approx(1.0)
    assert entropy_bits(np.array([1.0, 0.0])) == 0.0
    assert entropy_bits(np.full(8, 1 / 8)) == pytest.approx(3.0)


def test_eig_hand_computed() -> None:
    h_09 = -(0.9 * math.log2(0.9) + 0.1 * math.log2(0.1))
    q = score_question(TWO, {}, "s")
    assert q.p_yes == pytest.approx(0.5)
    assert q.eig_bits == pytest.approx(1.0 - h_09)
    assert score_question(TWO, {}, "flat").eig_bits == pytest.approx(0.0, abs=1e-12)
    assert mutual_information(TWO, "s") == pytest.approx(1.0 - h_09)


def test_eig_refuses_answered_question() -> None:
    with pytest.raises(ValueError, match="already answered"):
        score_question(TWO, {"s": True}, "s")


@pytest.mark.parametrize("seed", range(5))
def test_eig_is_a_bounded_mutual_information(seed: int) -> None:
    net = _random_net(seed)
    for k in (0, 2, 4):
        evidence = {s: bool(i % 2) for i, s in enumerate(net.symptoms[:k])}
        h = entropy_bits(net.posterior(evidence))
        for s in net.symptoms[k:]:
            q = score_question(net, evidence, s)
            assert 0.0 <= q.eig_bits <= h + 1e-12
            assert q.eig_bits <= 1.0 + 1e-12  # a binary answer carries at most one bit
            # P(S = 1 | e) from the network matches the law of total probability.
            post = net.posterior(evidence)
            assert q.p_yes == pytest.approx(float(post @ net.p_present[:, net.symptoms.index(s)]))


@pytest.mark.parametrize("seed", range(3))
def test_eig_matches_brute_force_expected_entropy(seed: int) -> None:
    """EIG equals H(C) minus the entropy averaged over every possible answer."""
    net = _random_net(seed, n_causes=3, n_symptoms=3)
    s = net.symptoms[0]
    prior_h = entropy_bits(net.posterior({}))
    expected = 0.0
    for answer in (True, False):
        joint = net.prior * (net.p_present[:, 0] if answer else 1.0 - net.p_present[:, 0])
        expected += joint.sum() * entropy_bits(joint / joint.sum())
    assert score_question(net, {}, s).eig_bits == pytest.approx(prior_h - expected)


def test_rank_questions_order_and_ties() -> None:
    net = _net(
        [0.5, 0.5], [[0.9, 0.5, 0.6, 0.9], [0.1, 0.5, 0.4, 0.1]], ("a", "flat", "weak", "a2")
    )
    ranked = [q.symptom for q in rank_questions(net, {}, ["flat", "weak", "a2", "a"])]
    # a2 and a tie: the candidate order decides.
    assert ranked == ["a2", "a", "weak", "flat"]
    assert [q.symptom for q in rank_questions(net, {"a": True}, ["a", "weak"])] == ["weak"]


def test_greedy_eig_never_worse_than_any_single_question() -> None:
    """The top-ranked question has the largest one-step expected entropy reduction."""
    net = _random_net(11)
    for evidence in ({}, {"s0": True}, {"s0": False, "s3": True}):
        ranked = rank_questions(net, evidence, net.symptoms)
        best = ranked[0].eig_bits
        assert all(best >= q.eig_bits for q in ranked)
        assert [q.eig_bits for q in ranked] == sorted((q.eig_bits for q in ranked), reverse=True)


def test_fit_then_posterior_identifies_clean_causes() -> None:
    """Perfectly separating symptoms: one answer identifies the cause."""
    symptoms = ["sa", "sb", "sc"]
    sets: list[set[str]] = []
    labels: list[str] = []
    for cause in ("A", "B", "C"):
        for _ in range(20):
            sets.append({f"s{cause.lower()}"})
            labels.append(cause)
    net = fit_network(sets, labels, symptoms, smoothing=0.5)
    post = net.posterior_dict({"sb": True})
    assert max(post, key=post.__getitem__) == "B"
    assert post["B"] > 0.95


def test_committed_network_file_is_consistent() -> None:
    """configs/diagnosis/bayes: fingerprint matches, tau follows the stated dev rule."""
    import json

    from iqs_diagnosis.symptoms.vocabulary import load_vocabulary

    from .conftest import REPO_ROOT, VOCABULARY_PATH

    data = json.loads(
        (REPO_ROOT / "configs/diagnosis/bayes/bn_dx_corpus_v2.json").read_text(encoding="utf-8")
    )
    net = CauseSymptomNetwork.from_json(data["network"])
    assert net.fingerprint() == data["network_fingerprint"]
    assert net.symptoms == load_vocabulary(VOCABULARY_PATH).codes
    assert len(net.causes) == 8
    table = data["selection"]["tau_table"]
    meeting = [r["tau"] for r in table if r["wrong_stop"] <= 0.05]
    assert data["tau_rule_met"] and data["tau"] == min(meeting)
    best = min(data["selection"]["smoothing_table"], key=lambda r: r["dev_nll"])
    assert net.smoothing == best["smoothing"]
    grid = data["selection"]["smoothing_grid"]
    assert min(grid) < net.smoothing < max(grid)  # optimum not on the grid edge
