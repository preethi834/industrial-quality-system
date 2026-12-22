"""Question set and simulated answerer (step 8a)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from iqs_diagnosis.bayes.answerer import answer_table, case_rng, perturb_vocabulary
from iqs_diagnosis.bayes.questions import QuestionSet, load_questions
from iqs_diagnosis.symptoms.simulator_profile import FEATURE_NAMES
from iqs_diagnosis.symptoms.vocabulary import load_vocabulary

from .conftest import REPO_ROOT, VOCABULARY_PATH

QUESTIONS_PATH = REPO_ROOT / "configs" / "diagnosis" / "questions.yaml"


def _random_features(rng: np.random.Generator) -> dict[str, float]:
    return {name: float(rng.normal(0.0, 2.0)) for name in FEATURE_NAMES}


# -- question set ---------------------------------------------------------------------


def test_config_covers_the_vocabulary_exactly() -> None:
    qs = load_questions(QUESTIONS_PATH)
    vocab = load_vocabulary(VOCABULARY_PATH)
    qs.check_against(vocab)
    assert set(qs.free) | set(qs.candidates()) == set(vocab.codes)
    assert qs.free == ("reject_rate_increase", "reject_reason_dimension", "reject_reason_surface")


def test_concentration_sensitivity_moves_three_codes() -> None:
    qs = load_questions(QUESTIONS_PATH)
    base, conc = qs.candidates(), qs.candidates(concentration_free=True)
    moved = set(base) - set(conc)
    assert moved == set(qs.free_concentration) and len(moved) == 3
    assert set(qs.free_codes(concentration_free=True)) == set(qs.free) | moved
    assert [c for c in base if c in conc] == list(conc)  # order kept


def test_question_lookup() -> None:
    qs = load_questions(QUESTIONS_PATH)
    assert qs.get("gauge_check_drift").kind == "engineer"
    with pytest.raises(KeyError):
        qs.get("reject_rate_increase")


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ({"free": ["a", "q1"]}, "cannot also be a question"),
        ({"free_concentration": ["zz"]}, "must be questions"),
        (
            {
                "questions": [
                    {"code": "q1", "kind": "engineer", "text_en": "x"},
                    {"code": "q1", "kind": "engineer", "text_en": "y"},
                ]
            },
            "duplicate",
        ),
    ],
)
def test_question_set_validation(patch: dict[str, object], match: str) -> None:
    data: dict[str, object] = {
        "version": "0",
        "vocabulary_version": "0",
        "free": ["a"],
        "questions": [{"code": "q1", "kind": "data_check", "text_en": "x"}],
    }
    data.update(patch)
    with pytest.raises(ValidationError, match=match):
        QuestionSet.model_validate(data)


def test_check_against_reports_gaps(tmp_path: Path) -> None:
    vocab = load_vocabulary(VOCABULARY_PATH)
    qs = QuestionSet.model_validate(
        {
            "version": "0",
            "vocabulary_version": vocab.version,
            "free": ["reject_rate_increase"],
            "questions": [{"code": "made_up", "kind": "engineer", "text_en": "x"}],
        }
    )
    with pytest.raises(ValueError, match="made_up"):
        qs.check_against(vocab)
    wrong = qs.model_copy(update={"vocabulary_version": "9.9"})
    with pytest.raises(ValueError, match="vocabulary"):
        wrong.check_against(vocab)


# -- answerer -------------------------------------------------------------------------


def test_exact_answers_equal_the_profile_codes() -> None:
    """With exact rules and no noise, 'yes' answers are exactly the observed symptom codes."""
    vocab = load_vocabulary(VOCABULARY_PATH)
    rng = np.random.default_rng(0)
    for _ in range(200):
        feats = _random_features(rng)
        table = answer_table(vocab, feats, {"reject_rate_increase"})
        observed = {s.code for s in vocab.observe(feats, {}, {"reject_rate_increase"})}
        assert {c for c, yes in table.items() if yes} == observed
        assert set(table) == set(vocab.codes)


def test_case_symptom_follows_the_case() -> None:
    vocab = load_vocabulary(VOCABULARY_PATH)
    feats = dict.fromkeys(FEATURE_NAMES, 0.0)
    assert answer_table(vocab, feats, {"reject_rate_increase"})["reject_rate_increase"]
    assert not answer_table(vocab, feats, set())["reject_rate_increase"]


def test_noise_flips_at_the_stated_rate_and_is_reproducible() -> None:
    vocab = load_vocabulary(VOCABULARY_PATH)
    rng = np.random.default_rng(1)
    feats = [_random_features(rng) for _ in range(400)]
    flips = total = 0
    for i, f in enumerate(feats):
        exact = answer_table(vocab, f, set())
        noisy = answer_table(vocab, f, set(), noise=0.1, rng=case_rng(5, f"c{i}"))
        again = answer_table(vocab, f, set(), noise=0.1, rng=case_rng(5, f"c{i}"))
        assert noisy == again
        flips += sum(exact[c] != noisy[c] for c in exact)
        total += len(exact)
    assert flips / total == pytest.approx(0.1, abs=0.015)


def test_noise_arguments_are_checked() -> None:
    vocab = load_vocabulary(VOCABULARY_PATH)
    feats = dict.fromkeys(FEATURE_NAMES, 0.0)
    with pytest.raises(ValueError, match="rng"):
        answer_table(vocab, feats, set(), noise=0.1)
    with pytest.raises(ValueError, match="noise"):
        answer_table(vocab, feats, set(), noise=0.5, rng=np.random.default_rng(0))


def test_case_rng_depends_on_seed_and_case_only() -> None:
    a = case_rng(1, "SIM-1").random(3)
    np.testing.assert_array_equal(a, case_rng(1, "SIM-1").random(3))
    assert not np.array_equal(a, case_rng(2, "SIM-1").random(3))
    assert not np.array_equal(a, case_rng(1, "SIM-2").random(3))


def test_perturbation_moves_thresholds_reproducibly() -> None:
    vocab = load_vocabulary(VOCABULARY_PATH)
    assert perturb_vocabulary(vocab, 0.0, seed=3) == vocab
    p1 = perturb_vocabulary(vocab, 0.3, seed=3)
    assert p1 == perturb_vocabulary(vocab, 0.3, seed=3)
    assert p1 != perturb_vocabulary(vocab, 0.3, seed=4)
    assert p1.codes == vocab.codes
    for old, new in zip(vocab.symptoms, p1.symptoms, strict=True):
        assert [(n, op) for n, op, _ in old.all] == [(n, op) for n, op, _ in new.all]
        for (_, _, t0), (_, _, t1) in zip(old.all, new.all, strict=True):
            assert t1 != t0
            assert np.sign(t1) == np.sign(t0)
    with pytest.raises(ValueError, match="sigma"):
        perturb_vocabulary(vocab, -0.1, seed=0)


def test_perturbed_answers_differ_from_exact_on_some_cases() -> None:
    vocab = load_vocabulary(VOCABULARY_PATH)
    pert = perturb_vocabulary(vocab, 0.3, seed=0)
    rng = np.random.default_rng(2)
    diffs = 0
    for _ in range(300):
        f = _random_features(rng)
        a, b = answer_table(vocab, f, set()), answer_table(pert, f, set())
        diffs += sum(a[c] != b[c] for c in a)
    assert diffs > 0
