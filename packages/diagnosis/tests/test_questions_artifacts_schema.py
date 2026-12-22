"""Committed step-8a files with hashes: fixed schema, nothing else.

``configs/diagnosis/bayes/bn_dx_corpus_v2.json`` and
``reports/diagnosis/questions_qa_eval_v1.json`` hold SHA-256 hashes and a network
fingerprint, so they are excluded from the secret scan (exact paths, owner decision).
This test is what keeps anything other than the expected fields out: every key set is
fixed and every string value is a hash at a hash key, a cause or symptom code, or one of
a few fixed texts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from iqs_common.taxonomy import load_taxonomy
from iqs_diagnosis.symptoms.vocabulary import load_vocabulary

from .conftest import REPO_ROOT, TAXONOMY_PATH, VOCABULARY_PATH

NETWORK_FILE = REPO_ROOT / "configs/diagnosis/bayes/bn_dx_corpus_v2.json"
REPORT_FILE = REPO_ROOT / "reports/diagnosis/questions_qa_eval_v1.json"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX12 = re.compile(r"^[0-9a-f]{12}$")
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")

# ---- network file -------------------------------------------------------------------
NET_TOP = {
    "fitted_on", "network", "network_fingerprint", "selection", "tau", "tau_rule",
    "tau_rule_met",
}  # fmt: skip
FITTED_ON = {
    "corpus", "dev_profiles_sha256", "n_dev_known", "n_dev_novel", "n_train",
    "questions_sha256", "questions_version", "train_profiles_sha256", "vocabulary_sha256",
    "vocabulary_version",
}  # fmt: skip
NETWORK = {"causes", "format_version", "n_fit", "p_present", "prior", "smoothing", "symptoms"}
SELECTION = {"smoothing_grid", "smoothing_table", "tau_grid", "tau_table"}
SMOOTHING_ROW = {"dev_nll", "smoothing"}
TAU_ROW = {"exhausted", "mean_questions_to_success", "success", "tau", "wrong_stop"}

# ---- evaluation report --------------------------------------------------------------
REPORT_TOP = {
    "bootstrap", "ceiling_all_symptoms", "data", "evaluation", "exploratory", "family",
    "family_manifest", "family_sha256", "metric", "misspecification", "network_file",
    "network_fingerprint", "new_problems", "noise_seed", "outcomes", "random_repeats",
    "seconds_total", "simulator_only", "smoothing", "tau", "results",
}  # fmt: skip
BOOTSTRAP = {"level", "method", "n_boot", "seed"}
CEILING = {"n", "top1", "top1_with_posterior_ge_tau", "wrong_with_posterior_ge_tau"}
DATA = {"labels_sha256", "profiles_sha256", "seconds_profiles", "seconds_simulate"}
MISSPEC = {"seeds", "sigma"}
EXPLORATORY = {"label", "misspecification", "results"}
NEW_PROBLEMS = {"n", "n_by_cause", "note", "policies"}
NEW_PROBLEM_POLICY = {"confident_stop_share", "exhausted_share", "mean_questions_asked"}
RUN = {"censored_value", "fixed_order", "free", "n_cases", "paired", "policies", "q_max"}
RUN_OPTIONAL = {"answers_changed_share", "label", "per_cause"}
POLICIES = {"eig", "fixed", "random"}
POLICY = {"ci95", "mean_questions_asked", "mean_questions_to_success", "n", "policy", "share"}
OUTCOMES = {"exhausted", "success", "wrong_stop"}
PAIRED = {"eig_minus_fixed", "eig_minus_random", "fixed_minus_random"}
DIFF = {"ci_high", "ci_low", "mean_diff", "n"}
PER_CAUSE = {"mean_questions_to_success", "n", "success", "wrong_stop"}
RESULT_NAME = re.compile(r"^(main|concentration_free|noise_0\.\d\d|misspec_sigma0\.\d+_seed\d)$")
EXPLORATORY_LABEL = "added after seeing the results (exploratory)"

# String values allowed outside hash keys and code lists.
FIXED_TEXT = {
    "tau_rule": {"smallest tau in grid with EIG wrong-stop rate <= 0.05 on dev"},
    "corpus": {"dx_corpus_v2"},
    "evaluation": {"step 8a smart questions"},
    "family": {"qa_eval_v1"},
    "family_manifest": {"eval_sets/diagnosis/sim/qa_eval_v1_family.json"},
    "network_file": {"configs/diagnosis/bayes/bn_dx_corpus_v2.json"},
    "method": {"percentile"},
    "policy": POLICIES,
    "outcomes": OUTCOMES,
    "label": {EXPLORATORY_LABEL},
    "metric": {
        "questions until the true cause is top-1 with posterior >= tau; wrong stops and "
        "exhausted cases censored at q_max + 1"
    },
    "note": {"stress test: the true cause has no state in the network, so any stop is wrong"},
}
HASH_KEYS = {
    "dev_profiles_sha256": HEX64,
    "train_profiles_sha256": HEX64,
    "questions_sha256": HEX64,
    "vocabulary_sha256": HEX64,
    "labels_sha256": HEX64,
    "profiles_sha256": HEX64,
    "family_sha256": HEX64,
    "network_fingerprint": HEX12,
}
VERSION_KEYS = {"questions_version", "vocabulary_version"}


def _strings(obj: Any, key: str = "") -> Iterator[tuple[str, str]]:
    """Every (nearest dict key, string) pair; list items inherit the list's key."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v, key)
    elif isinstance(obj, str):
        yield key, obj


def _check_strings(doc: dict[str, Any], codes: set[str]) -> None:
    for key, value in _strings(doc):
        if key in HASH_KEYS:
            assert HASH_KEYS[key].match(value), (key, value)
        elif key in VERSION_KEYS:
            assert SEMVER.match(value), (key, value)
        elif key in FIXED_TEXT:
            assert value in FIXED_TEXT[key], (key, value)
        else:
            assert value in codes, (key, value)


def _codes() -> set[str]:
    return set(load_taxonomy(TAXONOMY_PATH).codes) | set(load_vocabulary(VOCABULARY_PATH).codes)


def test_network_file_has_fixed_schema() -> None:
    doc = json.loads(NETWORK_FILE.read_text(encoding="utf-8"))
    assert set(doc) == NET_TOP
    assert set(doc["fitted_on"]) == FITTED_ON
    assert set(doc["network"]) == NETWORK
    assert set(doc["network"]["n_fit"]) == set(doc["network"]["causes"])
    assert set(doc["selection"]) == SELECTION
    assert all(set(r) == SMOOTHING_ROW for r in doc["selection"]["smoothing_table"])
    assert all(set(r) == TAU_ROW for r in doc["selection"]["tau_table"])
    assert isinstance(doc["tau_rule_met"], bool)
    _check_strings(doc, _codes())


def _check_run(run: dict[str, Any]) -> None:
    assert RUN <= set(run) <= RUN | RUN_OPTIONAL, sorted(run)
    assert set(run["policies"]) == POLICIES
    for p in run["policies"].values():
        assert set(p) == POLICY
        assert set(p["share"]) == OUTCOMES
    assert set(run["paired"]) == PAIRED
    assert all(set(d) == DIFF for d in run["paired"].values())
    if "per_cause" in run:
        assert set(run["per_cause"]) == POLICIES
        for by_cause in run["per_cause"].values():
            assert all(set(v) == PER_CAUSE for v in by_cause.values())


def test_evaluation_report_has_fixed_schema() -> None:
    doc = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    assert set(doc) == REPORT_TOP
    assert set(doc["bootstrap"]) == BOOTSTRAP
    assert set(doc["ceiling_all_symptoms"]) == CEILING
    assert set(doc["data"]) == DATA
    assert set(doc["misspecification"]) == MISSPEC
    assert set(doc["new_problems"]) == NEW_PROBLEMS
    assert set(doc["new_problems"]["policies"]) == POLICIES
    assert all(set(p) == NEW_PROBLEM_POLICY for p in doc["new_problems"]["policies"].values())
    assert set(doc["outcomes"]) == OUTCOMES
    assert "main" in doc["results"]
    for name, run in doc["results"].items():
        assert RESULT_NAME.match(name), name
        assert "label" not in run, name
        _check_run(run)
    # The exploratory run is kept apart from the pre-registered ones and labelled.
    exploratory = doc["exploratory"]
    assert set(exploratory) == EXPLORATORY
    assert exploratory["label"] == EXPLORATORY_LABEL
    assert set(exploratory["misspecification"]) == MISSPEC
    for name, run in exploratory["results"].items():
        assert RESULT_NAME.match(name), name
        assert run["label"] == EXPLORATORY_LABEL
        _check_run(run)
    _check_strings(doc, _codes())


def test_report_points_at_the_committed_network() -> None:
    net = json.loads(NETWORK_FILE.read_text(encoding="utf-8"))
    rep = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    assert rep["network_fingerprint"] == net["network_fingerprint"]
    assert rep["tau"] == net["tau"]
    family = json.loads((REPO_ROOT / rep["family_manifest"]).read_text(encoding="utf-8"))
    assert rep["family_sha256"] == family["family_sha256"]
