"""Simulated engineer for the smart-question evaluation (step 8a).

The answer to "is symptom S present?" comes from the case's **observed** feature vector
(the ``SymptomProfile`` built from ``observed/`` only) through the symptom rules of
``configs/diagnosis/symptoms.yaml``. Nothing here reads ground truth.

This is circular by construction: the network is fitted on symptom codes made by the
same rules, so with exact rules and no noise the answers follow the fitted model's
own coding. Two departures test how much the result depends on that:

- ``noise``: each answer is flipped with probability epsilon (a careless answer);
- ``perturb_vocabulary``: every rule threshold is moved by a random factor, so the
  "engineer" judges a symptom differently from the rules the network was fitted on
  (misspecification).

Answers are drawn once per case as a full table, so every policy evaluated on a case
sees the same answers (paired comparison).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Collection, Mapping

import numpy as np

from iqs_diagnosis.symptoms.vocabulary import Vocabulary


def case_rng(seed: int, case_id: str) -> np.random.Generator:
    """Deterministic generator per (seed, case), independent of evaluation order."""
    digest = int(hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:16], 16)
    return np.random.default_rng([seed, digest])


def answer_table(
    vocabulary: Vocabulary,
    features: Mapping[str, float],
    case_codes: Collection[str],
    *,
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, bool]:
    """Answer for every vocabulary code: rule outcome, flipped with probability ``noise``.

    ``case_codes`` are the case-level symptoms (source ``case``) the case reports.
    """
    if not 0.0 <= noise < 0.5:
        raise ValueError("noise must be in [0, 0.5)")
    if noise > 0 and rng is None:
        raise ValueError("noise needs an rng")
    out: dict[str, bool] = {}
    for s in vocabulary.symptoms:
        truth = s.code in case_codes if s.source == "case" else s.holds(features)
        if noise > 0 and rng is not None and rng.random() < noise:
            truth = not truth
        out[s.code] = truth
    return out


def perturb_vocabulary(vocabulary: Vocabulary, sigma: float, seed: int) -> Vocabulary:
    """Every rule threshold t becomes t * exp(sigma * z), z ~ N(0, 1), one z per condition.

    A zero threshold is moved additively by ``sigma * z`` instead. ``sigma = 0`` returns
    an equal vocabulary.
    """
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    rng = np.random.default_rng(seed)
    data = vocabulary.model_dump(mode="python")
    for sym in data["symptoms"]:
        new_all = []
        for name, op, value in sym["all"]:
            z = float(rng.standard_normal())
            moved = value * math.exp(sigma * z) if value != 0 else sigma * z
            new_all.append((name, op, moved))
        sym["all"] = tuple(new_all)
    return Vocabulary.model_validate(data)
