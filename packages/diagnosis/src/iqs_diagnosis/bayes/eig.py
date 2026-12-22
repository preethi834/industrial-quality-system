"""Expected information gain of a yes/no question about one symptom (step 8a).

For the cause C, the evidence e gathered so far and an unanswered symptom S::

    EIG(S | e) = H(C | e) - sum_a P(S = a | e) * H(C | e, S = a)
               = I(C; S | e)  >= 0

Entropies are in bits. The greedy policy asks the question with the largest EIG; ties
are broken by the order of the candidate list, so the choice is deterministic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from iqs_diagnosis.bayes.network import CauseSymptomNetwork, Evidence


def entropy_bits(p: NDArray[np.float64]) -> float:
    """Shannon entropy of a probability vector, in bits (0 log 0 = 0)."""
    q = p[p > 0]
    return float(-(q * np.log2(q)).sum())


@dataclass(frozen=True)
class QuestionScore:
    symptom: str
    eig_bits: float
    p_yes: float  # P(S = 1 | e)


def score_question(network: CauseSymptomNetwork, evidence: Evidence, symptom: str) -> QuestionScore:
    if symptom in evidence:
        raise ValueError(f"{symptom!r} is already answered")
    post = network.posterior(evidence)
    lik_yes = network.p_present[:, network.symptoms.index(symptom)]
    joint_yes = post * lik_yes
    p_yes = float(joint_yes.sum())
    p_no = 1.0 - p_yes
    post_yes = joint_yes / p_yes
    post_no = post * (1.0 - lik_yes) / p_no
    expected = p_yes * entropy_bits(post_yes) + p_no * entropy_bits(post_no)
    # Clip float noise: EIG is a mutual information and cannot be negative.
    eig = max(0.0, entropy_bits(post) - expected)
    return QuestionScore(symptom=symptom, eig_bits=eig, p_yes=p_yes)


def rank_questions(
    network: CauseSymptomNetwork, evidence: Evidence, candidates: Sequence[str]
) -> list[QuestionScore]:
    """Unanswered candidates by decreasing EIG; ties keep the candidate order."""
    open_ = [s for s in candidates if s not in evidence]
    scores = [score_question(network, evidence, s) for s in open_]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i].eig_bits, i))
    return [scores[i] for i in order]


def mutual_information(network: CauseSymptomNetwork, symptom: str) -> float:
    """I(C; S) under the network prior: EIG of ``symptom`` with no evidence."""
    return score_question(network, {}, symptom).eig_bits
