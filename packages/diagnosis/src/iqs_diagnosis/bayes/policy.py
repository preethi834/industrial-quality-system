"""Question policies and the ask-until-confident loop (step 8a).

An episode starts from the free evidence, then repeatedly lets a policy pick one
unanswered candidate question, records the answer and recomputes the posterior. It
stops as soon as the most probable cause reaches ``tau`` (the agent believes it has
the answer) or when no question is left. The loop knows nothing about the true cause;
whether a stop was right is judged by the evaluation.

Policies:

- ``EigPolicy``: greedy expected information gain (``bayes.eig``);
- ``FixedOrderPolicy``: one global order for every case, by default by decreasing
  mutual information I(C; S) under the network prior (a strong, non-adaptive baseline);
- ``RandomPolicy``: a uniformly random unanswered question.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from iqs_diagnosis.bayes.eig import mutual_information, rank_questions
from iqs_diagnosis.bayes.network import CauseSymptomNetwork, Evidence


class QuestionPolicy(Protocol):
    @property
    def name(self) -> str: ...

    def choose(
        self, network: CauseSymptomNetwork, evidence: Evidence, open_questions: Sequence[str]
    ) -> str: ...


@dataclass(frozen=True)
class EigPolicy:
    name: str = "eig"

    def choose(
        self, network: CauseSymptomNetwork, evidence: Evidence, open_questions: Sequence[str]
    ) -> str:
        return rank_questions(network, evidence, open_questions)[0].symptom


@dataclass(frozen=True)
class FixedOrderPolicy:
    order: tuple[str, ...]
    name: str = "fixed"

    def choose(
        self, network: CauseSymptomNetwork, evidence: Evidence, open_questions: Sequence[str]
    ) -> str:
        open_set = set(open_questions)
        for code in self.order:
            if code in open_set:
                return code
        raise ValueError("no open question is in the fixed order")


def mutual_information_order(
    network: CauseSymptomNetwork, candidates: Sequence[str]
) -> tuple[str, ...]:
    """Candidates by decreasing I(C; S) under the network prior; ties keep file order."""
    mi = [mutual_information(network, c) for c in candidates]
    order = sorted(range(len(candidates)), key=lambda i: (-mi[i], i))
    return tuple(candidates[i] for i in order)


@dataclass
class RandomPolicy:
    rng: np.random.Generator
    name: str = "random"

    def choose(
        self, network: CauseSymptomNetwork, evidence: Evidence, open_questions: Sequence[str]
    ) -> str:
        return open_questions[int(self.rng.integers(len(open_questions)))]


@dataclass(frozen=True)
class Step:
    question: str
    answer: bool
    top_cause: str
    top_probability: float


@dataclass(frozen=True)
class Episode:
    stopped: bool  # True: the top cause reached tau; False: questions ran out
    n_questions: int
    top_cause: str
    top_probability: float
    posterior: Mapping[str, float]
    steps: tuple[Step, ...] = field(default=())


def _top(network: CauseSymptomNetwork, evidence: Evidence) -> tuple[str, float, np.ndarray]:
    post = network.posterior(evidence)
    i = int(np.argmax(post))  # first maximum: ties go to the earlier cause code
    return network.causes[i], float(post[i]), post


def run_episode(
    network: CauseSymptomNetwork,
    answers: Mapping[str, bool],
    *,
    free: Sequence[str],
    candidates: Sequence[str],
    policy: QuestionPolicy,
    tau: float,
    max_questions: int | None = None,
) -> Episode:
    """Ask until the top cause reaches ``tau`` or no question (or budget) is left.

    ``answers`` must answer every free code and every candidate; the policy only ever
    sees the answers to questions it asked.
    """
    if not 0.0 < tau <= 1.0:
        raise ValueError("tau must be in (0, 1]")
    overlap = sorted(set(free) & set(candidates))
    if overlap:
        raise ValueError(f"free evidence cannot be asked: {overlap}")
    missing = sorted((set(free) | set(candidates)) - set(answers))
    if missing:
        raise ValueError(f"answers missing for {missing}")
    budget = len(candidates) if max_questions is None else max_questions
    evidence: dict[str, bool] = {c: answers[c] for c in free}
    open_questions = list(candidates)
    steps: list[Step] = []
    cause, p, post = _top(network, evidence)
    while p < tau and open_questions and len(steps) < budget:
        q = policy.choose(network, evidence, open_questions)
        open_questions.remove(q)
        evidence[q] = answers[q]
        cause, p, post = _top(network, evidence)
        steps.append(Step(question=q, answer=answers[q], top_cause=cause, top_probability=p))
    return Episode(
        stopped=p >= tau,
        n_questions=len(steps),
        top_cause=cause,
        top_probability=p,
        posterior=dict(zip(network.causes, (float(x) for x in post), strict=True)),
        steps=tuple(steps),
    )
