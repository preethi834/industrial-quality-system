"""Smart questions for one live case (step 8a): state in, state out, JSON only.

The agent starts a session from the case's free evidence (the alarm and the reject
reason, ``configs/diagnosis/questions.yaml``); every other symptom is a question. The
engineer's answers are added one at a time and the next question is the open one with
the highest expected information gain. The session suggests no further question once the
most probable cause reaches ``tau`` (the value chosen on dev, stored with the network),
the same stopping rule as the evaluation (``scripts/evaluate_questions.py``).

What it is and is not (ADR-017):

- a **separate ranking** from the Bayesian network; the conformal cause set and the
  retrieval top 3 are unchanged;
- it knows only the causes it was fitted on (simulator corpus ``dx_corpus_v2``). A new
  problem has no state in it, and on ``qa_eval_v1`` about a third of new-problem cases
  ended with a confident stop on a wrong known cause. The novelty flag of the case must
  therefore be shown next to this ranking.

The prior uses the confirmed-case counts (``diagnosis.cause_counts``, step 7):
``Dirichlet(1)`` plus the counts of the case's count context, so with no confirmations
it is the uniform prior the network was evaluated with.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from iqs_diagnosis.bayes.eig import rank_questions
from iqs_diagnosis.bayes.network import CauseSymptomNetwork
from iqs_diagnosis.bayes.questions import QuestionSet, load_questions
from iqs_diagnosis.symptoms.vocabulary import Vocabulary

Status = Literal["asking", "confident", "exhausted"]

SCOPE_NOTE = (
    "Bayesian-network ranking over the {n} causes it was fitted on (simulator corpus); "
    "separate from the conformal cause set. Causes outside these and new problems are "
    "not covered: a confident ranking can still be wrong for a new problem."
)


class QuestionError(ValueError):
    """The answer does not fit the session (unknown, free or already answered code)."""


@dataclass(frozen=True)
class SmartQuestions:
    network: CauseSymptomNetwork
    questions: QuestionSet
    tau: float
    network_file: str

    @classmethod
    def load(
        cls, network_path: Path, questions_path: Path, vocabulary: Vocabulary
    ) -> SmartQuestions:
        """Load the fitted network file (``scripts/fit_bayes_network.py``) and the questions."""
        doc = json.loads(network_path.read_text(encoding="utf-8"))
        network = CauseSymptomNetwork.from_json(doc["network"])
        if network.fingerprint() != doc["network_fingerprint"]:
            raise ValueError(f"{network_path}: network fingerprint mismatch")
        questions = load_questions(questions_path)
        questions.check_against(vocabulary)
        if set(network.symptoms) != set(vocabulary.codes):
            raise ValueError(f"{network_path}: network symptoms differ from the vocabulary")
        tau = float(doc["tau"])
        if not 0.0 < tau <= 1.0:
            raise ValueError(f"{network_path}: tau must be in (0, 1]")
        return cls(network, questions, tau, network_path.name)

    # -- session -----------------------------------------------------------------------

    def start(
        self, present_codes: tuple[str, ...], prior_counts: Mapping[str, int] | None = None
    ) -> dict[str, Any]:
        """Session from the case's free evidence: a free code is present iff extracted."""
        counts = (
            {c: int(prior_counts.get(c, 0)) for c in self.network.causes} if prior_counts else {}
        )
        free = {code: code in present_codes for code in self.questions.free_codes()}
        return self._view({"prior_counts": counts, "free": free, "answers": []})

    def answer(self, state: Mapping[str, Any], code: str, present: bool) -> dict[str, Any]:
        if code in state["free"]:
            raise QuestionError(f"{code} is free evidence, not a question")
        if code not in self.questions.candidates():
            raise QuestionError(f"no question for {code!r}")
        if any(a["code"] == code for a in state["answers"]):
            raise QuestionError(f"{code} has already been answered")
        answers = [*state["answers"], {"code": code, "answer": bool(present)}]
        return self._view({**_core(state), "answers": answers})

    # -- view --------------------------------------------------------------------------

    def _network_for(self, counts: Mapping[str, int]) -> CauseSymptomNetwork:
        return self.network.with_prior_counts(counts) if counts else self.network

    def _view(self, core: dict[str, Any]) -> dict[str, Any]:
        net = self._network_for(core["prior_counts"])
        evidence = {**core["free"], **{a["code"]: a["answer"] for a in core["answers"]}}
        post = net.posterior_dict(evidence)
        ranking = sorted(post.items(), key=lambda kv: (-kv[1], net.causes.index(kv[0])))
        top_cause, top_p = ranking[0]
        open_q = [c for c in self.questions.candidates() if c not in evidence]
        status: Status = "confident" if top_p >= self.tau else "asking" if open_q else "exhausted"
        next_q: dict[str, Any] | None = None
        if status == "asking":
            best = rank_questions(net, evidence, open_q)[0]
            q = self.questions.get(best.symptom)
            next_q = {
                "code": q.code,
                "kind": q.kind,
                "text_en": q.text_en,
                "eig_bits": best.eig_bits,
                "p_yes": best.p_yes,
            }
        return {
            **core,
            "status": status,
            "ranking": [{"cause_code": c, "probability": p} for c, p in ranking],
            "top_cause": top_cause,
            "top_probability": top_p,
            "tau": self.tau,
            "n_asked": len(core["answers"]),
            "n_open": len(open_q),
            "next_question": next_q,
            "network_file": self.network_file,
            "network_fingerprint": self.network.fingerprint(),
            "scope_note": SCOPE_NOTE.format(n=len(net.causes)),
        }


def _core(state: Mapping[str, Any]) -> dict[str, Any]:
    return {k: state[k] for k in ("prior_counts", "free", "answers")}
