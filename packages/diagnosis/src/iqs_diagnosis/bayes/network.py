"""Cause-symptom Bayesian network for question selection (step 8a).

Structure: one cause node with one state per known cause, and one binary child per
symptom code (naive-Bayes structure: symptoms are conditionally independent given the
cause). With 8-10 causes and about 20 symptoms, exact inference is a product of
per-symptom likelihoods, computed here in log space with NumPy; ``to_pgmpy`` builds the
same network in pgmpy so a test can check the two agree.

Parameters::

    P(S_j = 1 | C = c) = (n_cj + a) / (n_c + 2a)          Beta(a, a) smoothing
    P(C = c)           = (k_c + alpha_0) / (K + alpha_0 * |C|)   Dirichlet prior

``n_cj`` counts fit cases of cause c that show symptom j; ``k_c`` are confirmed-case
counts (``diagnosis.cause_counts``, step 7), uniform when none are given.

The network only knows causes it was fitted on. A case of any other cause (a new
problem) has no state here; the question policy then simply never reaches the stopping
threshold on the true cause, which the evaluation reports separately.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FORMAT_VERSION = 1

Evidence = Mapping[str, bool]
"""Answered questions: symptom code -> present (True) or absent (False)."""


@dataclass(frozen=True)
class CauseSymptomNetwork:
    causes: tuple[str, ...]
    symptoms: tuple[str, ...]
    prior: NDArray[np.float64]  # (C,), sums to 1
    p_present: NDArray[np.float64]  # (C, S), P(S_j = 1 | C = c), strictly inside (0, 1)
    smoothing: float
    n_fit: Mapping[str, int]  # fit cases per cause

    def __post_init__(self) -> None:
        c, s = len(self.causes), len(self.symptoms)
        if c < 2 or s < 1:
            raise ValueError("need at least two causes and one symptom")
        if len(set(self.causes)) != c or len(set(self.symptoms)) != s:
            raise ValueError("cause and symptom codes must be unique")
        if self.prior.shape != (c,) or self.p_present.shape != (c, s):
            raise ValueError("prior must be (C,) and p_present (C, S)")
        if np.any(self.prior <= 0) or not np.isclose(self.prior.sum(), 1.0):
            raise ValueError("prior must be positive and sum to 1")
        if np.any(self.p_present <= 0) or np.any(self.p_present >= 1):
            raise ValueError("p_present must lie strictly between 0 and 1")

    # -- inference -----------------------------------------------------------------

    def _index(self, symptom: str) -> int:
        try:
            return self.symptoms.index(symptom)
        except ValueError:
            raise KeyError(f"unknown symptom {symptom!r}") from None

    def log_likelihood(self, evidence: Evidence) -> NDArray[np.float64]:
        """log P(evidence | C = c) for every cause, shape (C,)."""
        out = np.zeros(len(self.causes))
        for code, present in evidence.items():
            p = self.p_present[:, self._index(code)]
            out += np.log(p if present else 1.0 - p)
        return out

    def posterior(self, evidence: Evidence) -> NDArray[np.float64]:
        """P(C | evidence), shape (C,), in ``causes`` order."""
        log_post = np.log(self.prior) + self.log_likelihood(evidence)
        log_post -= log_post.max()
        post = np.exp(log_post)
        return np.asarray(post / post.sum(), dtype=np.float64)

    def posterior_dict(self, evidence: Evidence) -> dict[str, float]:
        return dict(zip(self.causes, (float(p) for p in self.posterior(evidence)), strict=True))

    def with_prior_counts(
        self, counts: Mapping[str, int], alpha0: float = 1.0
    ) -> CauseSymptomNetwork:
        """Same likelihoods, prior = Dirichlet(alpha0) posterior mean given ``counts``.

        Counts for causes the network does not know are ignored (they have no state).
        """
        if alpha0 <= 0:
            raise ValueError("alpha0 must be > 0")
        if any(v < 0 for v in counts.values()):
            raise ValueError("counts must be >= 0")
        k = np.array([float(counts.get(c, 0)) for c in self.causes])
        prior = (k + alpha0) / (k.sum() + alpha0 * len(self.causes))
        return CauseSymptomNetwork(
            self.causes, self.symptoms, prior, self.p_present, self.smoothing, self.n_fit
        )

    # -- persistence ---------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {
            "format_version": FORMAT_VERSION,
            "causes": list(self.causes),
            "symptoms": list(self.symptoms),
            "prior": [float(x) for x in self.prior],
            "p_present": [[float(x) for x in row] for row in self.p_present],
            "smoothing": self.smoothing,
            "n_fit": dict(self.n_fit),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> CauseSymptomNetwork:
        if data.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported network format {data.get('format_version')!r}")
        return cls(
            causes=tuple(data["causes"]),
            symptoms=tuple(data["symptoms"]),
            prior=np.asarray(data["prior"], dtype=np.float64),
            p_present=np.asarray(data["p_present"], dtype=np.float64),
            smoothing=float(data["smoothing"]),
            n_fit={str(k): int(v) for k, v in data["n_fit"].items()},
        )

    def fingerprint(self) -> str:
        """Short SHA-256 of the canonical JSON (stored with every evaluation)."""
        blob = json.dumps(self.to_json(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:12]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2, sort_keys=True) + "\n", "utf-8")

    @classmethod
    def load(cls, path: Path) -> CauseSymptomNetwork:
        return cls.from_json(json.loads(path.read_text("utf-8")))

    # -- cross-check ---------------------------------------------------------------

    def to_pgmpy(self) -> Any:
        """The same network as a pgmpy ``DiscreteBayesianNetwork`` (tests only)."""
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.models import DiscreteBayesianNetwork

        model = DiscreteBayesianNetwork([("cause", s) for s in self.symptoms])
        cpds = [
            TabularCPD(
                "cause",
                len(self.causes),
                [[float(p)] for p in self.prior],
                state_names={"cause": list(self.causes)},
            )
        ]
        for j, s in enumerate(self.symptoms):
            p1 = self.p_present[:, j]
            cpds.append(
                TabularCPD(
                    s,
                    2,
                    [list(1.0 - p1), list(p1)],
                    evidence=["cause"],
                    evidence_card=[len(self.causes)],
                    state_names={s: [0, 1], "cause": list(self.causes)},
                )
            )
        model.add_cpds(*cpds)
        model.check_model()
        return model


def fit_network(
    symptom_sets: Sequence[set[str] | frozenset[str]],
    labels: Sequence[str],
    symptoms: Sequence[str],
    *,
    causes: Sequence[str] | None = None,
    smoothing: float = 1.0,
) -> CauseSymptomNetwork:
    """Fit P(S | C) from labelled cases; the prior is uniform (see ``with_prior_counts``).

    ``symptom_sets[i]`` holds the symptom codes present in case i, ``labels[i]`` its
    cause. Codes outside ``symptoms`` are ignored. ``causes`` defaults to the sorted
    distinct labels; every listed cause needs at least one fit case.
    """
    if len(symptom_sets) != len(labels):
        raise ValueError("symptom_sets and labels must have the same length")
    if smoothing <= 0:
        raise ValueError("smoothing must be > 0")
    cause_list = tuple(sorted(set(labels))) if causes is None else tuple(causes)
    symptom_list = tuple(symptoms)
    c_idx = {c: i for i, c in enumerate(cause_list)}
    s_idx = {s: j for j, s in enumerate(symptom_list)}
    unknown = sorted(set(labels) - set(cause_list))
    if unknown:
        raise ValueError(f"labels not in the cause list: {unknown}")

    n_c = np.zeros(len(cause_list))
    n_cs = np.zeros((len(cause_list), len(symptom_list)))
    for present, label in zip(symptom_sets, labels, strict=True):
        i = c_idx[label]
        n_c[i] += 1
        for code in present:
            j = s_idx.get(code)
            if j is not None:
                n_cs[i, j] += 1
    empty = [c for c, n in zip(cause_list, n_c, strict=True) if n == 0]
    if empty:
        raise ValueError(f"causes without fit cases: {empty}")

    p_present = (n_cs + smoothing) / (n_c[:, None] + 2.0 * smoothing)
    prior = np.full(len(cause_list), 1.0 / len(cause_list))
    return CauseSymptomNetwork(
        causes=cause_list,
        symptoms=symptom_list,
        prior=prior,
        p_present=p_present,
        smoothing=smoothing,
        n_fit={c: int(n) for c, n in zip(cause_list, n_c, strict=True)},
    )
