"""Question set for the smart-question policy (``configs/diagnosis/questions.yaml``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from iqs_diagnosis.symptoms.vocabulary import Vocabulary


class Question(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(min_length=1)
    kind: Literal["engineer", "data_check"]
    text_en: str = Field(min_length=1)


class QuestionSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    vocabulary_version: str = Field(min_length=1)
    free: tuple[str, ...]
    free_concentration: tuple[str, ...] = ()
    questions: tuple[Question, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> QuestionSet:
        codes = [q.code for q in self.questions]
        dup = sorted({c for c in codes if codes.count(c) > 1})
        if dup:
            raise ValueError(f"duplicate question codes: {dup}")
        both = sorted(set(self.free) & set(codes))
        if both:
            raise ValueError(f"free evidence cannot also be a question: {both}")
        extra = sorted(set(self.free_concentration) - set(codes))
        if extra:
            raise ValueError(f"free_concentration codes must be questions: {extra}")
        return self

    def check_against(self, vocabulary: Vocabulary) -> None:
        """Every vocabulary code is either free evidence or a question, and nothing else."""
        if vocabulary.version != self.vocabulary_version:
            raise ValueError(
                f"questions are for vocabulary {self.vocabulary_version}, got {vocabulary.version}"
            )
        listed = set(self.free) | {q.code for q in self.questions}
        missing = sorted(set(vocabulary.codes) - listed)
        unknown = sorted(listed - set(vocabulary.codes))
        if missing or unknown:
            raise ValueError(f"question set vs vocabulary: missing {missing}, unknown {unknown}")

    def free_codes(self, *, concentration_free: bool = False) -> tuple[str, ...]:
        return self.free + (self.free_concentration if concentration_free else ())

    def candidates(self, *, concentration_free: bool = False) -> tuple[str, ...]:
        """Askable codes in file order (the order breaks EIG ties)."""
        skip = set(self.free_concentration) if concentration_free else set()
        return tuple(q.code for q in self.questions if q.code not in skip)

    def get(self, code: str) -> Question:
        for q in self.questions:
            if q.code == code:
                return q
        raise KeyError(f"no question for {code!r}")


def load_questions(path: Path) -> QuestionSet:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return QuestionSet.model_validate(data)
