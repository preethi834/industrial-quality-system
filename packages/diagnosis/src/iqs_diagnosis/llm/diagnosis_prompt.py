"""Prompt and output schema of the small diagnosis model (step 8f).

Training, evaluation and any later serving use this one prompt. It holds what the agent may
see: the case text, the observed symptoms and the descriptive features. The answer is JSON
with the cause first, so the causes can be ranked by the probability of that field, and the
three 8D sections the agent drafts. The sections that need people stay pending.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from iqs_common.taxonomy import Taxonomy
from iqs_diagnosis.domain.case import DiagnosisCase, SymptomProfile
from iqs_diagnosis.reporting.eight_d import AGENT_SECTIONS, SECTION_KEYS

PROMPT_VERSION: Final = "diagnosis-prompt-v1"
# The answer starts with this text; what follows is the cause code and a closing quote.
ANSWER_PREFIX: Final = '{"cause_code": "'
PENDING: Final = tuple(k for k in SECTION_KEYS if k not in AGENT_SECTIONS)

SYSTEM: Final = (
    "You diagnose quality problems on a production line. Answer with one JSON object with the "
    "keys cause_code, secondary_causes, report (D0, D2, D4) and pending. Use only the listed "
    "cause codes and only facts from the case. A cause is a candidate until an engineer "
    "confirms it."
)


class DiagnosisDraft(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cause_code: str
    secondary_causes: tuple[str, ...]
    report: dict[str, str]
    pending: tuple[str, ...]

    def to_json(self) -> str:
        text = json.dumps(self.model_dump(mode="json"), ensure_ascii=False)
        assert text.startswith(ANSWER_PREFIX)
        return text


def user_prompt(
    case: DiagnosisCase,
    profile: SymptomProfile,
    taxonomy: Taxonomy,
    symptom_names: Mapping[str, str],
) -> str:
    causes = "\n".join(f"- {c}: {taxonomy.get(c).name_en}" for c in taxonomy.leaf_codes)
    symptoms = []
    for s in profile.symptoms:
        where = s.evidence.get("where")
        symptoms.append(
            f"- {symptom_names.get(s.code, s.code)}" + (f" (at {where})" if where else "")
        )
    # Two decimals: enough for the task, and stable across CPUs and library builds.
    features = "\n".join(f"- {k}: {v + 0.0:.2f}" for k, v in sorted(profile.features.items()))
    features = features.replace(": -0.00", ": 0.00")
    return (
        f"Case: {case.title}\n{case.description}\n\n"
        "Observed symptoms:\n" + "\n".join(symptoms) + "\n\n"
        f"Measurements (reference period vs alarm window):\n{features}\n\n"
        f"Cause codes:\n{causes}"
    )


def messages(user: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_answer(text: str, cause_codes: tuple[str, ...]) -> DiagnosisDraft | None:
    """The validated answer, or None: wrong JSON, unknown codes, missing or extra sections."""
    try:
        draft = DiagnosisDraft.model_validate_json(text.strip())
    except ValidationError:
        return None
    codes = (draft.cause_code, *draft.secondary_causes)
    if any(c not in cause_codes for c in codes) or len(set(codes)) != len(codes):
        return None
    if set(draft.report) != set(AGENT_SECTIONS) or draft.pending != PENDING:
        return None
    return draft if all(v.strip() for v in draft.report.values()) else None
