"""Case endpoints (mounted under /v1 behind the API key).

``POST /cases/{id}/run`` runs synchronously up to the engineer's confirmation: without an
LLM a run takes well under a second (measured in step 3d). When LLM nodes arrive (3e)
it becomes ``202 Accepted`` + job ID as in blueprint §2.3.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from iqs_diagnosis.agent.graph import DiagnosisAgent
from iqs_diagnosis.bayes.session import QuestionError
from iqs_diagnosis.feedback.update import FeedbackService
from iqs_diagnosis.ingestion.simulator import load_case
from iqs_diagnosis.persistence.repository import CaseRepository, CaseStatus

RUN_ID = re.compile(r"^run-[0-9a-f]{12}$")


@dataclass
class CaseService:
    agent: DiagnosisAgent
    repository: CaseRepository
    runs_root: Path | None
    cause_codes: frozenset[str]
    feedback: FeedbackService | None = None  # step 7


class RegisterCase(BaseModel):
    run_id: str = Field(description="Simulator run directory name (run-<12 hex>) under runs_root")


class ConfirmCause(BaseModel):
    cause_code: str | None = Field(description="Taxonomy code, or null if no listed cause fits")
    engineer: str = Field(min_length=1, max_length=128)
    defect_class_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.:/-]+$",
        description="Vision cases only: name for the new defect class (default <category>:<cause>)",
    )


class AnswerQuestion(BaseModel):
    code: str = Field(min_length=1, max_length=64, description="Symptom code of the question")
    answer: bool = Field(description="True: the symptom is present")


NOVELTY_WARNING = (
    "No close past case: possible new problem. The Bayesian-network ranking only knows "
    "the causes it was fitted on and can be confidently wrong for a new problem."
)


def _questions_view(case_id: str, state: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
    """The session plus the case's novelty flag, which must be shown next to the ranking."""
    novel = bool(state["novel"])
    return {
        "case_id": case_id,
        **{k: v for k, v in session.items() if k not in ("free", "prior_counts")},
        "free_evidence": session["free"],
        "prior_counts": session["prior_counts"],
        "novel": novel,
        "novelty_warning": NOVELTY_WARNING if novel else None,
    }


def _ranking(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "top3": [{"cause_code": c, "probability": p} for c, p in state["top3"]],
        "novel": state["novel"],
        "max_similarity": state["max_similarity"],
    }


def build_cases_router(service: CaseService) -> APIRouter:
    router = APIRouter(prefix="/cases", tags=["cases"])

    def _require(case_id: str) -> None:
        if service.repository.get(case_id) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"case {case_id} not found")

    def _require_run(case_id: str) -> dict[str, Any]:
        _require(case_id)
        if service.agent.phase(case_id) == "not_started":
            raise HTTPException(status.HTTP_409_CONFLICT, "case has not been run yet")
        return service.agent.state(case_id)

    @router.post("", status_code=status.HTTP_201_CREATED)
    def register(body: RegisterCase) -> dict[str, Any]:
        if service.runs_root is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "runs_root not configured")
        if not RUN_ID.match(body.run_id):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid run_id")
        case = load_case(service.runs_root / body.run_id)
        if case is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no case for this run (no alarm)")
        service.repository.add(case)
        return {"case_id": case.case_id, "title": case.title, "status": "registered"}

    @router.get("")
    def list_cases(
        source: str | None = None,
        case_status: Annotated[CaseStatus | None, Query(alias="status")] = None,
        cluster_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Cases, optionally filtered (step 7: ``?source=vision`` for cluster cases)."""
        return [
            _summary(case, st)
            for case, st in service.repository.list_cases(source, case_status, cluster_id)
        ]

    def _summary(case: Any, st: CaseStatus | None) -> dict[str, Any]:
        return {
            "case_id": case.case_id,
            "source": case.source,
            "status": None if st is None else st.value,
            "title": case.title,
            "source_cluster_id": case.source_cluster_id,
            "linkage": case.linkage,
            "phase": service.agent.phase(case.case_id),
        }

    @router.get("/{case_id}")
    def get_case(case_id: str) -> dict[str, Any]:
        _require(case_id)
        case = service.repository.get(case_id)
        assert case is not None
        return {
            **_summary(case, service.repository.status(case_id)),
            "description": case.description,
        }

    @router.post("/{case_id}/run")
    async def run(case_id: str) -> dict[str, Any]:
        _require(case_id)
        if service.agent.phase(case_id) != "not_started":
            raise HTTPException(status.HTTP_409_CONFLICT, "case has already been run")
        case = service.repository.get(case_id)
        assert case is not None
        state = await service.agent.run(case)
        return {
            "case_id": case_id,
            "phase": service.agent.phase(case_id),
            **_ranking(state),
            "ticket_id": (state.get("ticket") or {}).get("ticket_id"),
            "data_supported_cause": (state.get("scientist") or {}).get("data_supported_cause"),
            "report_completeness": state["completeness"]["score"],
        }

    @router.get("/{case_id}/cause-set")
    def cause_set(case_id: str) -> dict[str, Any]:
        state = _require_run(case_id)
        cs = state.get("cause_set")
        if cs is None:  # no calibration run configured
            return {"case_id": case_id, "kind": "top3", **_ranking(state)}
        return {"case_id": case_id, "kind": "conformal", **cs, **_ranking(state)}

    @router.get("/{case_id}/hypotheses")
    def hypotheses(case_id: str) -> dict[str, Any]:
        """Scientist results: per hypothesis the SQL, test, p-values, verdict and figure."""
        state = _require_run(case_id)
        sci = state.get("scientist")
        if sci is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no hypothesis tests for this case")
        out: dict[str, Any] = sci
        return out

    def _require_session(case_id: str) -> dict[str, Any]:
        if service.agent.smart_questions is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "smart questions are not configured")
        state = _require_run(case_id)
        if state.get("questions") is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no question session for this case")
        return state

    @router.get("/{case_id}/next-question")
    def next_question(case_id: str) -> dict[str, Any]:
        """Step 8a: the BN ranking, its status and the open question with the highest EIG
        (``next_question`` is null once the top cause reaches tau or nothing is left)."""
        state = _require_session(case_id)
        return _questions_view(case_id, state, state["questions"])

    @router.post("/{case_id}/answers")
    def answer(case_id: str, body: AnswerQuestion) -> dict[str, Any]:
        """Record the engineer's answer (only while the case waits for confirmation)."""
        state = _require_session(case_id)
        try:
            session = service.agent.answer_question(case_id, body.code, body.answer)
        except QuestionError as exc:
            code = (
                status.HTTP_409_CONFLICT
                if "already been answered" in str(exc)
                else status.HTTP_422_UNPROCESSABLE_CONTENT
            )
            raise HTTPException(code, str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
        return _questions_view(case_id, state, session)

    @router.get("/{case_id}/report-8d")
    def report_8d(case_id: str, lang: str = "en") -> dict[str, Any]:
        state = _require_run(case_id)
        if lang != "en":
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "only lang=en exists before step 3e"
            )
        report: dict[str, Any] = state["report_8d"]
        return report

    @router.post("/{case_id}/confirm")
    async def confirm(case_id: str, body: ConfirmCause) -> dict[str, Any]:
        _require(case_id)
        if service.agent.phase(case_id) != "awaiting_confirmation":
            raise HTTPException(status.HTTP_409_CONFLICT, "case is not waiting for confirmation")
        if body.cause_code is not None and body.cause_code not in service.cause_codes:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "unknown cause code")
        case = service.repository.get(case_id)
        assert case is not None
        if body.defect_class_name is not None and case.source_cluster_id is None:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "defect_class_name is only for vision-originated cases",
            )
        state = await service.agent.confirm(
            case_id, body.cause_code, body.engineer, body.defect_class_name
        )
        return {
            "case_id": case_id,
            "phase": service.agent.phase(case_id),
            "confirmation": state["confirmation"],
            "ticket": state.get("ticket"),
            "feedback": state.get("feedback"),
        }

    return router


def build_feedback_router(feedback: FeedbackService) -> APIRouter:
    """Read-only view of what confirmations have changed (step 7)."""
    router = APIRouter(prefix="/feedback", tags=["feedback"])

    @router.get("/counts")
    def counts() -> dict[str, Any]:
        return {
            "note": (
                "Dirichlet counts per (context, cause), prior alpha_0 = 1 per cell implicit. "
                "Recorded only: the scorer does not use them before step 8a."
            ),
            "counts": [
                {"context": ctx, "cause_code": cause, "count": n}
                for ctx, cause, n in feedback.store.counts()
            ],
        }

    @router.get("/candidates")
    def candidates() -> dict[str, Any]:
        return {
            "note": (
                "Candidate pool for the NEXT versioned calibration set; the active "
                "calibration run is frozen and never changed by a confirmation."
            ),
            "candidates": feedback.store.candidates(),
        }

    return router
