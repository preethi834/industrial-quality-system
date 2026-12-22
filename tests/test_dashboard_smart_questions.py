"""Step 8a smart-questions page: the novelty warning stays next to the Bayesian-network
ranking, answers go to the API, and unavailable features offer no action."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from iqs_dashboard import loop_client

PAGE = str(
    Path(__file__).resolve().parents[1]
    / "packages/dashboard/src/iqs_dashboard/pages/6_Smart_Questions.py"
)
WARNING = "No close past case: possible new problem. The ranking can be confidently wrong."


class StubClient:
    def __init__(self, *, novel: bool, status: str = "asking", smart: bool = True) -> None:
        self.answers: list[tuple[str, str, bool]] = []
        self.novel = novel
        self.status = status
        self.dcaps = {
            "service": "diagnosis",
            "features": {"cases": True, "smart_questions": smart},
            "status": {} if smart else {"smart_questions": "missing_artifact"},
            "reason": {} if smart else {"smart_questions": "no Bayesian network"},
        }

    def diagnosis_capabilities(self) -> dict[str, Any]:
        return self.dcaps

    def cases(self) -> list[dict[str, Any]]:
        return [
            {"case_id": "c1", "title": "Reject rate up", "phase": "awaiting_confirmation"},
            {"case_id": "c0", "title": "Not run", "phase": "not_started"},
        ]

    def next_question(self, case_id: str) -> dict[str, Any]:
        asking = self.status == "asking"
        return {
            "case_id": case_id,
            "status": self.status,
            "ranking": [
                {"cause_code": "MACHINE.TOOL_WEAR", "probability": 0.97 if not asking else 0.5},
                {"cause_code": "MATERIAL.BAD_BATCH", "probability": 0.03 if not asking else 0.5},
            ],
            "top_cause": "MACHINE.TOOL_WEAR",
            "top_probability": 0.97 if not asking else 0.5,
            "tau": 0.95,
            "n_asked": 0 if asking else 3,
            "n_open": 16 if asking else 13,
            "answers": [] if asking else [{"code": "vibration_rise", "answer": True}],
            "next_question": (
                {
                    "code": "vibration_rise",
                    "kind": "data_check",
                    "text_en": "Has the vibration risen on one machine?",
                    "eig_bits": 0.8,
                    "p_yes": 0.4,
                }
                if asking
                else None
            ),
            "scope_note": "separate from the conformal cause set",
            "novel": self.novel,
            "novelty_warning": WARNING if self.novel else None,
        }

    def answer(self, case_id: str, code: str, answer: bool) -> dict[str, Any]:
        self.answers.append((case_id, code, answer))
        return self.next_question(case_id)


def _run(monkeypatch: pytest.MonkeyPatch, stub: StubClient) -> AppTest:
    monkeypatch.setattr(loop_client, "get_loop_client", lambda: stub)
    at = AppTest.from_file(PAGE).run(timeout=60)
    assert not at.exception
    return at


@pytest.mark.parametrize("status", ["asking", "confident"])
def test_novelty_warning_is_shown_next_to_the_ranking(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    at = _run(monkeypatch, StubClient(novel=True, status=status))
    left = at.columns[0]
    assert [w.value for w in left.warning] == [WARNING]  # in the ranking column
    assert len(left.dataframe) == 1


def test_no_warning_for_a_known_problem_and_answers_are_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = StubClient(novel=False)
    at = _run(monkeypatch, stub)
    assert not at.warning
    assert [o for o in at.selectbox(key="sq_case").options] == [
        "Reject rate up · awaiting_confirmation"
    ]  # cases that were never run are not offered
    at.button(key="sq_no").click().run(timeout=60)
    assert stub.answers == [("c1", "vibration_rise", False)]


def test_confident_status_offers_no_question(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run(monkeypatch, StubClient(novel=False, status="confident"))
    assert len(at.button) == 0
    assert any("reached τ" in s.value for s in at.success)


def test_feature_off_shows_reason_and_no_action(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run(monkeypatch, StubClient(novel=False, smart=False))
    assert any("smart_questions: missing artifact" in i.value for i in at.info)
    assert len(at.button) == 0 and len(at.selectbox) == 0


def test_client_paths_and_body() -> None:
    import json

    import httpx

    seen: list[tuple[str, str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        seen.append((req.method, req.url.path, body))
        return httpx.Response(200, json=[] if req.url.path == "/v1/cases" else {})

    d = httpx.Client(base_url="http://diagnosis", transport=httpx.MockTransport(handler))
    c = loop_client.QualityLoopClient(d, d, "k")
    c.cases()
    c.next_question("c1")
    c.answer("c1", "vibration_rise", True)
    assert seen == [
        ("GET", "/v1/cases", None),
        ("GET", "/v1/cases/c1/next-question", None),
        ("POST", "/v1/cases/c1/answers", {"code": "vibration_rise", "answer": True}),
    ]
