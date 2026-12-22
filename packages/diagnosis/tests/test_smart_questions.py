"""Step 8a smart questions in the service: session, agent node, API, settings."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from iqs_common.taxonomy import load_taxonomy
from iqs_diagnosis.api.cases import CaseService
from iqs_diagnosis.api.main import create_app
from iqs_diagnosis.bayes.session import QuestionError, SmartQuestions
from iqs_diagnosis.domain.case import DiagnosisCase
from iqs_diagnosis.feedback.update import prior_counts
from iqs_diagnosis.ingestion.simulator import load_case
from iqs_diagnosis.settings import DiagnosisSection, DiagnosisSettings
from iqs_diagnosis.symptoms.vocabulary import load_vocabulary

from .agent_fixtures import NETWORK_PATH, QUESTIONS_PATH, make_agent, smart_questions
from .conftest import REPO_ROOT, TAXONOMY_PATH, VOCABULARY_PATH

Profiles = dict[str, tuple[Any, Any]]
KEY = "k"
H = {"X-API-Key": KEY}


@pytest.fixture(scope="module")
def sq() -> SmartQuestions:
    sq: SmartQuestions = smart_questions()
    return sq


# ---- session -------------------------------------------------------------------------


def test_start_uses_free_evidence_only(sq: SmartQuestions) -> None:
    s = sq.start(("reject_rate_increase", "reject_reason_dimension", "vibration_rise"))
    assert s["free"] == {
        "reject_rate_increase": True,
        "reject_reason_dimension": True,
        "reject_reason_surface": False,
    }  # vibration_rise is a question, not free evidence
    assert s["answers"] == [] and s["n_asked"] == 0 and s["status"] == "asking"
    assert s["tau"] == 0.95 and s["network_fingerprint"] == sq.network.fingerprint()
    probs = [r["probability"] for r in s["ranking"]]
    assert probs == sorted(probs, reverse=True) and sum(probs) == pytest.approx(1.0)
    q = s["next_question"]
    assert q["code"] in sq.questions.candidates() and q["text_en"] and q["eig_bits"] > 0
    assert "new problems are" in s["scope_note"]
    json.dumps(s)  # JSON-compatible: the checkpointer stores it


def test_answers_follow_eig_and_stop_at_tau(
    sq: SmartQuestions, reference_profiles: Profiles
) -> None:
    profile, _ = reference_profiles["tool_wear_m1"]
    s = sq.start(profile.codes)
    while s["status"] == "asking":
        code = s["next_question"]["code"]
        s = sq.answer(s, code, code in profile.codes)
    assert s["status"] in ("confident", "exhausted")
    assert s["n_asked"] <= len(sq.questions.candidates())
    if s["status"] == "confident":
        assert s["top_probability"] >= s["tau"] and s["next_question"] is None
        assert s["top_cause"] == "MACHINE.TOOL_WEAR"


def test_answer_errors(sq: SmartQuestions) -> None:
    s = sq.start(("reject_rate_increase",))
    with pytest.raises(QuestionError, match="free evidence"):
        sq.answer(s, "reject_rate_increase", True)
    with pytest.raises(QuestionError, match="no question"):
        sq.answer(s, "not_a_code", True)
    s = sq.answer(s, "vibration_rise", False)
    with pytest.raises(QuestionError, match="already been answered"):
        sq.answer(s, "vibration_rise", True)


def test_confirmed_counts_shift_the_prior(sq: SmartQuestions) -> None:
    codes = ("reject_rate_increase", "reject_reason_dimension")
    flat = sq.start(codes)
    tilted = sq.start(codes, {"MACHINE.TOOL_WEAR": 30, "UNKNOWN.CAUSE": 5})
    p = {r["cause_code"]: r["probability"] for r in flat["ranking"]}
    q = {r["cause_code"]: r["probability"] for r in tilted["ranking"]}
    assert q["MACHINE.TOOL_WEAR"] > p["MACHINE.TOOL_WEAR"]
    assert set(tilted["prior_counts"]) == set(sq.network.causes)  # unknown causes ignored
    # No counts: exactly the evaluated network (uniform prior).
    assert sq.start(codes, {}) == flat


def test_load_rejects_a_tampered_network(tmp_path: Path) -> None:
    doc = json.loads(NETWORK_PATH.read_text(encoding="utf-8"))
    doc["network"]["prior"][0] += 1e-6
    bad = tmp_path / "bn.json"
    bad.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        SmartQuestions.load(bad, QUESTIONS_PATH, load_vocabulary(VOCABULARY_PATH))


def test_prior_counts_by_context() -> None:
    rows = [
        ("source:simulator", "MACHINE.TOOL_WEAR", 2),
        ("source:vision", "MACHINE.TOOL_WEAR", 7),
        ("defect_type:toy/scratch", "MACHINE.TOOL_WEAR", 3),
        ("defect_type:toy/dent", "MATERIAL.BAD_BATCH", 1),
        ("defect_type:bottle/crack", "MATERIAL.BAD_BATCH", 4),
    ]
    sim = DiagnosisCase(case_id="c1", source="simulator", title="t", description="d")
    assert prior_counts(sim, rows) == {"MACHINE.TOOL_WEAR": 2}
    vision = DiagnosisCase(
        case_id="c2",
        source="vision",
        title="t",
        description="d",
        source_cluster_id="0193a1b2-0000-7000-8000-0000000000c1",
        reported_symptoms=({"code": "new_visual_defect_cluster", "category": "toy"},),
    )
    assert prior_counts(vision, rows) == {"MACHINE.TOOL_WEAR": 3, "MATERIAL.BAD_BATCH": 1}


# ---- agent ---------------------------------------------------------------------------


def _case(reference_runs: dict[str, Path], name: str) -> Any:
    case = load_case(reference_runs[name])
    assert case is not None
    return case


def test_agent_answers_keep_the_case_paused_and_tools_untouched(
    reference_runs: dict[str, Path], reference_profiles: Profiles, sq: SmartQuestions
) -> None:
    agent, _, store = make_agent(reference_profiles, smart_questions=sq)
    case = _case(reference_runs, "tool_wear_m1")
    out = asyncio.run(agent.run(case))
    session = out["questions"]
    assert session["status"] == "asking" and "select_question" in out["timings_ms"]
    assert out["cause_set"] is None  # the BN ranking is separate; nothing else changes

    code = session["next_question"]["code"]
    new = agent.answer_question(case.case_id, code, True)
    assert new["n_asked"] == 1 and new["answers"] == [{"code": code, "answer": True}]
    assert agent.phase(case.case_id) == "awaiting_confirmation"
    assert agent.state(case.case_id)["questions"] == new
    assert [c["tool"] for c in agent.state(case.case_id)["tool_calls"]] == ["create_ticket"]

    done = asyncio.run(agent.confirm(case.case_id, "MACHINE.TOOL_WEAR", "eng-1"))
    assert agent.phase(case.case_id) == "done"
    assert [c["tool"] for c in done["tool_calls"]] == ["create_ticket", "update_ticket"]
    assert store.get(done["ticket"]["ticket_id"]).status == "cause_confirmed"
    assert done["questions"]["n_asked"] == 1
    with pytest.raises(RuntimeError, match="not waiting"):
        agent.answer_question(case.case_id, "vibration_rise", False)


def test_agent_without_network_has_no_session(
    reference_runs: dict[str, Path], reference_profiles: Profiles
) -> None:
    agent, _, _ = make_agent(reference_profiles)
    case = _case(reference_runs, "tool_wear_m1")
    assert asyncio.run(agent.run(case))["questions"] is None
    with pytest.raises(RuntimeError, match="not configured"):
        agent.answer_question(case.case_id, "vibration_rise", True)


# ---- API -----------------------------------------------------------------------------


def _client(
    reference_runs: dict[str, Path],
    reference_profiles: Profiles,
    tmp_path: Path,
    sq: SmartQuestions | None,
) -> TestClient:
    runs_root = tmp_path / "runs"
    shutil.copytree(reference_runs["tool_wear_m1"], runs_root / "run-0123456789ab")
    shutil.copytree(reference_runs["drive_fault_m1"], runs_root / "run-0123456789cd")
    agent, repo, _ = make_agent(reference_profiles, smart_questions=sq)
    service = CaseService(
        agent=agent,
        repository=repo,
        runs_root=runs_root,
        cause_codes=frozenset(c.code for c in load_taxonomy(TAXONOMY_PATH).causes),
    )
    settings = DiagnosisSettings(
        api={"keys": KEY, "ready_timeout_s": 1},
        database={"host": "127.0.0.1", "port": 1, "password": "x"},
        neo4j={"uri": "bolt://127.0.0.1:1", "password": "x"},
    )
    return TestClient(create_app(settings, case_service=service))


def _run(c: TestClient, run_id: str) -> str:
    case_id = str(c.post("/v1/cases", json={"run_id": run_id}, headers=H).json()["case_id"])
    assert c.post(f"/v1/cases/{case_id}/run", headers=H).status_code == 200
    return case_id


def test_api_question_flow(
    reference_runs: dict[str, Path],
    reference_profiles: Profiles,
    tmp_path: Path,
    sq: SmartQuestions,
) -> None:
    with _client(reference_runs, reference_profiles, tmp_path, sq) as c:
        assert c.get("/v1/capabilities", headers=H).json()["features"]["smart_questions"]
        reg = c.post("/v1/cases", json={"run_id": "run-0123456789ab"}, headers=H).json()
        case_id = reg["case_id"]
        assert c.get(f"/v1/cases/{case_id}/next-question", headers=H).status_code == 409
        c.post(f"/v1/cases/{case_id}/run", headers=H)

        nq = c.get(f"/v1/cases/{case_id}/next-question", headers=H).json()
        assert nq["status"] == "asking" and nq["novel"] is False
        assert nq["novelty_warning"] is None and "free_evidence" in nq
        code = nq["next_question"]["code"]
        r = c.post(f"/v1/cases/{case_id}/answers", json={"code": code, "answer": True}, headers=H)
        assert r.status_code == 200 and r.json()["n_asked"] == 1
        again = c.post(
            f"/v1/cases/{case_id}/answers", json={"code": code, "answer": False}, headers=H
        )
        assert again.status_code == 409
        free = c.post(
            f"/v1/cases/{case_id}/answers",
            json={"code": "reject_rate_increase", "answer": True},
            headers=H,
        )
        assert free.status_code == 422
        assert c.get(f"/v1/cases/{case_id}/next-question", headers=H).json()["n_asked"] == 1

        ok = c.post(
            f"/v1/cases/{case_id}/confirm",
            json={"cause_code": "MACHINE.TOOL_WEAR", "engineer": "e"},
            headers=H,
        )
        assert ok.status_code == 200 and ok.json()["phase"] == "done"
        late = c.post(
            f"/v1/cases/{case_id}/answers",
            json={"code": "vibration_rise", "answer": True},
            headers=H,
        )
        assert late.status_code == 409


def test_api_novel_case_carries_the_warning(
    reference_runs: dict[str, Path],
    reference_profiles: Profiles,
    tmp_path: Path,
    sq: SmartQuestions,
) -> None:
    with _client(reference_runs, reference_profiles, tmp_path, sq) as c:
        case_id = _run(c, "run-0123456789cd")  # drive fault: not in the library
        nq = c.get(f"/v1/cases/{case_id}/next-question", headers=H).json()
    assert nq["novel"] is True and "possible new problem" in nq["novelty_warning"]


def test_api_without_network(
    reference_runs: dict[str, Path], reference_profiles: Profiles, tmp_path: Path
) -> None:
    with _client(reference_runs, reference_profiles, tmp_path, None) as c:
        assert not c.get("/v1/capabilities", headers=H).json()["features"]["smart_questions"]
        case_id = _run(c, "run-0123456789ab")
        r = c.get(f"/v1/cases/{case_id}/next-question", headers=H)
        assert r.status_code == 404 and "not configured" in r.json()["detail"]


# ---- settings ------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["none", "None", ""])
def test_network_path_none_turns_it_off(value: str) -> None:
    assert DiagnosisSection(bayes_network_path=value).bayes_network_path is None


def test_configured_but_missing_network_fails_at_start(tmp_path: Path) -> None:
    from iqs_diagnosis.api.wiring import build_case_service

    library = tmp_path / "library.jsonl"
    library.write_text("", encoding="utf-8")
    settings = DiagnosisSettings(
        _env_file=None,
        taxonomy_path=TAXONOMY_PATH,
        diagnosis={
            "library_path": library,
            "vocabulary_path": VOCABULARY_PATH,
            "ranker_params_path": REPO_ROOT / "configs/diagnosis/ranker_params.json",
            "bayes_network_path": tmp_path / "absent.json",
        },
    )
    with pytest.raises(FileNotFoundError, match="BAYES_NETWORK_PATH"):
        build_case_service(settings)
