"""Build a small agent over the reference scenarios (no Docker, in-process MCP)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from iqs_common.taxonomy import load_taxonomy
from iqs_diagnosis.agent.checkpoint import memory_checkpointer
from iqs_diagnosis.agent.graph import AgentDeps, DiagnosisAgent
from iqs_diagnosis.agent.tickets import McpTicketGateway, TicketGateway
from iqs_diagnosis.conformal.calibration import CalibrationRun, ConformalPredictor, calibrate
from iqs_diagnosis.persistence.repository import InMemoryCaseRepository
from iqs_diagnosis.retrieval.base import LibraryCase
from iqs_diagnosis.scoring.ranker import CauseRanker, RankerParams
from iqs_diagnosis.symptoms.vocabulary import load_vocabulary

from .conftest import REPO_ROOT, TAXONOMY_PATH, VOCABULARY_PATH

NETWORK_PATH = REPO_ROOT / "configs/diagnosis/bayes/bn_dx_corpus_v2.json"
QUESTIONS_PATH = REPO_ROOT / "configs/diagnosis/questions.yaml"


def smart_questions() -> Any:
    """The committed step-8a network and question set."""
    from iqs_diagnosis.bayes.session import SmartQuestions

    return SmartQuestions.load(NETWORK_PATH, QUESTIONS_PATH, load_vocabulary(VOCABULARY_PATH))


# Left out of the library so the agent meets them as new problems.
NOVEL_SCENARIOS = ("drive_fault_m1", "handling_error_shift_b")
PARAMS = RankerParams(
    n_neighbours=3,
    alpha=0.01,
    novelty_threshold=0.5,
    novelty_alpha=0.1,
    n_novelty_calibration=0,
)


def test_calibration_run(lac_qhat: float = 0.5) -> CalibrationRun:
    """A small synthetic calibration run (n = 40) with the given LAC threshold."""
    run = calibrate(
        run_id="test_run",
        corpus="test",
        probabilities=[{"A": 0.9, "B": 0.1}] * 40,
        truths=["A"] * 40,
        calibration_ids=[f"c{i}" for i in range(40)],
        fit_ids=[],
        library_ids=set(),
        scorer=PARAMS,
        vocabulary_version="t",
        taxonomy_version="t",
    )
    t = run.thresholds["lac"].model_copy(update={"qhat": lac_qhat})
    return run.model_copy(update={"thresholds": {**run.thresholds, "lac": t}})


test_calibration_run.__test__ = False  # type: ignore[attr-defined]  # not a pytest test


def make_agent(
    reference_profiles: dict[str, tuple[Any, Any]],
    gateway: TicketGateway | None = None,
    conformal: ConformalPredictor | None = None,
    feedback: Any = None,
    smart_questions: Any = None,
) -> tuple[DiagnosisAgent, InMemoryCaseRepository, Any]:
    from iqs_mcp.server import build_server
    from iqs_mcp.store import InMemoryTicketStore

    taxonomy = load_taxonomy(TAXONOMY_PATH)
    library = [
        LibraryCase(p, lab.cause_code)
        for name, (p, lab) in reference_profiles.items()
        if name not in NOVEL_SCENARIOS
    ]
    ranker = CauseRanker(library, [c.code for c in taxonomy.causes], PARAMS)
    store = InMemoryTicketStore()
    repo = InMemoryCaseRepository()
    deps = AgentDeps(
        vocabulary=load_vocabulary(VOCABULARY_PATH),
        ranker=ranker,
        taxonomy=taxonomy,
        tickets=gateway or McpTicketGateway(build_server(store)),
        repository=repo,
        conformal=conformal,
        feedback=feedback,
        smart_questions=smart_questions,
    )
    return DiagnosisAgent(deps, memory_checkpointer()), repo, store


def run_dir(reference_runs: dict[str, Path], name: str) -> Path:
    return reference_runs[name]
