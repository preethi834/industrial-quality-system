"""Small diagnosis model (step 8f): examples, prompt, metrics, notebooks. No model, no GPU."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from iqs_common.taxonomy import load_taxonomy
from iqs_diagnosis.evaluation.corpus import PairConfig, SplitConfig, load_corpus_config
from iqs_diagnosis.evaluation.lora import (
    Example,
    LoraConfig,
    Prediction,
    dump_examples,
    evaluate,
    flat,
    load_examples,
    novel_causes,
)
from iqs_diagnosis.llm.diagnosis_prompt import ANSWER_PREFIX, parse_answer

REPO = Path(__file__).resolve().parents[1]
CFG = LoraConfig.load(REPO / "configs/diagnosis/lora_v1.yaml")
TAXONOMY = load_taxonomy(REPO / "configs/taxonomy/causes.yaml")
CODES = TAXONOMY.leaf_codes


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def examples(tmp_path_factory: pytest.TempPathFactory) -> list[Example]:
    """Real simulator runs: one per fault and two with two faults."""
    from iqs_sim.faults import FaultType

    builder = _script("build_lora_data")
    sc = SplitConfig(
        family="loratest",
        seed=5,
        n_per_fault=1,
        pairs=PairConfig(family="loratestpair", seed=6, n=2),
    )
    dirs = builder.simulate(
        sc,
        tmp_path_factory.mktemp("sim"),
        start=CFG.data.start,
        hours=48,
        types=tuple(FaultType),
        workers=2,
    )
    out: list[Example] = builder.examples_from_runs(dirs)
    return out


def test_new_families_and_seeds_do_not_touch_the_evaluation_corpora() -> None:
    def used(splits: list[SplitConfig]) -> tuple[set[str], set[int]]:
        both: list[SplitConfig | PairConfig] = [*splits, *(s.pairs for s in splits if s.pairs)]
        return {s.family for s in both}, {s.seed for s in both}

    names, seeds = used([*CFG.data.train, *CFG.data.val])
    assert len(names) == len(seeds) == 5
    for f in ("sim_corpus.yaml", "sim_corpus_v2.yaml"):
        corpus = load_corpus_config(REPO / "configs/diagnosis" / f)
        other_names, other_seeds = used(list(corpus.splits.values()))
        assert not names & other_names and not seeds & other_seeds
        assert set(corpus.novel_faults) == set(CFG.data.novel_faults)


def test_examples_round_trip_and_their_targets_are_valid(
    examples: list[Example], tmp_path: Path
) -> None:
    assert len(examples) >= 8
    for e in examples:
        assert e.target.startswith(f'{ANSWER_PREFIX}{e.cause_code}", ')
        draft = parse_answer(e.target, CODES)
        assert draft is not None and draft.secondary_causes == e.secondary_causes
        assert "not confirmed" in draft.report["D4"]
        # The prompt lists every cause code once and shows no label or id.
        assert all(e.user.count(f"- {c}:") == 1 for c in CODES)
        assert e.id not in e.user and "SIM-" not in e.user and "loratest" not in e.user
    path = tmp_path / "x.jsonl"
    path.write_bytes(dump_examples(examples))
    assert load_examples(path) == sorted(examples, key=lambda e: e.id)


def test_parse_answer_rejects_bad_answers(examples: list[Example]) -> None:
    good = json.loads(examples[0].target)
    bad = [
        "not json",
        examples[0].target[:-5],
        json.dumps({**good, "cause_code": "MACHINE.UNKNOWN"}),
        json.dumps({**good, "secondary_causes": [good["cause_code"]]}),
        json.dumps({**good, "report": {"D0": "a", "D2": "b"}}),
        json.dumps({**good, "report": {**good["report"], "D4": " "}}),
        json.dumps({**good, "pending": []}),
        json.dumps({**good, "extra": 1}),
    ]
    assert [parse_answer(t, CODES) for t in bad] == [None] * len(bad)


def _prediction(e: Example, best: str, text: str) -> Prediction:
    p = {c: (0.91 if c == best else 0.01) for c in CODES}
    flat_p = dict.fromkeys(CODES, 0.1)
    return Prediction(id=e.id, text=text, probabilities=p, base_probabilities=flat_p)


def test_metrics_separate_held_out_causes(examples: list[Example]) -> None:
    held_out = novel_causes(CFG, TAXONOMY)
    assert held_out == {"MACHINE.DRIVE_FAULT", "PERSONNEL.PART_HANDLING_ERROR"}
    known = [e for e in examples if e.cause_code not in held_out]
    novel = [e for e in examples if e.cause_code in held_out]
    assert known and novel
    predictions = [_prediction(e, e.cause_code, e.target) for e in known]
    predictions += [_prediction(e, "MACHINE.TOOL_WEAR", "oops") for e in novel]
    m = evaluate(predictions, examples, TAXONOMY, held_out)
    assert (m["top1_known"].k, m["top1_known"].n) == (len(known), len(known))
    assert (m["top1_held_out"].k, m["top1_held_out"].n) == (0, len(novel))
    assert m["valid_answer"].k == m["d2_exact"].k == len(known)
    assert m["valid_answer"].n == len(examples)
    assert flat(m)["top1_known"] == 1.0
    with pytest.raises(ValueError, match="same cases"):
        evaluate(predictions[1:], examples, TAXONOMY, held_out)


def test_build_needs_the_pinned_test_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _script("build_lora_data")
    assert builder.main(["--out", str(tmp_path / "o")]) == 2
    monkeypatch.setattr(builder, "examples_from_runs", lambda *a, **k: [])
    out = tmp_path / "o"
    assert builder.main(["--out", str(out), "--test-from", str(tmp_path)]) == 1
    assert "the config pins" in capsys.readouterr().err and not out.exists()


@pytest.mark.parametrize("name", ["build_data", "train_lora"])
def test_notebooks_have_no_outputs_and_safe_defaults(name: str) -> None:
    nb = json.loads((REPO / f"finetune/lora/{name}.ipynb").read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(not c["outputs"] and c["execution_count"] is None for c in code)
    text = "\n".join("".join(c["source"]) for c in code)
    ast.parse(text)
    assert 'GIT_COMMIT = ""' in text
    if name == "train_lora":
        assert "APPROVE_DOWNLOADS = False" in text and "SMOKE = True" in text
        assert "assert APPROVE_DOWNLOADS" in text and "check-output" in text
    else:
        assert "APPROVE" not in text and "fetch" not in text
