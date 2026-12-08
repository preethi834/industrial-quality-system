"""`make env`: .env from .env.example with random secrets; an existing .env is never touched."""

from __future__ import annotations

import importlib.util
import stat
from pathlib import Path
from types import ModuleType

from dotenv import dotenv_values

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / ".env.example"


def _make_env() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_env", REPO / "scripts/make_env.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fills_every_blank_secret_and_copies_the_rest(tmp_path: Path) -> None:
    me = _make_env()
    target = tmp_path / ".env"
    created, filled = me.create_env(EXAMPLE, target)
    assert created
    assert sorted(filled) == sorted(me.SECRETS)  # all three are blank in .env.example
    env, example = dotenv_values(target), dotenv_values(EXAMPLE)
    for key in me.SECRETS:
        value = env[key]
        assert value is not None and len(value) >= 32
        assert "$" not in value
        int(value, 16)  # hex only
    assert {k: v for k, v in env.items() if k not in me.SECRETS} == {
        k: v for k, v in example.items() if k not in me.SECRETS
    }
    # comments and layout are kept: same number of lines
    assert len(target.read_text().splitlines()) == len(EXAMPLE.read_text().splitlines())


def test_new_file_is_owner_only(tmp_path: Path) -> None:
    me = _make_env()
    target = tmp_path / ".env"
    me.create_env(EXAMPLE, target)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_never_overwrites_an_existing_env(tmp_path: Path) -> None:
    me = _make_env()
    target = tmp_path / ".env"
    target.write_text("IQS_API__KEYS=mine\n")
    created, filled = me.create_env(EXAMPLE, target)
    assert (created, filled) == (False, [])
    assert target.read_text() == "IQS_API__KEYS=mine\n"


def test_values_differ_between_runs(tmp_path: Path) -> None:
    me = _make_env()
    a, b = tmp_path / "a.env", tmp_path / "b.env"
    me.create_env(EXAMPLE, a)
    me.create_env(EXAMPLE, b)
    assert dotenv_values(a)["IQS_API__KEYS"] != dotenv_values(b)["IQS_API__KEYS"]


def test_non_blank_values_are_left_alone(tmp_path: Path) -> None:
    me = _make_env()
    example = tmp_path / "example.env"
    example.write_text("# c\nIQS_API__KEYS=given\nIQS_DATABASE__PASSWORD=\nOTHER=1\n")
    text, filled = me.render(example.read_text())
    assert filled == ["IQS_DATABASE__PASSWORD"]
    assert "IQS_API__KEYS=given\n" in text and "# c\n" in text and "OTHER=1\n" in text
