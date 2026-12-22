"""Run bundles, format 2: how non-detector cloud results come back (blueprint Rev 2 §3.8).

Format 1 (``iqs_vision.bundles``) carries one detector and stays as it is. Format 2 adds
a ``kind`` and allows several members, each of which must be a kind of file that the
bundle kind may hold:

    inpaint   scores.json and patches/<id>.png: generated pixels inside the defect mask
              only. The images themselves never leave the private dataset.
    lora      adapter weights + config, metrics and test-set predictions

``bundle.json`` records the git commit, the resolved config, the metrics, the
environment, the SHA-256 of every member and ``inputs``: the SHA-256 of each committed
repository file (frozen manifest, config) that defined the run. The importer checks all
of them against the local repository, so a run made with other inputs is rejected.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from iqs_common.assets import Sha256, sha256_file

BUNDLE_FORMAT: Final = 2
META: Final = "bundle.json"
MAX_MEMBER_BYTES: Final = 2 * 1024**3
MAX_MEMBERS: Final = 1000
Kind = Literal["inpaint", "lora"]
MEMBERS: Final[dict[str, str]] = {
    "inpaint": r"scores\.json|patches/[a-z0-9_]+\.png",
    "lora": r"adapter/adapter_model\.safetensors|adapter/adapter_config\.json"
    r"|metrics\.json|predictions\.jsonl",
}


class RunBundleError(ValueError):
    """The bundle is malformed, tampered with, or does not match this repository."""


class RunBundle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal[2] = BUNDLE_FORMAT
    kind: Kind
    name: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]+$")]
    git_commit: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    inputs: dict[str, Sha256] = Field(min_length=1)
    config: dict[str, Any]
    metrics: dict[str, float]
    environment: dict[str, str]
    files: dict[str, Sha256] = Field(min_length=1)


def _check_member(kind: str, name: str) -> None:
    if re.fullmatch(MEMBERS[kind], name) is None:
        raise RunBundleError(f"a {kind} bundle may not contain {name!r}")


def create_run_bundle(
    out: Path,
    members: Mapping[str, Path],
    *,
    kind: Kind,
    name: str,
    git_commit: str,
    repo_root: Path,
    inputs: list[str],
    config: dict[str, Any],
    metrics: dict[str, float],
    environment: dict[str, str],
) -> Path:
    for member in members:
        _check_member(kind, member)
    meta = RunBundle(
        kind=kind,
        name=name,
        git_commit=git_commit,
        inputs={p: sha256_file(repo_root / p) for p in inputs},
        config=config,
        metrics=metrics,
        environment=environment,
        files={m: sha256_file(p) for m, p in members.items()},
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(META, json.dumps(meta.model_dump(mode="json"), indent=2, sort_keys=True))
        for member, path in sorted(members.items()):
            z.write(path, member)
    return out


def bundle_format(path: Path) -> int:
    """The declared format, so the importer can pick the right reader."""
    try:
        with zipfile.ZipFile(path) as z:
            meta = json.loads(z.read(META))
    except (zipfile.BadZipFile, OSError) as exc:
        raise RunBundleError(f"not a zip file: {path}") from exc
    except (KeyError, ValueError) as exc:
        raise RunBundleError(f"{path}: no readable {META}") from exc
    fmt = meta.get("format") if isinstance(meta, dict) else None
    if not isinstance(fmt, int):
        raise RunBundleError(f"{path}: {META} declares no format")
    return fmt


def read_run_bundle(path: Path) -> tuple[RunBundle, dict[str, bytes]]:
    """Validate names, sizes and checksums; return the metadata and the members."""
    if bundle_format(path) != BUNDLE_FORMAT:
        raise RunBundleError(f"{path}: not a format-{BUNDLE_FORMAT} bundle")
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        if len(set(names)) != len(names) or len(names) > MAX_MEMBERS:
            raise RunBundleError("duplicate or too many bundle members")
        if any(i.file_size > MAX_MEMBER_BYTES for i in infos):
            raise RunBundleError("bundle member too large")
        try:
            meta = RunBundle.model_validate_json(z.read(META))
        except ValidationError as exc:
            raise RunBundleError(f"{META} is not valid: {exc}") from exc
        if set(names) != {META, *meta.files}:
            raise RunBundleError(f"members do not match the list in {META}")
        members: dict[str, bytes] = {}
        for name, expected in meta.files.items():
            _check_member(meta.kind, name)
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise RunBundleError(f"{name} checksum does not match {META}")
            members[name] = data
    return meta, members


def check_inputs(bundle: RunBundle, repo_root: Path, commit_known: bool) -> None:
    """The run used this repository's commit and exactly its committed input files."""
    if not commit_known:
        raise RunBundleError(f"git commit {bundle.git_commit[:12]} is not in this repository")
    for rel, expected in bundle.inputs.items():
        p = PurePosixPath(rel)
        if p.is_absolute() or ".." in p.parts:
            raise RunBundleError(f"input {rel!r} is not a path inside the repository")
        local = repo_root / rel
        if not local.is_file() or sha256_file(local) != expected:
            raise RunBundleError(f"input {rel} differs from the local file (or is missing)")
