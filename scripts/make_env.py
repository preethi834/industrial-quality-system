"""Create .env from .env.example with random secrets (``make env``). Never overwrites .env.

    uv run --frozen python scripts/make_env.py

Fills only the secrets that are blank in .env.example (database and Neo4j passwords, the API
key) with random hex values: hex has no "$", which compose would interpolate. Every other
line is copied unchanged. The new file is readable by its owner only (mode 600). Secrets are
never printed.
"""

from __future__ import annotations

import argparse
import os
import re
import secrets
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# name -> random bytes (hex doubles the length)
SECRETS = {
    "IQS_DATABASE__PASSWORD": 16,
    "IQS_NEO4J__PASSWORD": 16,
    "IQS_API__KEYS": 24,
}
_LINE = re.compile(r"^(?P<key>[A-Z0-9_]+)=(?P<value>.*)$")


def render(example: str) -> tuple[str, list[str]]:
    """``example`` with blank secrets filled; also returns the names that were filled."""
    out, filled = [], []
    for line in example.splitlines(keepends=True):
        m = _LINE.match(line.rstrip("\r\n"))
        if m and m["key"] in SECRETS and not m["value"].strip():
            line = f"{m['key']}={secrets.token_hex(SECRETS[m['key']])}\n"
            filled.append(m["key"])
        out.append(line)
    return "".join(out), filled


def create_env(example: Path, target: Path) -> tuple[bool, list[str]]:
    """Write ``target`` unless it exists. Returns (created, filled names)."""
    if target.exists():
        return False, []
    text, filled = render(example.read_text(encoding="utf-8"))
    # O_EXCL: never replace a file that appeared meanwhile; 0o600 from the start.
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    return True, filled


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--example", type=Path, default=REPO / ".env.example")
    ap.add_argument("--target", type=Path, default=REPO / ".env")
    args = ap.parse_args()
    created, filled = create_env(args.example, args.target)
    if not created:
        print(f"kept existing {args.target} (not overwritten)")
        return 0
    missing = sorted(set(SECRETS) - set(filled))
    print(f"created {args.target} (mode 600) with random values for: {', '.join(filled)}")
    if missing:
        print(f"note: not blank in {args.example}, left as is: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
