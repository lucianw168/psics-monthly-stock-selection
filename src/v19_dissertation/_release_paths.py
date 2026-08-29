"""Resolve analysis modules in either the archived or public source layout.

The private research workspace stores modules under ``scripts/``.  The public
release stores the sanitised snapshots under ``src/``.  Licensed data and some
upstream acquisition/build scripts remain external by design.
"""

from __future__ import annotations

import os
from pathlib import Path


def resolve_source(root: Path, relative: str, env_var: str | None = None) -> Path:
    """Return an existing source path or raise an actionable error."""
    if env_var and os.environ.get(env_var):
        candidate = Path(os.environ[env_var]).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"{env_var} does not point to a file: {candidate}")

    candidates = [root / "scripts" / relative, root / "src" / relative]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Required upstream source is not redistributed. Checked: "
        + ", ".join(str(p) for p in candidates)
        + (f". Supply it with {env_var}." if env_var else ".")
    )
