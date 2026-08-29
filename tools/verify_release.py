#!/usr/bin/env python3
"""Offline integrity and syntax checks for the public release."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_SUFFIXES = {
    ".parquet", ".feather", ".arrow", ".pkl", ".pickle", ".joblib",
    ".pt", ".pth", ".ckpt", ".docx", ".pdf", ".zip", ".tar", ".gz",
}
SECRET_PATTERNS = {
    # Construct this pattern in pieces so the scanner does not flag its own
    # source as containing the forbidden prefix.
    "user-home absolute path": re.compile("/" + "Users/" + r"[^/\s]+/"),
    "Linux user-home absolute path": re.compile("/" + "home/" + r"[^/\s]+/"),
    "Windows user-home absolute path": re.compile(
        r"[A-Za-z]:\\" + "Users" + r"\\[^\\\s]+\\"),
    "GitHub classic token": re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    "GitHub OAuth/user/server token": re.compile(
        r"\bgh" + r"[ousr]_[A-Za-z0-9]{20,}\b"),
    "GitHub fine-grained token": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    "OpenAI-style token": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "long bearer credential": re.compile(
        r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}"),
    "private-key header": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "exchange-qualified security identifier": re.compile(
        r"(?i)(?:\b(?:sh|sz|bj)[0-9]{6}\b|\b[0-9]{6}\.(?:SH|SZ|BJ)\b)"),
}
MAX_PUBLIC_FILE_BYTES = 5 * 1024 * 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    errors: list[str] = []

    for path in ROOT.rglob("*"):
        if ".git" in path.parts:
            continue
        rel = path.relative_to(ROOT)
        if path.is_symlink():
            errors.append(f"symlink is not allowed in release: {rel}")
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden public artifact type: {rel}")
        if path.stat().st_size > MAX_PUBLIC_FILE_BYTES:
            errors.append(f"file exceeds 5 MB public-release limit: {rel}")
        if path.name == "SHA256SUMS" or path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                errors.append(f"{label} found in {rel}")
    sums = ROOT / "SHA256SUMS"
    if not sums.exists():
        errors.append("SHA256SUMS is missing")
    else:
        listed: set[str] = set()
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, rel = line.split("  ", 1)
            listed.add(rel.removeprefix("./"))
            path = ROOT / rel
            if not path.is_file():
                errors.append(f"missing: {rel}")
            elif sha256(path) != expected:
                errors.append(f"checksum mismatch: {rel}")
        actual = {
            str(path.relative_to(ROOT))
            for path in ROOT.rglob("*")
            if path.is_file() and path.name != "SHA256SUMS" and ".git" not in path.parts
        }
        for rel in sorted(actual - listed):
            errors.append(f"file absent from SHA256SUMS: {rel}")
        for rel in sorted(listed - actual):
            errors.append(f"SHA256SUMS lists absent file: {rel}")

    for path in ROOT.rglob("*.json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid JSON {path.relative_to(ROOT)}: {exc}")

    for path in ROOT.rglob("*.py"):
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except Exception as exc:
            errors.append(f"invalid Python {path.relative_to(ROOT)}: {exc}")

    node = shutil.which("node")
    if node:
        for path in ROOT.rglob("*.js"):
            proc = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
            if proc.returncode:
                errors.append(f"invalid JavaScript {path.relative_to(ROOT)}: {proc.stderr.strip()}")

    if errors:
        print("RELEASE CHECK FAILED", file=sys.stderr)
        print("\n".join(f"- {e}" for e in errors), file=sys.stderr)
        return 1
    print("RELEASE CHECK PASS")
    print(f"root={ROOT}")
    print(f"json_files={sum(1 for _ in ROOT.rglob('*.json'))}")
    print(f"python_files={sum(1 for _ in ROOT.rglob('*.py'))}")
    print(f"javascript_files={sum(1 for _ in ROOT.rglob('*.js'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
