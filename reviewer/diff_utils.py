"""Unified diff parsing, filtering, and git diff helpers."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from reviewer.config import TARGET_EXTENSIONS

IGNORED_FILE_PATTERNS: tuple[str, ...] = (
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Cargo.lock",
    "*.min.js",
    "*.min.css",
    "*.pb.cc",
    "*.pb.h",
    "*_pb2.py",
    "*.generated.*",
)

DIFF_GIT_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


@dataclass
class FileDiff:
    """Parsed per-file unified diff."""

    file_path: str
    language: str
    diff_text: str
    line_count: int
    truncated: bool = False


def is_ignored_file(file_path: str) -> bool:
    """Return True if file matches lockfile or generated-artifact patterns."""
    name = os.path.basename(file_path)
    return any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(file_path, pat) for pat in IGNORED_FILE_PATTERNS)


def detect_language(file_path: str) -> str | None:
    """Return normalized language ('c', 'cpp', 'python') or None if out of scope."""
    _, ext = os.path.splitext(file_path)
    return TARGET_EXTENSIONS.get(ext.lower())


def _extract_path_from_chunk(lines: list[str]) -> str:
    for line in lines:
        m = DIFF_GIT_HEADER_RE.match(line)
        if m:
            return m.group(2)
    for line in lines:
        if line.startswith("+++ "):
            path = line[4:].strip()
            if path.startswith("b/"):
                path = path[2:]
            if path != "/dev/null":
                return path
    for line in lines:
        if line.startswith("--- "):
            path = line[4:].strip()
            if path.startswith("a/"):
                path = path[2:]
            if path != "/dev/null":
                return path
    return "unknown"


def _split_diff_blocks(raw_diff: str) -> list[list[str]]:
    lines = raw_diff.splitlines()
    blocks: list[list[str]] = []
    current: list[str] = []

    has_diff_git = any(line.startswith("diff --git ") for line in lines)
    if has_diff_git:
        for line in lines:
            if line.startswith("diff --git "):
                if current:
                    blocks.append(current)
                current = [line]
            elif current:
                current.append(line)
        if current:
            blocks.append(current)
        return blocks

    for line in lines:
        if line.startswith("--- ") and current and any(x.startswith("@@ ") for x in current):
            blocks.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


def parse_unified_diff_by_file(
    raw_diff: str,
    max_lines_per_file: int = 500,
    target_only: bool = True,
) -> list[FileDiff]:
    """Split unified diff into per-file FileDiff objects, filtering out noise."""
    if not raw_diff.strip():
        return []

    results: list[FileDiff] = []
    for block in _split_diff_blocks(raw_diff):
        if any(line.startswith("Binary files ") or line == "GIT binary patch" for line in block):
            continue
        if any(line.strip() == "+++ /dev/null" for line in block):
            continue
        if not any(line.startswith("@@ ") for line in block):
            continue

        file_path = _extract_path_from_chunk(block)
        if is_ignored_file(file_path):
            continue

        lang = detect_language(file_path)
        if target_only and lang is None:
            continue

        line_count = len(block)
        truncated = line_count > max_lines_per_file
        kept_lines = block[:max_lines_per_file] if truncated else block
        diff_text = "\n".join(kept_lines)
        if truncated:
            diff_text += f"\n... (truncated at {max_lines_per_file} lines; total {line_count})"

        results.append(
            FileDiff(
                file_path=file_path,
                language=lang or "unknown",
                diff_text=diff_text,
                line_count=line_count,
                truncated=truncated,
            )
        )
    return results


def get_git_diff(
    repo_dir: Path,
    staged: bool = False,
    diff_range: str | None = None,
    context_lines: int = 10,
) -> str:
    """Run `git diff -U<context_lines>` in `repo_dir` and return stdout."""
    cmd = ["git", "-C", str(repo_dir), "diff", f"-U{context_lines}"]
    if staged:
        cmd.append("--cached")
    if diff_range:
        cmd.append(diff_range)

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git diff exited with code {proc.returncode}")
    return proc.stdout
