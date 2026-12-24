"""The library's comments and docstrings state behaviour, not development history."""

from __future__ import annotations

import functools
import re

import pytest
from conftest import REPO

ROOT = REPO / "raywarp"

# Repository paths a comment may cite: they must exist (a `*` is a glob).
_REPO_PATH = re.compile(r"\b(?:tests|benchmarks|docs|tools|webui|third_party)/[\w./*-]*[\w*/]")
# Markdown files cited by name: they must exist next to the module, in docs/ or at the repo root.
_MARKDOWN = re.compile(r"(?<![\w/.-])[\w-]+\.md\b")
# Development notes are git-ignored or move: never cited from the library.
_NOTES = re.compile(r"\b(?:results|research)/")
# Bug / review / perf-item / lane ids: BUG-12, AR-1, (B58), P13, W1-6, "lane L1", "Wave-4 Lane D",
# "[O F1]".
_IDS = re.compile(
  r"\b(?:BUG|AR|PC)-\d+|\b[BP]\d{1,3}\b|\bW\d+-\d+\b|\bW\d{1,3}\b|\blane L\w+|\bWave-\d+|\bLane [A-Z]\b|\[[A-Z]\d? (?:[A-Z]+ ?\d+|§ ?\d)"
)
# Tokens that look like ids but are names: Display P3, OpenEXR's B44 compression, NVENC's quoted
# presets ("P1" ... "P7"), ruff codes.
_NOT_IDS = re.compile(r'\bP3\b|\bB44\b|"P[1-7]"|noqa: [A-Z0-9, ]+')
# Scene names (R1: no per-scene justification or routing).
_SCENES = re.compile(r"\bOffice\b")


@functools.cache
def _lines() -> list[tuple[str, int, str]]:
  """(path relative to the repo, line number, text) of every line of every library module."""
  out = []
  for path in sorted(ROOT.rglob("*.py")):
    rel = path.relative_to(REPO).as_posix()
    out.extend((rel, i, line) for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1))
  return out


def _exists(token: str) -> bool:
  """Whether a repository path (glob) exists."""
  token = token.rstrip(".")
  return any(REPO.glob(token)) if "*" in token else (REPO / token).exists()


def _markdown_exists(module: str, name: str) -> bool:
  """Whether a bare markdown name resolves next to `module`, in docs/ or at the repo root."""
  return any((d / name).exists() for d in ((REPO / module).parent, REPO / "docs", REPO))


def _hits(rule: str) -> list[str]:
  """`file:line: token` of every violation of `rule`."""
  hits = []
  for rel, i, line in _lines():
    if rule == "paths":
      bad = [t for t in _REPO_PATH.findall(line) if not _exists(t)]
      bad += [t for t in _MARKDOWN.findall(line) if not _markdown_exists(rel, t)]
    elif rule == "notes":
      bad = _NOTES.findall(line)
    elif rule == "ids":
      bad = _IDS.findall(_NOT_IDS.sub("", line))
    else:
      bad = _SCENES.findall(line)
    hits.extend(f"{rel}:{i}: {t}" for t in bad)
  return hits


@pytest.mark.parametrize("rule", ["paths", "notes", "ids", "scenes"])
def test_library_text_has_no(rule: str) -> None:
  """No path that does not exist, no development notes, no bug, review or lane id, no scene name."""
  hits = _hits(rule)
  assert not hits, "\n".join(hits)


def test_the_id_pattern_passes_names_that_look_like_ids() -> None:
  assert len(_IDS.findall(_NOT_IDS.sub("", "fixed (B58); P13: stretch; BUG-14; W1-6; lane L1; [O F1]"))) == 6
  assert not _IDS.findall(_NOT_IDS.sub("", "Display P3 primaries, B44 / PIZ, BC7, # noqa: B008"))
