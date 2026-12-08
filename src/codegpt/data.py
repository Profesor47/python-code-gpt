"""Corpus: the pure-Python part of the CPython standard library, split by file.

Files, not windows, are assigned to the splits, so no test function is ever seen in training.
The assignment hashes each file's relative path, which keeps it stable when files are added.
"""

from __future__ import annotations

import hashlib
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

EXCLUDED_DIRS = {"site-packages", "test", "tests", "idlelib", "__pycache__", "turtledemo"}


@dataclass(frozen=True)
class SourceFile:
    rel: str
    text: str


def stdlib_root() -> Path:
    return Path(sysconfig.get_paths()["stdlib"])


def list_files(root: Path | None = None) -> list[Path]:
    root = root or stdlib_root()
    out = []
    for p in sorted(root.rglob("*.py")):
        parts = set(p.relative_to(root).parts[:-1])
        if parts & EXCLUDED_DIRS:
            continue
        out.append(p)
    return out


def read(path: Path) -> str:
    text = path.read_bytes().decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n")


def split_of(rel: str, val: float = 0.05, test: float = 0.05) -> str:
    h = int(hashlib.md5(rel.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test:
        return "test"
    if h < test + val:
        return "val"
    return "train"


def load_corpus(root: Path | None = None) -> dict[str, list[SourceFile]]:
    root = root or stdlib_root()
    splits: dict[str, list[SourceFile]] = {"train": [], "val": [], "test": []}
    for p in list_files(root):
        rel = p.relative_to(root).as_posix()
        splits[split_of(rel)].append(SourceFile(rel, read(p)))
    return splits


def describe(splits: dict[str, list[SourceFile]]) -> dict:
    return {"python": sys.version.split()[0],
            **{k: {"files": len(v), "bytes": sum(len(f.text.encode()) for f in v)} for k, v in splits.items()}}
