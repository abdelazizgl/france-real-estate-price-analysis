from __future__ import annotations

from pathlib import Path
from typing import Iterable

def ensure_dirs(*paths: Iterable[str]) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)

def safe_filename(name: str) -> str:
    keep = []
    for ch in name.strip():
        if ch.isalnum() or ch in ("-", "_", " "):
            keep.append(ch)
    return "_".join("".join(keep).split()).lower()
