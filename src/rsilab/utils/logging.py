"""Structured JSONL logging and Rich console helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console

console = Console()


class JsonlLogger:
    """Append-only JSONL metric logger for zero-dependency experiment tracking."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def read(path: str | Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        p = Path(path)
        if not p.exists():
            return records
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
