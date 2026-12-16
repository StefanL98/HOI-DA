"""Streaming helpers shared by the annotation conversion scripts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator, Tuple

import ijson


class JsonArrayWriter:
    """Write a JSON array atomically without retaining it in memory."""

    def __init__(self, path: Path, overwrite: bool = False) -> None:
        self.path = Path(path)
        self.overwrite = overwrite
        self._handle = None
        self._temporary_path: Path | None = None
        self._first = True
        self.count = 0

    def __enter__(self) -> "JsonArrayWriter":
        if self.path.exists() and not self.overwrite:
            raise FileExistsError(
                f"Output already exists: {self.path}. Pass --overwrite to replace it."
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=self.path.parent,
            delete=False,
        )
        self._handle = handle
        self._temporary_path = Path(handle.name)
        handle.write("[\n")
        return self

    def write(self, item: Any) -> None:
        if self._handle is None:
            raise RuntimeError("The JSON writer is not open.")
        if not self._first:
            self._handle.write(",\n")
        json.dump(item, self._handle, ensure_ascii=False, separators=(",", ":"))
        self._first = False
        self.count += 1

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._handle is None or self._temporary_path is None:
            return
        try:
            if exc_type is None:
                self._handle.write("\n]\n")
                self._handle.flush()
                os.fsync(self._handle.fileno())
            self._handle.close()
            if exc_type is None:
                os.replace(self._temporary_path, self.path)
            else:
                self._temporary_path.unlink(missing_ok=True)
        except Exception:
            self._temporary_path.unlink(missing_ok=True)
            raise


def iter_json_array(path: Path) -> Iterator[Any]:
    with Path(path).open("rb") as handle:
        yield from ijson.items(handle, "item", use_float=True)


def iter_json_object(path: Path) -> Iterator[Tuple[str, Any]]:
    with Path(path).open("rb") as handle:
        yield from ijson.kvitems(handle, "", use_float=True)


def write_json(path: Path, value: Any, overwrite: bool = False) -> None:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {path}. Pass --overwrite to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
