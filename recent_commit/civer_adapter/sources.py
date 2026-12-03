from __future__ import annotations

import os
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Mapping, Optional, Union

from .aio import call, is_async_callable

PathLike = Union[str, Path]


def clean_path(path: Any) -> Optional[str]:
    text = str(path).strip().replace("\\", "/")
    if text.startswith("file://"):
        text = text[len("file://") :]
    while text.startswith("./"):
        text = text[2:]
    if not text or text.startswith(("/", "-")) or ":" in text.split("/", 1)[0]:
        return None
    parts = PurePosixPath(text).parts
    if ".." in parts:
        return None
    return str(PurePosixPath(*parts))


class InlineSource:
    def __init__(self, files: Mapping[str, str]) -> None:
        self._files: Dict[str, str] = {}
        for name, text in files.items():
            if not isinstance(text, str):
                raise TypeError(f"the text of {name} must be a string")
            self._files[str(name)] = text
            cleaned = clean_path(name)
            if cleaned is not None:
                self._files.setdefault(cleaned, text)

    def read(self, path: str) -> Optional[str]:
        if path in self._files:
            return self._files[path]
        cleaned = clean_path(path)
        return None if cleaned is None else self._files.get(cleaned)


class DirectorySource:
    def __init__(self, root: PathLike) -> None:
        self._root = Path(root).resolve()
        if not self._root.is_dir():
            raise ValueError(f"{root} is not a directory")

    def read(self, path: str) -> Optional[str]:
        cleaned = clean_path(path)
        if cleaned is None:
            return None
        target = (self._root / cleaned).resolve()
        if not target.is_relative_to(self._root) or not target.is_file():
            return None
        return target.read_text(encoding="utf-8", errors="replace")


class GitSource:
    def __init__(self, repo: PathLike, ref: str = "HEAD", *, git: str = "git", timeout: float = 20.0) -> None:
        if not ref or ref.startswith("-") or any(char.isspace() for char in ref):
            raise ValueError(f"invalid git ref {ref!r}")
        self._repo = str(Path(repo).resolve())
        self._ref = ref
        self._git = git
        self._timeout = timeout

    def read(self, path: str) -> Optional[str]:
        cleaned = clean_path(path)
        if cleaned is None:
            return None
        try:
            result = subprocess.run(
                [self._git, "-C", self._repo, "show", f"{self._ref}:{cleaned}"],
                capture_output=True,
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0:
            return None
        return result.stdout.decode("utf-8", errors="replace")


class FunctionSource:
    def __init__(self, function: Callable[[str], Any]) -> None:
        self._function = function

    async def read(self, path: str) -> Optional[str]:
        text = await call(self._function, path)
        if text is None or isinstance(text, str):
            return text
        if isinstance(text, bytes):
            return text.decode("utf-8", errors="replace")
        raise TypeError("a source function must return the file's text or None")


class ChainSource:
    def __init__(self, *sources: Any) -> None:
        self._sources = [as_source(source) for source in sources]

    async def read(self, path: str) -> Optional[str]:
        for source in self._sources:
            text = await read_from(source, path)
            if text is not None:
                return text
        return None


async def read_from(source: Any, path: str) -> Optional[str]:
    reader = source.read
    if is_async_callable(reader):
        return await reader(path)
    return await call(reader, path)


def as_source(value: Any) -> Any:
    if value is None:
        return InlineSource({})
    if isinstance(value, Mapping):
        return InlineSource(value)
    if isinstance(value, (str, os.PathLike)):
        return DirectorySource(value)
    if hasattr(value, "read") and callable(value.read):
        return value
    if callable(value):
        return FunctionSource(value)
    raise TypeError("a source is a dict of files, a folder, an object with read(path) or a function of the path")
