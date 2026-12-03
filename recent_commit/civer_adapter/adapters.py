from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from .aio import run_sync
from .findings import FORMATS, load_findings
from .report import OUTPUTS, Report
from .sources import ChainSource, DirectorySource, FunctionSource, GitSource, InlineSource

PathLike = Union[str, Path]


class PayloadError(ValueError):
    pass


class AppAdapter:
    def findings(self, event: Any) -> Any:
        raise NotImplementedError("return the findings of the event: Finding objects, dicts, lines or a document")

    def read_file(self, event: Any, path: str) -> Optional[str]:
        return None

    def source(self, event: Any) -> Any:
        return FunctionSource(lambda path: self.read_file(event, path))

    def options(self, event: Any) -> Dict[str, Any]:
        return {}

    def publish(self, event: Any, report: Report) -> Any:
        return report.to_dict()


class PayloadAdapter(AppAdapter):
    OPTIONS = ("threshold", "k", "dedupe", "languages")

    def __init__(
        self,
        *,
        allow_local: bool = False,
        root: Optional[PathLike] = None,
        base: Optional[PathLike] = None,
        output: str = "json",
    ) -> None:
        if output not in OUTPUTS:
            raise ValueError(f"output must be one of {', '.join(OUTPUTS)}")
        self._allow_local = allow_local or root is not None
        self._root = Path(root).resolve() if root is not None else None
        self._base = Path(base).resolve() if base is not None else None
        self._output = output

    def _payload(self, event: Any) -> Mapping[str, Any]:
        if not isinstance(event, Mapping):
            raise PayloadError("the request must be a JSON object")
        return event

    def findings(self, event: Any) -> Any:
        payload = self._payload(event)
        if "findings" not in payload:
            raise PayloadError("the request needs findings")
        kind = payload.get("format", "auto")
        if kind not in FORMATS:
            raise PayloadError(f"format must be one of {', '.join(FORMATS)}")
        try:
            return load_findings(payload["findings"], kind)
        except (TypeError, ValueError) as error:
            raise PayloadError(str(error)) from error

    def _repo(self, value: Any) -> Path:
        if not self._allow_local:
            raise PayloadError("reading local repositories is disabled here: send the files inline")
        if not isinstance(value, str) or not value:
            raise PayloadError("repo must be a folder path")
        path = Path(value)
        if not path.is_absolute() and self._base is not None:
            path = self._base / path
        path = path.resolve()
        if self._root is not None and not path.is_relative_to(self._root):
            raise PayloadError("repo is outside the folder this server may read")
        if not path.is_dir():
            raise PayloadError(f"repo {value!r} is not a folder")
        return path

    def source(self, event: Any) -> Any:
        payload = self._payload(event)
        files = payload.get("files") or {}
        if not isinstance(files, Mapping) or not all(isinstance(text, str) for text in files.values()):
            raise PayloadError("files must map each path to its text")
        sources: list = [InlineSource(files)]
        if payload.get("repo"):
            repo = self._repo(payload["repo"])
            ref = payload.get("ref")
            if ref:
                try:
                    sources.append(GitSource(repo, str(ref)))
                except ValueError as error:
                    raise PayloadError(str(error)) from error
            else:
                sources.append(DirectorySource(repo))
        return ChainSource(*sources)

    def options(self, event: Any) -> Dict[str, Any]:
        payload = self._payload(event)
        options = {key: payload[key] for key in self.OPTIONS if payload.get(key) is not None}
        if "threshold" in options and (
            isinstance(options["threshold"], bool) or not isinstance(options["threshold"], (int, float))
        ):
            raise PayloadError("threshold must be a number")
        if "k" in options and (isinstance(options["k"], bool) or not isinstance(options["k"], int)):
            raise PayloadError("k must be an integer")
        if "dedupe" in options and not isinstance(options["dedupe"], bool):
            raise PayloadError("dedupe must be true or false")
        return options

    def publish(self, event: Any, report: Report) -> Any:
        payload = self._payload(event)
        output = payload.get("output", self._output)
        if output not in OUTPUTS:
            raise PayloadError(f"output must be one of {', '.join(OUTPUTS)}")
        if output == "json":
            return report.to_dict(evidence=bool(payload.get("evidence", True)))
        if output == "sarif":
            return report.to_sarif(include_held=bool(payload.get("include_held", True)))
        if output == "github":
            return report.to_github_review(include_unchecked=bool(payload.get("include_unchecked", False)))
        if output == "markdown":
            return report.to_markdown(evidence=bool(payload.get("evidence", False)))
        return report.to_lines()


async def ahandle(review: Any, payload: Any, adapter: Optional[AppAdapter] = None) -> Any:
    return await review.arun_app(adapter or PayloadAdapter(), payload)


def handle(review: Any, payload: Any, adapter: Optional[AppAdapter] = None) -> Any:
    return run_sync(ahandle(review, payload, adapter))
