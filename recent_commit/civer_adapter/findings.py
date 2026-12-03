from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SEVERITIES = {
    "blocker",
    "critical",
    "high",
    "major",
    "medium",
    "moderate",
    "low",
    "minor",
    "info",
    "information",
    "note",
    "nit",
    "nitpick",
    "suggestion",
    "error",
    "warning",
    "bug",
    "security",
}
SEVERITY_CODE = re.compile(r"^(?:p[0-4]|sev[0-4]|s[0-4])$", re.IGNORECASE)
DECORATION = re.compile(r"^\s*(?:[-*+•]|\d+[.)])?\s*")
LOCATION = re.compile(
    r"^[`*_]*(?P<path>[^\s:`*]*[./][^\s:`*]*):(?P<line>\d+)(?::\d+)?[`*_]*\s*(?:[:|—–-]+\s*)?(?P<rest>.+?)\s*$"
)
PARTS = re.compile(r"\s+[—–-]{1,2}\s+")
LABELLED = re.compile(r"^\[?(?P<label>[A-Za-z0-9]+)\]?:\s+(?P<text>.+)$")
GITHUB_SUGGESTION = re.compile(r"```suggestion[^\n]*\n(?P<body>.*?)```", re.DOTALL)
GITLAB_SUGGESTION = re.compile(r"```suggestion(?::-(?P<above>\d+)\+(?P<below>\d+))?[^\n]*\n(?P<body>.*?)```", re.DOTALL)

PATH_KEYS = ("file", "path", "filename", "file_path", "filePath", "new_path", "uri")
LINE_KEYS = ("line", "line_number", "lineNumber", "start_line", "startLine", "new_line", "original_line")
TEXT_KEYS = ("text", "message", "body", "comment", "description", "problem", "title")
SEVERITY_KEYS = ("severity", "level", "priority")
ID_KEYS = ("id", "ident", "uid", "key", "finding_id")


def is_severity(word: str) -> bool:
    return word.lower() in SEVERITIES or bool(SEVERITY_CODE.match(word))


@dataclass(frozen=True)
class Fix:
    start: int
    end: int
    replacement: str

    def __post_init__(self) -> None:
        if self.start < 1 or self.end < self.start:
            raise ValueError("a fix replaces lines start..end, counted from 1, with end >= start")

    @classmethod
    def parse(cls, value: Any) -> Optional[Fix]:
        if value is None:
            return None
        if isinstance(value, Fix):
            return value
        if isinstance(value, (list, tuple)) and len(value) == 3:
            start, end, replacement = value
        elif isinstance(value, Mapping):
            start = _first(value, ("start", "start_line", "startLine", "line"))
            end = _first(value, ("end", "end_line", "endLine"), start)
            replacement = _first(value, ("replacement", "text", "code", "content"))
        else:
            raise ValueError("a fix is {start, end, replacement} or [start, end, replacement]")
        if isinstance(start, bool) or not isinstance(start, int) or isinstance(end, bool) or not isinstance(end, int):
            raise ValueError("a fix needs integer start and end lines")
        if not isinstance(replacement, str):
            raise ValueError("a fix needs replacement text")
        return cls(start, end, replacement)

    def to_dict(self) -> Dict[str, Any]:
        return {"start": self.start, "end": self.end, "replacement": self.replacement}


@dataclass(frozen=True)
class EditGroup:
    repair: Fix
    unrelated: Optional[Fix] = None
    rewrite: Optional[Fix] = None
    renames: Tuple[Tuple[str, str], ...] = ()

    @classmethod
    def parse(cls, value: Any) -> EditGroup:
        if isinstance(value, EditGroup):
            return value
        if not isinstance(value, Mapping) or "repair" not in value:
            raise ValueError("a group needs a repair")
        rewrite = value.get("rewrite")
        renames = value.get("renames") or (rewrite.get("renames") if isinstance(rewrite, Mapping) else None) or {}
        pairs = tuple((str(old), str(new)) for old, new in dict(renames).items() if old and new)
        return cls(Fix.parse(value["repair"]), Fix.parse(value.get("unrelated")), Fix.parse(rewrite), pairs)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"repair": self.repair.to_dict()}
        if self.unrelated is not None:
            out["unrelated"] = self.unrelated.to_dict()
        if self.rewrite is not None:
            out["rewrite"] = {**self.rewrite.to_dict(), "renames": dict(self.renames)}
        return out


@dataclass(frozen=True)
class Finding:
    id: str
    path: str
    line: int
    text: str
    severity: str = ""
    raw: str = ""
    fixes: Tuple[Fix, ...] = ()
    groups: Tuple[EditGroup, ...] = ()
    reviewer_logit: Optional[float] = None
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if not self.path or isinstance(self.line, bool) or not isinstance(self.line, int) or self.line < 1:
            raise ValueError("a finding needs a file path and a line counted from 1")
        if not self.text or not self.text.strip():
            raise ValueError("a finding needs the text of the problem it claims")

    @property
    def location(self) -> str:
        return f"{self.path}:{self.line}"

    @property
    def suffix(self) -> str:
        name = self.path.rsplit("/", 1)[-1]
        return "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"id": self.id, "file": self.path, "line": self.line, "text": self.text}
        if self.severity:
            out["severity"] = self.severity
        if self.raw:
            out["raw"] = self.raw
        if self.reviewer_logit is not None:
            out["reviewer_logit"] = self.reviewer_logit
        if self.meta:
            out["meta"] = dict(self.meta)
        return out


def _first(data: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def _logit(probability: float) -> float:
    clipped = min(max(float(probability), 1e-6), 1 - 1e-6)
    return math.log(clipped / (1 - clipped))


def _clean_path(path: str) -> str:
    path = path.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    while path.startswith("./"):
        path = path[2:]
    return path


def parse_line(line: str, ident: str = "") -> Optional[Finding]:
    text = DECORATION.sub("", line.strip(), count=1)
    match = LOCATION.match(text)
    if match is None:
        return None
    rest = match["rest"].strip().strip("`*").strip()
    parts = [part.strip() for part in PARTS.split(rest) if part.strip()]
    if not parts:
        return None
    severity = ""
    if len(parts) >= 3 and re.fullmatch(r"\w+", parts[0]) or len(parts) == 2 and is_severity(parts[0]):
        severity = parts.pop(0)
    else:
        labelled = LABELLED.match(parts[0])
        if labelled is not None and is_severity(labelled["label"]):
            severity, parts[0] = labelled["label"], labelled["text"]
    meta = {"suggestion": parts[1]} if len(parts) > 1 else {}
    try:
        return Finding(ident, _clean_path(match["path"]), int(match["line"]), parts[0], severity, text, meta=meta)
    except ValueError:
        return None


def parse_text(text: str) -> List[Finding]:
    found = []
    for line in text.splitlines():
        finding = parse_line(line)
        if finding is not None:
            found.append(finding)
    return found


def from_mapping(data: Mapping[str, Any], ident: str = "") -> Finding:
    raw = data.get("raw")
    base = parse_line(raw) if isinstance(raw, str) and raw.strip() else None
    if isinstance(raw, str) and raw.strip() and base is None and not _first(data, PATH_KEYS):
        raise ValueError("raw must read 'path:LINE — severity — problem — fix'")
    message = _first(data, TEXT_KEYS)
    if isinstance(message, Mapping):
        message = _first(message, ("text", "markdown"))
    path = _first(data, PATH_KEYS, base.path if base else "")
    line = _first(data, LINE_KEYS, base.line if base else 0)
    if isinstance(line, str) and line.strip().isdigit():
        line = int(line)
    logit = data.get("reviewer_logit")
    if logit is None and data.get("confidence") is not None:
        logit = _logit(data["confidence"])
    groups = tuple(EditGroup.parse(item) for item in data.get("groups") or ())
    fixes = tuple(Fix.parse(item) for item in data.get("fixes") or ())
    meta = data.get("meta")
    return Finding(
        id=str(_first(data, ID_KEYS, ident)),
        path=_clean_path(str(path)),
        line=line,
        text=str(message if message else (base.text if base else "")).strip(),
        severity=str(_first(data, SEVERITY_KEYS, base.severity if base else "")),
        raw=raw if isinstance(raw, str) else "",
        fixes=fixes,
        groups=groups,
        reviewer_logit=None if logit is None else float(logit),
        meta=dict(meta) if isinstance(meta, Mapping) else (dict(base.meta) if base else {}),
    )


def _sarif_fixes(result: Mapping[str, Any], uri: str) -> Tuple[Fix, ...]:
    fixes = []
    for fix in result.get("fixes") or ():
        for change in fix.get("artifactChanges") or ():
            location = (change.get("artifactLocation") or {}).get("uri")
            if location is not None and _clean_path(location) != uri:
                continue
            for item in change.get("replacements") or ():
                region = item.get("deletedRegion") or {}
                if "startLine" not in region or {"startColumn", "endColumn", "charOffset", "byteOffset"} & set(region):
                    continue
                inserted = (item.get("insertedContent") or {}).get("text", "")
                try:
                    fixes.append(Fix(region["startLine"], region.get("endLine", region["startLine"]), inserted.rstrip("\n")))
                except (TypeError, ValueError):
                    continue
    return tuple(fixes)


def from_sarif(document: Mapping[str, Any]) -> List[Finding]:
    found = []
    for run_index, run in enumerate(document.get("runs") or ()):
        for result_index, result in enumerate(run.get("results") or ()):
            locations = result.get("locations") or ()
            physical = (locations[0].get("physicalLocation") or {}) if locations else {}
            uri = _clean_path((physical.get("artifactLocation") or {}).get("uri", ""))
            line = (physical.get("region") or {}).get("startLine")
            message = result.get("message") or {}
            text = message.get("text") or message.get("markdown") or message.get("id") or ""
            if not uri or not isinstance(line, int) or not text:
                continue
            meta = {"sarif": {"run": run_index, "result": result_index}}
            if result.get("ruleId"):
                meta["rule"] = result["ruleId"]
            found.append(
                Finding(
                    id=str(result.get("guid") or ""),
                    path=uri,
                    line=line,
                    text=text,
                    severity=str(result.get("level") or ""),
                    fixes=_sarif_fixes(result, uri),
                    meta=meta,
                )
            )
    return found


def _strip_blocks(body: str, pattern: re.Pattern) -> str:
    return pattern.sub("", body).strip()


def from_github(comments: Iterable[Mapping[str, Any]]) -> List[Finding]:
    found = []
    for comment in comments:
        body = comment.get("body") or ""
        line = comment.get("line") or comment.get("original_line")
        path = comment.get("path")
        if not path or not isinstance(line, int) or not body.strip():
            continue
        start = comment.get("start_line") or comment.get("original_start_line") or line
        fixes = tuple(Fix(start, line, match["body"].rstrip("\n")) for match in GITHUB_SUGGESTION.finditer(body))
        text = _strip_blocks(body, GITHUB_SUGGESTION) or body.strip()
        meta = {"github": {key: comment[key] for key in ("id", "side", "commit_id", "html_url") if key in comment}}
        found.append(Finding(str(comment.get("id") or ""), _clean_path(path), line, text, fixes=fixes, meta=meta))
    return found


def _gitlab_note(note: Mapping[str, Any], discussion: Optional[str]) -> Optional[Finding]:
    position = note.get("position") or {}
    body = note.get("body") or ""
    path = position.get("new_path") or position.get("old_path")
    line = position.get("new_line") or position.get("old_line")
    if not path or not isinstance(line, int) or not body.strip():
        return None
    fixes = []
    for match in GITLAB_SUGGESTION.finditer(body):
        above, below = int(match["above"] or 0), int(match["below"] or 0)
        try:
            fixes.append(Fix(line - above, line + below, match["body"].rstrip("\n")))
        except ValueError:
            continue
    meta = {"gitlab": {"note": note.get("id"), "discussion": discussion}}
    text = _strip_blocks(body, GITLAB_SUGGESTION) or body.strip()
    return Finding(str(note.get("id") or ""), _clean_path(path), line, text, fixes=tuple(fixes), meta=meta)


def from_gitlab(items: Iterable[Mapping[str, Any]]) -> List[Finding]:
    found = []
    for item in items:
        notes = item.get("notes")
        candidates = notes if isinstance(notes, list) else [item]
        for note in candidates:
            finding = _gitlab_note(note, item.get("id") if isinstance(notes, list) else None)
            if finding is not None:
                found.append(finding)
                break
    return found


def from_rdjson(document: Any) -> List[Finding]:
    diagnostics = document.get("diagnostics") if isinstance(document, Mapping) else document
    found = []
    for item in diagnostics or ():
        location = item.get("location") or {}
        line = ((location.get("range") or {}).get("start") or {}).get("line")
        path = location.get("path")
        if not path or not isinstance(line, int) or not item.get("message"):
            continue
        code = item.get("code") or {}
        meta = {"rule": code.get("value")} if code.get("value") else {}
        found.append(Finding("", _clean_path(path), line, item["message"], str(item.get("severity") or ""), meta=meta))
    return found


FORMATS = ("auto", "text", "json", "sarif", "github", "gitlab", "rdjson")


def _detect(data: Any) -> str:
    if isinstance(data, Mapping):
        if "runs" in data:
            return "sarif"
        if "diagnostics" in data:
            return "rdjson"
        return "json"
    items = list(data)
    head = next((item for item in items if isinstance(item, Mapping)), None)
    if head is None:
        return "json"
    if "notes" in head or ("position" in head and "body" in head):
        return "gitlab"
    if "body" in head and "path" in head and ("diff_hunk" in head or "line" in head or "original_line" in head):
        return "github"
    if "location" in head and "message" in head and isinstance(head.get("location"), Mapping):
        return "rdjson"
    return "json"


def _from_json(data: Any) -> List[Finding]:
    if isinstance(data, Mapping):
        if isinstance(data.get("findings"), list):
            return _from_json(data["findings"])
        if isinstance(data.get("comments"), list):
            return load_findings(data["comments"])
        return [from_mapping(data)]
    found = []
    for item in data:
        if isinstance(item, Finding):
            found.append(item)
        elif isinstance(item, str):
            parsed = parse_line(item)
            if parsed is None:
                raise ValueError(f"cannot read a finding from {item[:80]!r}")
            found.append(parsed)
        elif isinstance(item, Mapping):
            found.append(from_mapping(item))
        else:
            raise ValueError(f"cannot read a finding from {type(item).__name__}")
    return found


def _json_lines(text: str) -> Optional[List[Any]]:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        parsed = [json.loads(line) for line in lines]
    except ValueError:
        return None
    return parsed if all(isinstance(item, Mapping) for item in parsed) else None


def _with_ids(findings: Sequence[Finding]) -> List[Finding]:
    seen: Dict[str, int] = {}
    out = []
    for index, finding in enumerate(findings, start=1):
        ident = finding.id or f"finding-{index}"
        if ident in seen:
            seen[ident] += 1
            ident = f"{ident}-{seen[ident]}"
        else:
            seen[ident] = 1
        out.append(finding if ident == finding.id else replace(finding, id=ident))
    return out


def load_findings(data: Any, format: str = "auto") -> List[Finding]:
    if format not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    if data is None:
        return []
    if isinstance(data, Finding):
        return [data]
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("utf-8", errors="replace")
    if isinstance(data, str):
        if format == "text":
            return _with_ids(parse_text(data))
        try:
            data = json.loads(data)
        except ValueError:
            parsed = _json_lines(data)
            if parsed is None:
                if format != "auto":
                    raise ValueError(f"findings are not valid {format} JSON") from None
                return _with_ids(parse_text(data))
            data = parsed
    if not isinstance(data, Mapping):
        data = list(data)
    kind = _detect(data) if format == "auto" else format
    if kind == "sarif":
        found = from_sarif(data)
    elif kind == "github":
        found = from_github(data.get("comments") or [] if isinstance(data, Mapping) else data)
    elif kind == "gitlab":
        found = from_gitlab(data)
    elif kind == "rdjson":
        found = from_rdjson(data)
    elif kind == "text":
        found = parse_text("\n".join(str(item) for item in data))
    else:
        found = _from_json(data)
    return _with_ids(found)
