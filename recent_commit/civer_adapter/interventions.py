from __future__ import annotations

import difflib
import re
from typing import List, Mapping, Optional, Sequence, Tuple

from .features import DEFAULT_CONTRACT, Contract, FindingStates, LineSpan, code_window
from .findings import Finding
from .generator import InterventionGroup

RENAMES = (
    (r"\bi\b", "idx"),
    (r"\bj\b", "jdx"),
    (r"\bx\b", "val"),
    (r"\btmp\b", "temp"),
    (r"\bres\b", "result"),
    (r"\bret\b", "retval"),
    (r"\bbuf\b", "buffer"),
    (r"\bn\b", "count"),
    (r"\bs\b", "text"),
    (r"\bobj\b", "instance"),
)
LINE_MARKERS = {
    ".py": "#",
    ".rb": "#",
    ".sh": "#",
    ".r": "#",
    ".pl": "#",
    ".js": "//",
    ".jsx": "//",
    ".mjs": "//",
    ".ts": "//",
    ".tsx": "//",
    ".go": "//",
    ".java": "//",
    ".kt": "//",
    ".scala": "//",
    ".swift": "//",
    ".rs": "//",
    ".c": "//",
    ".h": "//",
    ".cc": "//",
    ".cpp": "//",
    ".hpp": "//",
    ".cs": "//",
    ".php": "//",
    ".dart": "//",
    ".sql": "--",
    ".lua": "--",
    ".hs": "--",
}


def rename(text: str) -> str:
    for pattern, replacement in RENAMES:
        text = re.sub(pattern, replacement, text)
    return text


def rewrite(code: str, path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    return f"{LINE_MARKERS.get(suffix, '#')} refactored\n{rename(code)}"


def changed_lines(old: str, new: str) -> List[int]:
    lines: List[int] = []
    matcher = difflib.SequenceMatcher(a=old.split("\n"), b=new.split("\n"), autojunk=False)
    for tag, start, end, _new_start, _new_end in matcher.get_opcodes():
        if tag != "equal":
            lines.extend(range(start, max(end, start + 1)))
    return lines


def _map_boundary(opcodes: Sequence[Tuple[str, int, int, int, int]], position: int, *, end: bool) -> int:
    for tag, start, stop, new_start, new_stop in opcodes:
        if tag == "equal" and start <= position <= stop:
            return new_start + position - start
        if start <= position < stop or start == stop == position:
            return new_stop if end else new_start
    return opcodes[-1][4] if opcodes else position


def _window(source: str, edited: str, span: LineSpan, limit: int) -> str:
    old, new = source.split("\n"), edited.split("\n")
    opcodes = difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()
    first = _map_boundary(opcodes, span.start, end=False)
    last = _map_boundary(opcodes, span.end, end=True)
    return "\n".join(new[first : max(first + 1, last)])[:limit]


def apply_renames(text: str, renames: Sequence[Tuple[str, str]]) -> str:
    for old, new in renames:
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
    return text


def build_states(
    finding: Finding,
    source: str,
    groups: Sequence[InterventionGroup],
    distractors: Sequence[str] = (),
    contract: Contract = DEFAULT_CONTRACT,
) -> Optional[FindingStates]:
    real = [group for group in groups if group.repair != source]
    if not real:
        return None
    limit = contract.max_code_chars
    line_count = source.count("\n") + 1
    own_line = finding.line - 1
    marked = {own_line}
    for group in real:
        marked |= set(changed_lines(source, group.repair))
        if group.unrelated is not None:
            marked |= set(changed_lines(source, group.unrelated))
    inside = [line for line in sorted(marked) if 0 <= line < line_count] or [0]
    span = LineSpan.around(inside, line_count, contract.context_lines)
    original = code_window(source, span, limit)
    repairs: List[str] = []
    unrelated: List[Optional[str]] = []
    rewrites: List[Optional[str]] = []
    rewritten: List[Optional[str]] = []
    for group in real:
        own = set(changed_lines(source, group.repair)) | {own_line}
        control = None
        for candidate in [*([group.unrelated] if group.unrelated else []), *distractors]:
            window = _window(source, candidate, span, limit)
            if window != original and not set(changed_lines(source, candidate)) & own:
                control = window
                break
        repairs.append(_window(source, group.repair, span, limit))
        unrelated.append(control)
        model_rewrite = _window(source, group.rewrite, span, limit) if group.rewrite else None
        if model_rewrite is not None and model_rewrite != original:
            rewrites.append(model_rewrite)
            rewritten.append(apply_renames(finding.text, group.renames))
        else:
            rewrites.append(rewrite(original, finding.path))
            rewritten.append(rename(finding.text))
    return FindingStates(
        finding=finding.text,
        original=original,
        repairs=tuple(repairs),
        unrelated=tuple(unrelated),
        rewrites=tuple(rewrites),
        rewritten_findings=tuple(rewritten),
    )


def distractors_for(
    finding: Finding, findings: Sequence[Finding], groups: Mapping[str, Sequence[InterventionGroup]]
) -> List[str]:
    return [
        groups[other.id][0].repair
        for other in findings
        if other.id != finding.id and other.path == finding.path and groups.get(other.id)
    ]
