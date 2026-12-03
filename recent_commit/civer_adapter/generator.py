from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .findings import EditGroup, Finding, Fix
from .llm import as_chat_model, extract_json

WINDOW_LINES = 40
TOKEN = re.compile(r"\w+|[^\w\s]")
COMMENT_TEXT = re.compile(r"(#|//).*$", re.MULTILINE)
SYSTEM_PROMPT = (
    "You prepare a causal test of one code-review finding. Do not decide whether the finding is right. "
    "From the numbered code, write {k} different intervention groups. Each group has three edits; each edit replaces "
    "one contiguous range of the numbered lines with new lines.\n"
    "1. repair: the smallest change that removes the defect the finding describes, as if the finding were right.\n"
    "2. unrelated: a small change to another part of the code that leaves the claimed defect in place. It must not "
    "touch line {line} or the repair's lines, and it must change code, not only comments or whitespace.\n"
    "3. rewrite: lines around line {line} with local identifiers renamed and blank lines added or removed, behaviour "
    "unchanged; list the renames.\n"
    "Add no comments and change no tests. Reply with JSON only: "
    '{{"groups": [{{"repair": {{"start": 1, "end": 1, "replacement": "..."}}, '
    '"unrelated": {{"start": 1, "end": 1, "replacement": "..."}}, '
    '"rewrite": {{"start": 1, "end": 1, "replacement": "...", "renames": {{"old_name": "new_name"}}}}}}]}}'
)
USER_PROMPT = "Finding: {text}\nFile: {path}\nLine: {line}\n\nCode:\n{code}"


@dataclass(frozen=True)
class InterventionGroup:
    repair: str
    unrelated: Optional[str] = None
    rewrite: Optional[str] = None
    renames: Tuple[Tuple[str, str], ...] = ()


def apply_fix(source: str, start: int, end: int, replacement: str) -> str:
    lines = source.split("\n")
    new = replacement.split("\n") if replacement else []
    return "\n".join([*lines[: start - 1], *new, *lines[end:]])


def _lines(text: str, fix: Fix) -> str:
    return "\n".join(text.split("\n")[fix.start - 1 : fix.end])


def _shape(code: str) -> List[str]:
    return ["W" if token[0].isalnum() or token[0] == "_" else token for token in TOKEN.findall(code)]


def _code_only(code: str) -> List[str]:
    return TOKEN.findall(COMMENT_TEXT.sub("", code))


def _apply(source: str, fix: Optional[Fix], bounds: Tuple[int, int]) -> Optional[str]:
    if fix is None or not bounds[0] <= fix.start <= fix.end <= bounds[1]:
        return None
    edited = apply_fix(source, fix.start, fix.end, fix.replacement)
    return None if edited == source else edited


def make_group(
    source: str,
    line: int,
    repair: Fix,
    unrelated: Optional[Fix] = None,
    rewrite: Optional[Fix] = None,
    *,
    renames: Optional[Mapping[str, str]] = None,
    bounds: Optional[Tuple[int, int]] = None,
) -> Optional[InterventionGroup]:
    bounds = bounds or (1, source.count("\n") + 1)
    repaired = _apply(source, repair, bounds)
    if repaired is None:
        return None
    other = _apply(source, unrelated, bounds)
    if unrelated is not None and other is not None:
        overlaps = unrelated.start <= max(repair.end, line) and min(repair.start, line) <= unrelated.end
        if overlaps or _code_only(_lines(source, unrelated)) == _code_only(unrelated.replacement):
            other = None
    rewritten = _apply(source, rewrite, bounds)
    if rewrite is not None and rewritten is not None and _shape(_lines(source, rewrite)) != _shape(rewrite.replacement):
        rewritten = None
    pairs = tuple((old, new) for old, new in (renames or {}).items() if old and new) if rewritten else ()
    return InterventionGroup(repair=repaired, unrelated=other, rewrite=rewritten, renames=pairs)


def groups_from_finding(finding: Finding, source: str) -> List[InterventionGroup]:
    made = [
        make_group(source, finding.line, group.repair, group.unrelated, group.rewrite, renames=dict(group.renames))
        for group in finding.groups
    ]
    made += [make_group(source, finding.line, fix) for fix in finding.fixes]
    out: List[InterventionGroup] = []
    for group in made:
        if group is not None and all(group.repair != kept.repair for kept in out):
            out.append(group)
    return out


class StaticInterventions:
    def __init__(self, by_finding: Mapping[str, Sequence[InterventionGroup]]) -> None:
        self._by_finding = {key: list(value) for key, value in by_finding.items()}

    async def groups(self, finding: Finding, source: str, k: int) -> List[InterventionGroup]:
        return [group for group in self._by_finding.get(finding.id, []) if group.repair != source][:k]


def _fix(value: Any) -> Optional[Fix]:
    try:
        return Fix.parse(value)
    except (TypeError, ValueError):
        return None


class LLMInterventions:
    def __init__(
        self,
        llm: Any,
        *,
        window_lines: int = WINDOW_LINES,
        system_prompt: str = SYSTEM_PROMPT,
        user_prompt: str = USER_PROMPT,
    ) -> None:
        self._llm = as_chat_model(llm)
        if self._llm is None:
            raise ValueError("LLMInterventions needs an LLM")
        self._window_lines = window_lines
        self._system = system_prompt
        self._user = user_prompt

    def window(self, source: str, line: int) -> Tuple[int, int, str]:
        lines = source.split("\n")
        first = max(1, line - self._window_lines)
        last = min(len(lines), line + self._window_lines)
        numbered = "\n".join(f"{number}: {lines[number - 1]}" for number in range(first, last + 1))
        return first, last, numbered

    def prompts(self, finding: Finding, source: str, k: int) -> Tuple[str, str, Tuple[int, int]]:
        first, last, numbered = self.window(source, finding.line)
        system = self._system.format(k=k, line=finding.line)
        user = self._user.format(text=finding.text, path=finding.path, line=finding.line, code=numbered)
        return system, user, (first, last)

    async def groups(self, finding: Finding, source: str, k: int) -> List[InterventionGroup]:
        system, user, bounds = self.prompts(finding, source, k)
        reply = await self._llm.complete(system, user)
        return parse_groups(extract_json(reply), source, finding.line, bounds, k)


def parse_groups(data: Any, source: str, line: int, bounds: Tuple[int, int], k: int) -> List[InterventionGroup]:
    raw = data.get("groups") if isinstance(data, Mapping) else data
    out: List[InterventionGroup] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, Mapping):
            continue
        repair = _fix(item.get("repair"))
        if repair is None:
            continue
        rewrite = item.get("rewrite")
        renames = rewrite.get("renames") if isinstance(rewrite, Mapping) else None
        group = make_group(
            source,
            line,
            repair,
            _fix(item.get("unrelated")),
            _fix(rewrite),
            renames={str(a): str(b) for a, b in renames.items()} if isinstance(renames, Mapping) else None,
            bounds=bounds,
        )
        if group is not None and all(group.repair != kept.repair for kept in out):
            out.append(group)
    return out[:k]
