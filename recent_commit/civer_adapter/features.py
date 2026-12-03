from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass(frozen=True)
class Contract:
    name: str = "civer-pooled-minilm-v0"
    context_lines: int = 3
    max_code_chars: int = 6000
    pair_template: str = "{finding}\n{code}"

    def pair(self, finding: str, code: str) -> str:
        return self.pair_template.format(finding=finding, code=code)


DEFAULT_CONTRACT = Contract()


@dataclass(frozen=True)
class LineSpan:
    start: int
    end: int

    @classmethod
    def around(cls, changed: Sequence[int], line_count: int, context: int = DEFAULT_CONTRACT.context_lines) -> LineSpan:
        if not changed:
            raise ValueError("a code window needs at least one changed line")
        return cls(max(0, min(changed) - context), min(line_count, max(changed) + context + 1))


def code_window(source: str, span: LineSpan, limit: int = DEFAULT_CONTRACT.max_code_chars) -> str:
    lines = source.split("\n")
    return "\n".join(lines[span.start : max(span.start + 1, span.end)])[:limit]


@dataclass(frozen=True)
class FindingStates:
    finding: str
    original: str
    repairs: Tuple[str, ...]
    unrelated: Tuple[Optional[str], ...] = ()
    rewrites: Tuple[Optional[str], ...] = ()
    rewritten_findings: Tuple[Optional[str], ...] = ()
