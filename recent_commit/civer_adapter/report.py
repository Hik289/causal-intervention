from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from .findings import Finding
from .scorer import ScoreResult

STATUSES = ("kept", "false_positive", "duplicate", "not_checked")
HELD = ("false_positive", "duplicate")
LABELS = {
    "kept": "Kept",
    "false_positive": "Held: likely false positive",
    "duplicate": "Held: near-duplicate",
    "not_checked": "Not checked",
}
OUTPUTS = ("json", "markdown", "sarif", "github", "lines")
SARIF_LEVELS = {
    "blocker": "error",
    "critical": "error",
    "high": "error",
    "major": "error",
    "error": "error",
    "security": "error",
    "bug": "error",
    "medium": "warning",
    "moderate": "warning",
    "warning": "warning",
    "low": "note",
    "minor": "note",
    "info": "note",
    "information": "note",
    "note": "note",
    "nit": "note",
    "nitpick": "note",
    "suggestion": "note",
}
TOOL_NAME = "civer-adapter"
PAPER_URI = "https://arxiv.org/abs/2610.36010"


@dataclass(frozen=True)
class Verdict:
    finding: Finding
    status: str
    reason: str
    probability: Optional[float] = None
    repair: Optional[str] = None
    original: Optional[str] = None
    result: Optional[ScoreResult] = field(default=None, compare=False)

    @property
    def kept(self) -> bool:
        return self.status == "kept"

    @property
    def held(self) -> bool:
        return self.status in HELD

    def to_dict(self, evidence: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.finding.id,
            "status": self.status,
            "reason": self.reason,
            "probability": None if self.probability is None else round(self.probability, 6),
            "finding": self.finding.to_dict(),
        }
        if evidence:
            out["repair"] = self.repair
            out["original"] = self.original
            out["scores"] = self.result.summary() if self.result is not None else None
        return out


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _level(severity: str) -> str:
    return SARIF_LEVELS.get(severity.lower(), "warning")


@dataclass(frozen=True)
class Report:
    verdicts: Tuple[Verdict, ...]
    threshold: float
    model: Mapping[str, Any] = field(default_factory=dict)

    @property
    def kept(self) -> List[Verdict]:
        return [verdict for verdict in self.verdicts if verdict.kept]

    @property
    def held(self) -> List[Verdict]:
        return [verdict for verdict in self.verdicts if verdict.held]

    @property
    def unchecked(self) -> List[Verdict]:
        return [verdict for verdict in self.verdicts if verdict.status == "not_checked"]

    def counts(self) -> Dict[str, int]:
        return {status: sum(verdict.status == status for verdict in self.verdicts) for status in STATUSES}

    def to_dict(self, evidence: bool = True) -> Dict[str, Any]:
        return {
            "correct": [verdict.finding.to_dict() for verdict in self.kept],
            "held": [
                {"id": verdict.finding.id, "status": verdict.status, "reason": verdict.reason, "probability": verdict.probability}
                for verdict in self.verdicts
                if not verdict.kept
            ],
            "details": [verdict.to_dict(evidence) for verdict in self.verdicts],
            "summary": {"threshold": self.threshold, "total": len(self.verdicts), **self.counts()},
            "model": dict(self.model),
        }

    def headline(self) -> str:
        return (
            f"CIVER causal review: {len(self.kept)} of {len(self.verdicts)} findings kept, "
            f"{len(self.held)} held, {len(self.unchecked)} not checked (threshold {self.threshold:.2f})"
        )

    def to_markdown(self, evidence: bool = False) -> str:
        lines = [f"**{self.headline()}**", ""]
        if not self.verdicts:
            return "\n".join(lines).rstrip() + "\n"
        lines += ["| Status | Location | Finding | Validity |", "| --- | --- | --- | --- |"]
        for status in STATUSES:
            for verdict in self.verdicts:
                if verdict.status != status:
                    continue
                finding = verdict.finding
                score = "" if verdict.probability is None else f"{verdict.probability:.2f}"
                text = _cell(f"{finding.severity} — {finding.text}" if finding.severity else finding.text)
                reason = "" if verdict.kept else f" ({_cell(verdict.reason)})"
                lines.append(f"| {LABELS[status]} | `{_cell(finding.location)}` | {text}{reason} | {score} |")
        if evidence:
            for verdict in self.kept:
                if verdict.repair is None:
                    continue
                lines += [
                    "",
                    f"<details><summary>Tested repair for {verdict.finding.location}</summary>",
                    "",
                    "```",
                    verdict.repair,
                    "```",
                    "</details>",
                ]
        return "\n".join(lines) + "\n"

    def to_sarif(self, include_held: bool = True) -> Dict[str, Any]:
        rules: Dict[str, Dict[str, Any]] = {}
        results = []
        for verdict in self.verdicts:
            if verdict.held and not include_held:
                continue
            finding = verdict.finding
            rule = str(finding.meta.get("rule") or "civer/finding")
            rules.setdefault(rule, {"id": rule})
            result: Dict[str, Any] = {
                "ruleId": rule,
                "level": _level(finding.severity),
                "message": {"text": finding.text},
                "locations": [
                    {"physicalLocation": {"artifactLocation": {"uri": finding.path}, "region": {"startLine": finding.line}}}
                ],
                "properties": {"civer": {"status": verdict.status, "reason": verdict.reason, "probability": verdict.probability}},
            }
            if verdict.held:
                result["suppressions"] = [{"kind": "external", "status": "accepted", "justification": verdict.reason}]
            results.append(result)
        return {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {"driver": {"name": TOOL_NAME, "informationUri": PAPER_URI, "rules": list(rules.values())}},
                    "results": results,
                }
            ],
        }

    def to_github_review(self, *, include_unchecked: bool = False, event: str = "COMMENT") -> Dict[str, Any]:
        comments = []
        for verdict in self.verdicts:
            if not (verdict.kept or include_unchecked and verdict.status == "not_checked"):
                continue
            finding = verdict.finding
            note = "not checked" if verdict.probability is None else f"validity {verdict.probability:.2f}"
            comments.append(
                {"path": finding.path, "line": finding.line, "side": "RIGHT", "body": f"{finding.text}\n\n_CIVER: {note}_"}
            )
        return {"event": event, "body": self.to_markdown(), "comments": comments}

    def to_lines(self) -> str:
        lines = []
        for verdict in self.kept:
            finding = verdict.finding
            if finding.raw:
                lines.append(finding.raw)
            elif finding.severity:
                lines.append(f"{finding.location} — {finding.severity} — {finding.text}")
            else:
                lines.append(f"{finding.location} — {finding.text}")
        return "\n".join(lines) + ("\n" if lines else "")

    def render(self, output: str = "json", **options: Any) -> Union[Dict[str, Any], str]:
        if output == "json":
            return self.to_dict(**options)
        if output == "markdown":
            return self.to_markdown(**options)
        if output == "sarif":
            return self.to_sarif(**options)
        if output == "github":
            return self.to_github_review(**options)
        if output == "lines":
            return self.to_lines()
        raise ValueError(f"output must be one of {', '.join(OUTPUTS)}")
