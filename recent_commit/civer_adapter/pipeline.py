from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .aio import call, run_sync
from .features import DEFAULT_CONTRACT, Contract
from .findings import Finding, load_findings
from .generator import InterventionGroup, LLMInterventions, groups_from_finding
from .interventions import build_states, distractors_for
from .model import select_findings
from .report import Report, Verdict
from .scorer import CiverScorer
from .sources import as_source, read_from

DEFAULT_THRESHOLD = 0.5
DEFAULT_K = 4
DEFAULT_LANGUAGES: Optional[Tuple[str, ...]] = (".py",)


class NoGenerator(Exception):
    pass


def threshold_at_recall(probabilities: Sequence[float], labels: Sequence[bool], target_recall: float) -> float:
    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must have the same length")
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in (0, 1]")
    positives = sorted((p for p, y in zip(probabilities, labels) if y), reverse=True)
    if not positives:
        raise ValueError("labels need at least one true finding")
    keep = min(len(positives), max(1, math.ceil(target_recall * len(positives) - 1e-9)))
    return float(positives[keep - 1])


def _languages(value: Any) -> Optional[Tuple[str, ...]]:
    if value is None or value == "*" or value == ["*"]:
        return None
    items = [value] if isinstance(value, str) else list(value)
    return tuple(item.lower() if item.startswith(".") else "." + item.lower() for item in items)


@dataclass(frozen=True)
class ReviewConfig:
    threshold: float = DEFAULT_THRESHOLD
    k: int = DEFAULT_K
    dedupe: bool = False
    languages: Optional[Tuple[str, ...]] = DEFAULT_LANGUAGES
    concurrency: int = 4
    timeout: Optional[float] = 120.0
    lambda_red: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise ValueError("k must be a positive integer")
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError("timeout must be positive")
        object.__setattr__(self, "languages", _languages(self.languages))

    def updated(self, **changes: Any) -> ReviewConfig:
        known = {item.name for item in fields(self)}
        unknown = set(changes) - known
        if unknown:
            raise TypeError(f"unknown review options: {', '.join(sorted(unknown))}")
        return replace(self, **{key: value for key, value in changes.items() if value is not None})


class CausalReview:
    def __init__(
        self,
        scorer: CiverScorer,
        llm: Any = None,
        config: Optional[ReviewConfig] = None,
        *,
        generator: Any = None,
        **options: Any,
    ) -> None:
        self.scorer = scorer
        self.config = (config or ReviewConfig()).updated(**options)
        self._generator = generator if generator is not None else (LLMInterventions(llm) if llm is not None else None)

    @classmethod
    def from_model_dir(
        cls,
        folder: Union[str, Path],
        llm: Any = None,
        *,
        encoder: Any = None,
        contract: Contract = DEFAULT_CONTRACT,
        config: Optional[ReviewConfig] = None,
        generator: Any = None,
        **options: Any,
    ) -> CausalReview:
        scorer = CiverScorer.load(folder, encoder, contract=contract)
        return cls(scorer, llm, config, generator=generator, **options)

    @property
    def model_info(self) -> Dict[str, Any]:
        return self.scorer.info()

    def run(self, findings: Any, source: Any = None, **options: Any) -> Report:
        return run_sync(self.arun(findings, source, **options))

    def run_app(self, adapter: Any, event: Any, **options: Any) -> Any:
        return run_sync(self.arun_app(adapter, event, **options))

    async def arun_app(self, adapter: Any, event: Any, **options: Any) -> Any:
        merged = {**((await call(adapter.options, event)) or {}), **options}
        findings = await call(adapter.findings, event)
        report = await self.arun(findings, adapter.source(event), **merged)
        return await call(adapter.publish, event, report)

    async def arun(self, findings: Any, source: Any = None, *, format: str = "auto", **options: Any) -> Report:
        config = self.config.updated(**options)
        items = load_findings(findings, format)
        provider = as_source(source)
        verdicts: Dict[str, Verdict] = {}
        checked: List[Finding] = []
        for finding in items:
            if config.languages is not None and finding.suffix not in config.languages:
                kind = finding.suffix or "files without an extension"
                verdicts[finding.id] = Verdict(finding, "not_checked", f"{kind} is not enabled for this model")
            elif self.scorer.needs_reviewer_logit and finding.reviewer_logit is None:
                verdicts[finding.id] = Verdict(finding, "not_checked", "this model needs the reviewer's logit")
            else:
                checked.append(finding)
        sources = await self._read(provider, sorted({finding.path for finding in checked}))
        for finding in checked:
            if finding.path not in sources:
                verdicts[finding.id] = Verdict(finding, "not_checked", "file not found")
        ready = [finding for finding in checked if finding.id not in verdicts]
        groups = await self._generate(ready, sources, config, verdicts)
        scored = await asyncio.to_thread(self._score, ready, sources, groups, config, verdicts)
        verdicts.update(scored)
        return Report(tuple(verdicts[finding.id] for finding in items), config.threshold, self.model_info)

    async def _read(self, provider: Any, paths: Sequence[str]) -> Dict[str, str]:
        texts = await asyncio.gather(*(read_from(provider, path) for path in paths), return_exceptions=True)
        return {path: text for path, text in zip(paths, texts) if isinstance(text, str)}

    async def _generate(
        self,
        findings: Sequence[Finding],
        sources: Mapping[str, str],
        config: ReviewConfig,
        verdicts: Dict[str, Verdict],
    ) -> Dict[str, List[InterventionGroup]]:
        semaphore = asyncio.Semaphore(config.concurrency)

        async def one(finding: Finding) -> List[InterventionGroup]:
            source = sources[finding.path]
            own = groups_from_finding(finding, source)
            if own:
                return own[: config.k]
            if self._generator is None:
                if finding.fixes or finding.groups:
                    return []
                raise NoGenerator()
            async with semaphore:
                made = self._generator.groups(finding, source, config.k)
                return list(await (asyncio.wait_for(made, config.timeout) if config.timeout else made))

        answers = await asyncio.gather(*(one(finding) for finding in findings), return_exceptions=True)
        groups: Dict[str, List[InterventionGroup]] = {}
        for finding, answer in zip(findings, answers):
            if isinstance(answer, NoGenerator):
                verdicts[finding.id] = Verdict(finding, "not_checked", "no candidate repair: add fixes or configure an llm")
            elif isinstance(answer, asyncio.TimeoutError):
                verdicts[finding.id] = Verdict(finding, "not_checked", "the intervention generator timed out")
            elif isinstance(answer, BaseException):
                message = f"{type(answer).__name__}: {answer}"[:300]
                verdicts[finding.id] = Verdict(finding, "not_checked", f"the intervention generator failed ({message})")
            else:
                groups[finding.id] = answer
        return groups

    def _score(
        self,
        findings: Sequence[Finding],
        sources: Mapping[str, str],
        groups: Mapping[str, List[InterventionGroup]],
        config: ReviewConfig,
        verdicts: Mapping[str, Verdict],
    ) -> Dict[str, Verdict]:
        out: Dict[str, Verdict] = {}
        kept: List[Tuple[Finding, Any]] = []
        for finding in findings:
            if finding.id in verdicts:
                continue
            source = sources[finding.path]
            states = build_states(
                finding,
                source,
                groups.get(finding.id, []),
                distractors_for(finding, findings, groups),
                self.scorer.contract,
            )
            if states is None:
                out[finding.id] = Verdict(finding, "not_checked", "no repair could be written")
                continue
            try:
                result = self.scorer.verify(states, finding.reviewer_logit)
            except ValueError as error:
                out[finding.id] = Verdict(finding, "not_checked", f"scoring failed ({error})")
                continue
            held = result.probability < config.threshold
            reason = (
                f"validity {result.probability:.2f} < {config.threshold:.2f}"
                if held
                else f"validity {result.probability:.2f}"
            )
            out[finding.id] = Verdict(
                finding,
                "false_positive" if held else "kept",
                reason,
                result.probability,
                states.repairs[result.chosen_repair],
                states.original,
                result,
            )
            if not held:
                kept.append((finding, result))
        if config.dedupe and len(kept) > 1:
            keep = set(
                select_findings(
                    np.array([result.probability for _finding, result in kept], dtype=np.float32),
                    np.array([result.finding_vector for _finding, result in kept], dtype=np.float32),
                    lambda_size=0.0,
                    lambda_red=config.lambda_red,
                )
            )
            for index, (finding, _result) in enumerate(kept):
                if index not in keep:
                    out[finding.id] = replace(out[finding.id], status="duplicate", reason="near-duplicate of a kept finding")
        return out
