from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .encoder import as_encoder
from .features import DEFAULT_CONTRACT, Contract, FindingStates
from .model import CritiqueModule, InterventionModule, VerifierModule, select_findings
from .weights import ModelUnavailable, LoadedWeights, load_weights


@dataclass(frozen=True)
class ScoreResult:
    original_score: float
    repair_scores: Tuple[float, ...]
    unrelated_score: Optional[float]
    rewrite_score: Optional[float]
    chosen_repair: int
    repair_ranking: Tuple[float, ...]
    probability: float
    selection_probability: float
    finding_vector: Tuple[float, ...]

    def summary(self) -> Dict[str, Any]:
        return {
            "original_score": round(self.original_score, 6),
            "repair_scores": [round(value, 6) for value in self.repair_scores],
            "unrelated_score": None if self.unrelated_score is None else round(self.unrelated_score, 6),
            "rewrite_score": None if self.rewrite_score is None else round(self.rewrite_score, 6),
            "chosen_repair": self.chosen_repair,
            "repair_ranking": [round(value, 6) for value in self.repair_ranking],
            "probability": round(self.probability, 6),
            "selection_probability": round(self.selection_probability, 6),
        }


class CiverScorer:
    def __init__(
        self,
        loaded: LoadedWeights,
        encoder: Any,
        *,
        code_encoder: Any = None,
        pair_encoder: Any = None,
        contract: Contract = DEFAULT_CONTRACT,
    ) -> None:
        self.config = loaded.config
        self.manifest = loaded.manifest
        self.contract = contract
        self._critique = CritiqueModule(loaded.weights, loaded.config)
        self._intervention = InterventionModule(loaded.weights, loaded.config)
        self._verifier = VerifierModule(loaded.weights, loaded.config)
        self._text_encoder = as_encoder(encoder)
        self._code_encoder = as_encoder(code_encoder) if code_encoder is not None else self._text_encoder
        self._pair_encoder = as_encoder(pair_encoder) if pair_encoder is not None else self._text_encoder

    @classmethod
    def load(
        cls,
        folder: Union[str, Path],
        encoder: Any = None,
        *,
        contract: Contract = DEFAULT_CONTRACT,
        **options: Any,
    ) -> CiverScorer:
        folder = Path(folder)
        loaded = load_weights(folder, contract)
        if encoder is None:
            onnx = folder / "encoder"
            if not (onnx / "model.onnx").is_file() or not (onnx / "tokenizer.json").is_file():
                raise ModelUnavailable(f"no encoder in {onnx}: add model.onnx and tokenizer.json or pass encoder=")
            from .encoder import SentenceEncoder

            try:
                encoder = SentenceEncoder.from_onnx(onnx)
            except ImportError as error:
                raise ModelUnavailable("the ONNX encoder needs onnxruntime: pip install onnxruntime") from error
        scorer = cls(loaded, encoder, contract=contract, **options)
        scorer.check()
        return scorer

    @property
    def needs_reviewer_logit(self) -> bool:
        return self.config.needs_reviewer_logit

    def info(self) -> Dict[str, Any]:
        return {
            "feature_contract": self.manifest.get("feature_contract"),
            "encoder": self.manifest.get("encoder"),
            "parameters": self.manifest.get("parameters"),
            "trained_languages": self.manifest.get("trained_languages"),
            "needs_reviewer_logit": self.needs_reviewer_logit,
        }

    def check(self) -> None:
        dims = (
            ("code", self._code_encoder, self.config.code_dim),
            ("finding", self._text_encoder, self.config.critique_dim),
            ("pair", self._pair_encoder, self.config.paired_dim),
        )
        for name, encoder, expected in dims:
            if expected is None:
                continue
            width = np.asarray(encoder.encode(["dimension check"])).shape[-1]
            if width != expected:
                raise ModelUnavailable(f"the {name} encoder gives {width} dimensions, the model needs {expected}")

    @staticmethod
    def _encode(encoder: Any, texts: Sequence[str], expected: int, name: str) -> np.ndarray:
        vectors = np.asarray(encoder.encode(list(texts)), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape != (len(texts), expected):
            raise ValueError(f"the {name} encoder gave shape {vectors.shape}, expected {(len(texts), expected)}")
        return vectors

    def verify(self, states: FindingStates, reviewer_logit: Optional[float] = None) -> ScoreResult:
        if not states.repairs:
            raise ValueError("CIVER needs at least one candidate repair")
        if self.needs_reviewer_logit and reviewer_logit is None:
            raise ValueError("this model needs the reviewer's logit for each finding")
        count = len(states.repairs)

        def control(values: Tuple[Optional[str], ...], index: int) -> Optional[str]:
            return values[index] if index < len(values) else None

        codes = [states.original, *states.repairs]
        findings = [states.finding] * len(codes)
        slots: Dict[Tuple[str, int], int] = {}
        for index in range(count):
            rewritten = control(states.rewritten_findings, index) or states.finding
            for kind, code, finding in (
                ("unrelated", control(states.unrelated, index), states.finding),
                ("rewrite", control(states.rewrites, index), rewritten),
            ):
                if code is not None:
                    slots[kind, index] = len(codes)
                    codes.append(code)
                    findings.append(finding)
        unique = sorted(set(findings))
        code_vecs = self._encode(self._code_encoder, codes, self.config.code_dim, "code")
        unique_vecs = self._encode(self._text_encoder, unique, self.config.critique_dim, "finding")
        position = {text: index for index, text in enumerate(unique)}
        finding_vecs = unique_vecs[[position[text] for text in findings]]
        pair_vecs = None
        if self.config.paired_dim is not None:
            pairs = [self.contract.pair(text, code) for text, code in zip(findings, codes)]
            pair_vecs = self._encode(self._pair_encoder, pairs, self.config.paired_dim, "pair")
        out = self._critique(code_vecs, finding_vecs, pair_vecs)
        original = out.score[0:1]
        repairs = out.score[1 : 1 + count][None, :]
        unrelated = np.zeros((1, count), dtype=np.float32)
        rewrites = np.zeros((1, count), dtype=np.float32)
        available = np.zeros((1, count, 3), dtype=np.bool_)
        available[..., 0] = True
        for (kind, index), slot in slots.items():
            target, column = (unrelated, 1) if kind == "unrelated" else (rewrites, 2)
            target[0, index] = out.score[slot]
            available[0, index, column] = True
        mask = np.ones((1, count), dtype=np.bool_)
        deltas = (code_vecs[1 : 1 + count] - code_vecs[0])[None]
        ranking = self._intervention(out.representation[0:1], deltas, mask)
        chosen = int(ranking.selected[0])
        logit = None if reviewer_logit is None else np.array([reviewer_logit], dtype=np.float32)
        verdict = self._verifier(
            original,
            repairs,
            unrelated=unrelated,
            rewrites=rewrites,
            selected=ranking.selected,
            available=available,
            reviewer_logit=logit,
        )
        return ScoreResult(
            original_score=float(original[0]),
            repair_scores=tuple(float(value) for value in repairs[0]),
            unrelated_score=float(unrelated[0, chosen]) if available[0, chosen, 1] else None,
            rewrite_score=float(rewrites[0, chosen]) if available[0, chosen, 2] else None,
            chosen_repair=chosen,
            repair_ranking=tuple(float(value) for value in ranking.probabilities[0]),
            probability=float(verdict.probability[0]),
            selection_probability=float(verdict.selection_probability[0]),
            finding_vector=tuple(float(value) for value in finding_vecs[0]),
        )

    @staticmethod
    def select(results: Sequence[ScoreResult], *, lambda_size: float = 0.5, lambda_red: float = 1.0) -> List[int]:
        if not results:
            return []
        probabilities = np.array([result.probability for result in results], dtype=np.float32)
        vectors = np.array([result.finding_vector for result in results], dtype=np.float32)
        return select_findings(probabilities, vectors, lambda_size=lambda_size, lambda_red=lambda_red)
