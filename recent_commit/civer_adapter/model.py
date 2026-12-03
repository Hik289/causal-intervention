from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.special import erf as _scipy_erf
except ImportError:
    _scipy_erf = None

LAYER_NORM_EPS = 1e-5
EXACT_SELECTION_LIMIT = 18
REVIEWER_KEYS = ("condition_on_reviewer", "residual_logit_cap", "use_measured_target_availability")

Weights = Dict[str, np.ndarray]

_vector_erf = np.vectorize(math.erf, otypes=[np.float64])


def _erf(values: np.ndarray) -> np.ndarray:
    if _scipy_erf is not None:
        return np.asarray(_scipy_erf(values.astype(np.float64)), dtype=np.float32)
    return _vector_erf(values).astype(np.float32)


def gelu(values: np.ndarray) -> np.ndarray:
    return (0.5 * values * (1.0 + _erf(values / np.float32(math.sqrt(2.0))))).astype(np.float32)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return (0.5 * (1.0 + np.tanh(0.5 * values))).astype(np.float32)


def softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - values.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=axis, keepdims=True)).astype(np.float32)


def _linear(weights: Weights, name: str, values: np.ndarray) -> np.ndarray:
    return (values @ weights[f"{name}.weight"].T + weights[f"{name}.bias"]).astype(np.float32)


def _layer_norm(weights: Weights, name: str, values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=-1, keepdims=True)
    variance = values.var(axis=-1, keepdims=True)
    normed = (values - mean) / np.sqrt(variance + LAYER_NORM_EPS)
    return (normed * weights[f"{name}.weight"] + weights[f"{name}.bias"]).astype(np.float32)


def _positive_int(config: Mapping[str, object], key: str, default: Optional[int] = None) -> int:
    value = config.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"config {key} must be a positive integer")
    return value


@dataclass(frozen=True)
class Config:
    code_dim: int
    critique_dim: int
    paired_dim: Optional[int] = None
    hidden: int = 128
    layers: int = 2
    heads: int = 4
    rank_hidden: int = 128
    verifier_hidden: int = 128
    temperature: float = 1.0
    condition_on_reviewer: bool = False
    residual_logit_cap: Optional[float] = None
    reviewer_anchored: bool = False

    @property
    def needs_reviewer_logit(self) -> bool:
        return self.condition_on_reviewer or self.reviewer_anchored

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> Config:
        if not isinstance(config, Mapping):
            raise ValueError("config must be an object")
        temperature = config.get("temperature", 1.0)
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not temperature > 0:
            raise ValueError("config temperature must be a positive number")
        cap = config.get("residual_logit_cap")
        if cap is not None and (
            not isinstance(cap, (int, float)) or isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0
        ):
            raise ValueError("config residual_logit_cap must be a positive number")
        hidden, heads = _positive_int(config, "hidden", 128), _positive_int(config, "heads", 4)
        if hidden < 2 or hidden % heads:
            raise ValueError("config hidden must be at least two and divisible by heads")
        paired = config.get("paired_dim")
        return cls(
            code_dim=_positive_int(config, "code_dim"),
            critique_dim=_positive_int(config, "critique_dim"),
            paired_dim=None if paired is None else _positive_int(config, "paired_dim"),
            hidden=hidden,
            layers=_positive_int(config, "layers", 2),
            heads=heads,
            rank_hidden=_positive_int(config, "rank_hidden", 128),
            verifier_hidden=_positive_int(config, "verifier_hidden", 128),
            temperature=float(temperature),
            condition_on_reviewer=bool(config.get("condition_on_reviewer", False)),
            residual_logit_cap=None if cap is None else float(cap),
            reviewer_anchored=any(key in config for key in REVIEWER_KEYS),
        )


def expected_shapes(config: Config) -> Dict[str, Tuple[int, ...]]:
    hidden, verifier = config.hidden, config.verifier_hidden
    shapes: Dict[str, Tuple[int, ...]] = {
        "critique.type_embedding": (3, hidden),
        "critique.code_projection.weight": (hidden, config.code_dim),
        "critique.code_projection.bias": (hidden,),
        "critique.critique_projection.weight": (hidden, config.critique_dim),
        "critique.critique_projection.bias": (hidden,),
        "critique.location_head.weight": (1, hidden),
        "critique.location_head.bias": (1,),
        "critique.support_head.weight": (1, hidden),
        "critique.support_head.bias": (1,),
        "critique.scorer.0.weight": (hidden, hidden),
        "critique.scorer.0.bias": (hidden,),
        "critique.scorer.3.weight": (hidden, hidden),
        "critique.scorer.3.bias": (hidden,),
        "critique.scorer.6.weight": (hidden // 2, hidden),
        "critique.scorer.6.bias": (hidden // 2,),
        "critique.scorer.8.weight": (1, hidden // 2),
        "critique.scorer.8.bias": (1,),
        "intervention.net.0.weight": (config.rank_hidden, hidden + config.code_dim),
        "intervention.net.0.bias": (config.rank_hidden,),
        "intervention.net.2.weight": (1, config.rank_hidden),
        "intervention.net.2.bias": (1,),
        "verifier.response_encoder.0.weight": (verifier, 6),
        "verifier.response_encoder.0.bias": (verifier,),
        "verifier.network.0.weight": (verifier, 7 + 2 * verifier + 2 * int(config.condition_on_reviewer)),
        "verifier.network.0.bias": (verifier,),
        "verifier.network.2.weight": (verifier, verifier),
        "verifier.network.2.bias": (verifier,),
        "verifier.validity_head.weight": (1, verifier),
        "verifier.validity_head.bias": (1,),
        "verifier.selection_head.weight": (1, verifier),
        "verifier.selection_head.bias": (1,),
    }
    if config.paired_dim is not None:
        shapes["critique.paired_projection.weight"] = (hidden, config.paired_dim)
        shapes["critique.paired_projection.bias"] = (hidden,)
    for index in range(config.layers):
        prefix = f"critique.cross_attention.layers.{index}"
        shapes.update(
            {
                f"{prefix}.self_attn.in_proj_weight": (3 * hidden, hidden),
                f"{prefix}.self_attn.in_proj_bias": (3 * hidden,),
                f"{prefix}.self_attn.out_proj.weight": (hidden, hidden),
                f"{prefix}.self_attn.out_proj.bias": (hidden,),
                f"{prefix}.linear1.weight": (2 * hidden, hidden),
                f"{prefix}.linear1.bias": (2 * hidden,),
                f"{prefix}.linear2.weight": (hidden, 2 * hidden),
                f"{prefix}.linear2.bias": (hidden,),
                f"{prefix}.norm1.weight": (hidden,),
                f"{prefix}.norm1.bias": (hidden,),
                f"{prefix}.norm2.weight": (hidden,),
                f"{prefix}.norm2.bias": (hidden,),
            }
        )
    return shapes


@dataclass(frozen=True)
class CritiqueOutput:
    score: np.ndarray
    representation: np.ndarray


class CritiqueModule:
    def __init__(self, weights: Weights, config: Config) -> None:
        self._w = weights
        self._config = config

    def _attention(self, prefix: str, tokens: np.ndarray) -> np.ndarray:
        batch, length, hidden = tokens.shape
        heads = self._config.heads
        size = hidden // heads
        qkv = tokens @ self._w[f"{prefix}.in_proj_weight"].T + self._w[f"{prefix}.in_proj_bias"]
        query, key, value = np.split(qkv, 3, axis=-1)

        def split(part: np.ndarray) -> np.ndarray:
            return part.reshape(batch, length, heads, size).transpose(0, 2, 1, 3)

        scores = split(query) @ split(key).transpose(0, 1, 3, 2) / np.float32(math.sqrt(size))
        mixed = softmax(scores) @ split(value)
        merged = mixed.transpose(0, 2, 1, 3).reshape(batch, length, hidden)
        return _linear(self._w, f"{prefix}.out_proj", merged)

    def _layer(self, index: int, tokens: np.ndarray) -> np.ndarray:
        prefix = f"critique.cross_attention.layers.{index}"
        tokens = _layer_norm(self._w, f"{prefix}.norm1", tokens + self._attention(f"{prefix}.self_attn", tokens))
        feed = _linear(self._w, f"{prefix}.linear2", gelu(_linear(self._w, f"{prefix}.linear1", tokens)))
        return _layer_norm(self._w, f"{prefix}.norm2", tokens + feed)

    def __call__(self, code: np.ndarray, finding: np.ndarray, paired: Optional[np.ndarray] = None) -> CritiqueOutput:
        types = self._w["critique.type_embedding"]
        parts = [
            _linear(self._w, "critique.code_projection", code) + types[0],
            _linear(self._w, "critique.critique_projection", finding) + types[1],
        ]
        if self._config.paired_dim is not None:
            if paired is None:
                raise ValueError("this model needs paired code-finding features")
            parts.append(_linear(self._w, "critique.paired_projection", paired) + types[2])
        tokens = np.stack(parts, axis=1).astype(np.float32)
        for index in range(self._config.layers):
            tokens = self._layer(index, tokens)
        code_token = tokens[:, 0]
        representation = ((tokens.mean(axis=1) + 2 * code_token) / 3).astype(np.float32)
        hidden = gelu(_linear(self._w, "critique.scorer.0", representation))
        hidden = gelu(_linear(self._w, "critique.scorer.3", hidden))
        hidden = gelu(_linear(self._w, "critique.scorer.6", hidden))
        score = _linear(self._w, "critique.scorer.8", hidden)[:, 0]
        return CritiqueOutput(score=score, representation=representation)


@dataclass(frozen=True)
class Ranking:
    logits: np.ndarray
    probabilities: np.ndarray
    selected: np.ndarray


class InterventionModule:
    def __init__(self, weights: Weights, config: Config) -> None:
        self._w = weights
        self._config = config

    def __call__(self, context: np.ndarray, deltas: np.ndarray, mask: np.ndarray) -> Ranking:
        if not mask.any(axis=-1).all():
            raise ValueError("each finding needs at least one candidate repair")
        expanded = np.broadcast_to(context[:, None, :], (deltas.shape[0], deltas.shape[1], context.shape[-1]))
        features = np.concatenate((expanded, deltas), axis=-1).astype(np.float32)
        hidden = gelu(_linear(self._w, "intervention.net.0", features))
        logits = _linear(self._w, "intervention.net.2", hidden)[..., 0]
        logits = np.where(mask, logits, -np.inf).astype(np.float32)
        probabilities = softmax(logits / np.float32(self._config.temperature))
        return Ranking(logits=logits, probabilities=probabilities, selected=logits.argmax(axis=-1))


@dataclass(frozen=True)
class Verification:
    validity_logit: np.ndarray
    probability: np.ndarray
    selection_probability: np.ndarray
    repair_response: np.ndarray
    unrelated_response: np.ndarray
    rewrite_response: np.ndarray


class VerifierModule:
    def __init__(self, weights: Weights, config: Config) -> None:
        self._w = weights
        self._config = config

    def __call__(
        self,
        original: np.ndarray,
        repairs: np.ndarray,
        *,
        unrelated: np.ndarray,
        rewrites: np.ndarray,
        selected: np.ndarray,
        available: np.ndarray,
        reviewer_logit: Optional[np.ndarray] = None,
    ) -> Verification:
        if self._config.condition_on_reviewer and reviewer_logit is None:
            raise ValueError("this model needs the reviewer's logit for each finding")
        raw = np.stack(
            (original[:, None] - repairs, original[:, None] - unrelated, original[:, None] - rewrites), axis=-1
        )
        responses = np.where(available, raw, 0).astype(np.float32)
        flags = available.astype(np.float32)
        encoded = gelu(_linear(self._w, "verifier.response_encoder.0", np.concatenate((responses, flags), axis=-1)))
        one_hot = np.zeros(repairs.shape, dtype=np.float32)
        one_hot[np.arange(repairs.shape[0]), selected] = 1
        weights = one_hot[..., None]
        selected_responses = (weights * responses).sum(axis=1)
        selected_flags = (weights * flags).sum(axis=1)
        selected_context = (weights * encoded).sum(axis=1)
        candidate_mask = available[..., 0:1].astype(np.float32)
        pooled = (encoded * candidate_mask).sum(axis=1) / np.maximum(candidate_mask.sum(axis=1), 1)
        parts = [original[:, None], selected_responses, selected_flags, selected_context, pooled]
        if self._config.condition_on_reviewer:
            parts += [reviewer_logit[:, None], sigmoid(reviewer_logit)[:, None]]
        inputs = np.concatenate(parts, axis=-1).astype(np.float32)
        hidden = gelu(_linear(self._w, "verifier.network.2", gelu(_linear(self._w, "verifier.network.0", inputs))))
        correction = _linear(self._w, "verifier.validity_head", hidden)[:, 0]
        cap = self._config.residual_logit_cap
        if cap is not None:
            correction = (np.float32(2.0 * cap / math.pi) * np.arctan(correction)).astype(np.float32)
        logit = correction if reviewer_logit is None else (reviewer_logit + correction).astype(np.float32)
        gate = logit + _linear(self._w, "verifier.selection_head", hidden)[:, 0]
        return Verification(
            validity_logit=logit,
            probability=sigmoid(logit),
            selection_probability=sigmoid(gate),
            repair_response=selected_responses[:, 0],
            unrelated_response=selected_responses[:, 1],
            rewrite_response=selected_responses[:, 2],
        )


def _greedy(scores: Sequence[float], penalties: Sequence[Sequence[float]], limit: int) -> List[int]:
    chosen: List[int] = []
    remaining = set(range(len(scores)))

    def gain(index: int) -> float:
        return scores[index] - sum(penalties[index][other] for other in chosen)

    while remaining and len(chosen) < limit:
        index = max(remaining, key=lambda i: (gain(i), -i))
        if gain(index) <= 0:
            break
        chosen.append(index)
        remaining.remove(index)
    return sorted(chosen)


def _exact(scores: Sequence[float], penalties: Sequence[Sequence[float]], limit: int) -> List[int]:
    count = len(scores)
    best: List[int] = []
    best_value = 0.0
    suffix = [0.0] * (count + 1)
    for index in range(count - 1, -1, -1):
        suffix[index] = suffix[index + 1] + max(0.0, scores[index])

    def search(index: int, current: List[int], value: float) -> None:
        nonlocal best, best_value
        if value > best_value:
            best, best_value = list(current), value
        if index == count or len(current) >= limit or value + suffix[index] <= best_value:
            return
        step = scores[index] - sum(penalties[index][other] for other in current)
        if step > 0:
            current.append(index)
            search(index + 1, current, value + step)
            current.pop()
        search(index + 1, current, value)

    search(0, [], 0.0)
    return sorted(best)


def select_findings(
    probabilities: np.ndarray,
    vectors: np.ndarray,
    *,
    lambda_size: float = 0.5,
    lambda_red: float = 1.0,
    max_findings: Optional[int] = None,
    method: str = "auto",
    exact_limit: int = EXACT_SELECTION_LIMIT,
) -> List[int]:
    probabilities = np.asarray(probabilities, dtype=np.float32)
    count = probabilities.shape[0]
    if count == 0:
        return []
    if method not in ("auto", "exact", "greedy"):
        raise ValueError("method must be 'auto', 'exact' or 'greedy'")
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    unit = vectors / np.maximum(norms, 1e-12)
    penalties = (lambda_red * np.clip(unit @ unit.T, 0, 1)).tolist()
    scores = (probabilities - lambda_size).tolist()
    limit = count if max_findings is None else max(0, min(int(max_findings), count))
    if method == "greedy" or (method == "auto" and count > exact_limit):
        return _greedy(scores, penalties, limit)
    return _exact(scores, penalties, limit)
