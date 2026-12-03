from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np

from .features import DEFAULT_CONTRACT, Contract
from .model import Config, Weights, expected_shapes

MANIFEST_FORMAT = 1
MODEL_NAME = "civer"
DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_FILES = ("model.onnx", "tokenizer.json")

PathLike = Union[str, Path]


class ModelUnavailable(Exception):
    pass


@dataclass(frozen=True)
class LoadedWeights:
    config: Config
    weights: Weights
    manifest: Dict[str, Any]


def sha256(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_arrays(weights: Mapping[str, np.ndarray], config: Config) -> None:
    expected = expected_shapes(config)
    if set(weights) != set(expected):
        difference = sorted(set(weights) ^ set(expected))
        raise ModelUnavailable(f"weights differ from the config: {difference[:5]}")
    wrong = [name for name, shape in expected.items() if tuple(weights[name].shape) != shape]
    if wrong:
        raise ModelUnavailable(f"weights have the wrong shape: {wrong[:5]}")


def load_weights(folder: PathLike, contract: Contract = DEFAULT_CONTRACT) -> LoadedWeights:
    folder = Path(folder)
    manifest_path, weights_path = folder / "manifest.json", folder / "weights.npz"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise ModelUnavailable(f"no CIVER model in {folder}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ModelUnavailable(f"manifest.json cannot be read: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("format") != MANIFEST_FORMAT or manifest.get("model") != MODEL_NAME:
        raise ModelUnavailable("manifest.json is not a CIVER manifest of a known format")
    if manifest.get("feature_contract") != contract.name:
        raise ModelUnavailable(
            f"weights expect feature contract {manifest.get('feature_contract')!r}, not {contract.name!r}"
        )
    if sha256(weights_path) != manifest.get("weights_sha256"):
        raise ModelUnavailable("weights.npz does not match the manifest's sha256")
    pins = manifest.get("encoder_sha256") or {}
    if not isinstance(pins, dict):
        raise ModelUnavailable("manifest encoder_sha256 must be an object")
    for name, digest in pins.items():
        path = folder / "encoder" / str(name)
        if Path(str(name)).name != name or not path.is_file() or sha256(path) != digest:
            raise ModelUnavailable(f"encoder/{name} is missing or does not match the manifest")
    try:
        config = Config.from_dict(manifest["config"])
    except (KeyError, TypeError, ValueError) as error:
        raise ModelUnavailable(f"manifest config: {error}") from error
    try:
        with np.load(weights_path, allow_pickle=False) as saved:
            weights = {name: saved[name].astype(np.float32) for name in saved.files}
    except (OSError, ValueError) as error:
        raise ModelUnavailable(f"weights.npz cannot be read: {error}") from error
    check_arrays(weights, config)
    return LoadedWeights(config=config, weights=weights, manifest=manifest)


def write_model(
    folder: PathLike,
    arrays: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    *,
    contract: Contract = DEFAULT_CONTRACT,
    encoder: str = DEFAULT_ENCODER,
    encoder_dir: Optional[PathLike] = None,
    source: Optional[Mapping[str, Any]] = None,
    languages: Sequence[str] = ("python",),
) -> Dict[str, Any]:
    parsed = Config.from_dict(config)
    weights = {name: np.asarray(value, dtype=np.float32) for name, value in arrays.items()}
    check_arrays(weights, parsed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    weights_path = folder / "weights.npz"
    np.savez(weights_path, **weights)
    manifest: Dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "model": MODEL_NAME,
        "config": dict(config),
        "parameters": int(sum(value.size for value in weights.values())),
        "source": dict(source or {}),
        "weights_sha256": sha256(weights_path),
        "feature_contract": contract.name,
        "encoder": encoder,
        "trained_languages": list(languages),
        "needs_reviewer_logit": parsed.needs_reviewer_logit,
    }
    if encoder_dir is not None:
        target = folder / "encoder"
        target.mkdir(exist_ok=True)
        manifest["encoder_sha256"] = {}
        for name in ENCODER_FILES:
            shutil.copyfile(Path(encoder_dir) / name, target / name)
            manifest["encoder_sha256"][name] = sha256(target / name)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
