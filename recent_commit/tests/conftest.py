import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from civer_adapter.model import Config, expected_shapes
from civer_adapter.weights import write_model

DIM = 384
CONFIG = {
    "code_dim": DIM,
    "critique_dim": DIM,
    "paired_dim": DIM,
    "hidden": 32,
    "layers": 2,
    "heads": 4,
    "dropout": 0.1,
    "rank_hidden": 16,
    "verifier_hidden": 16,
    "temperature": 1.0,
}


def random_arrays(config, seed=0):
    rng = np.random.default_rng(seed)
    arrays = {
        name: (rng.standard_normal(shape) * 0.2).astype(np.float32)
        for name, shape in expected_shapes(Config.from_dict(config)).items()
    }
    for name in arrays:
        if name.endswith(("norm1.weight", "norm2.weight")):
            arrays[name] = (1 + rng.standard_normal(arrays[name].shape) * 0.05).astype(np.float32)
    return arrays


def make_model(folder, config=None, seed=0, **options):
    config = dict(config or CONFIG)
    write_model(folder, random_arrays(config, seed), config, **options)
    return folder


class HashEncoder:
    def __init__(self, dim=DIM):
        self.dim = dim
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
            vector = np.random.default_rng(seed).standard_normal(self.dim)
            rows.append(vector / np.linalg.norm(vector))
        return np.array(rows, dtype=np.float32).reshape(len(texts), self.dim)


@pytest.fixture
def model_dir(tmp_path):
    return make_model(tmp_path / "model")


@pytest.fixture
def encoder():
    return HashEncoder()
