from __future__ import annotations

import collections
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .features import DEFAULT_CONTRACT, Contract
from .weights import DEFAULT_ENCODER, sha256, write_model

PathLike = Union[str, Path]
STORAGES = {
    "FloatStorage": np.dtype("float32"),
    "DoubleStorage": np.dtype("float64"),
    "HalfStorage": np.dtype("float16"),
    "BFloat16Storage": np.dtype("uint16"),
}
REBUILDERS = ("_rebuild_tensor", "_rebuild_tensor_v2")
PARAMETERS = ("_rebuild_parameter", "_rebuild_parameter_with_state")


class Inert:
    def __new__(cls, *args: Any, **kwargs: Any) -> Inert:
        return object.__new__(cls)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> Inert:
        return Inert()

    def __setstate__(self, state: Any) -> None:
        pass

    def __setitem__(self, key: Any, value: Any) -> None:
        pass

    def append(self, value: Any) -> None:
        pass

    def extend(self, values: Any) -> None:
        pass


class _Storage:
    def __init__(self, key: str, kind: Any, numel: int) -> None:
        self.key, self.kind, self.numel = key, kind, numel


class _Tensor:
    def __init__(self, storage: Any, offset: int, size: Sequence[int], stride: Sequence[int]) -> None:
        self.storage, self.offset, self.size, self.stride = storage, int(offset), tuple(size), tuple(stride)


def _rebuild_tensor(storage: Any, offset: int, size: Sequence[int], stride: Sequence[int], *_rest: Any) -> _Tensor:
    return _Tensor(storage, offset, size, stride)


def _rebuild_parameter(data: Any, *_rest: Any) -> Any:
    return data


class _Restricted(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name in REBUILDERS:
            return _rebuild_tensor
        if module == "torch._utils" and name in PARAMETERS:
            return _rebuild_parameter
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch" and name in STORAGES:
            return name
        return Inert

    def persistent_load(self, pid: Any) -> Any:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError("unsupported persistent id")
        _tag, kind, key, _location, numel = pid[:5]
        return _Storage(str(key), kind, int(numel))


def _contiguous(size: Sequence[int], stride: Sequence[int]) -> bool:
    expected = 1
    for dim, step in zip(reversed(size), reversed(stride)):
        if dim > 1 and step != expected:
            return False
        expected *= dim
    return True


def _array(archive: zipfile.ZipFile, root: str, name: str, tensor: Any, little: bool) -> np.ndarray:
    if not isinstance(tensor, _Tensor) or not isinstance(tensor.storage, _Storage):
        raise ValueError(f"{name} is not a tensor")
    kind = tensor.storage.kind
    if kind not in STORAGES:
        raise ValueError(f"{name}: unsupported storage {kind!r}")
    if not _contiguous(tensor.size, tensor.stride):
        raise ValueError(f"{name}: non-contiguous tensor")
    dtype = STORAGES[kind].newbyteorder("<" if little else ">")
    raw = np.frombuffer(archive.read(f"{root}/data/{tensor.storage.key}"), dtype=dtype)
    count = int(np.prod(tensor.size)) if tensor.size else 1
    values = raw[tensor.offset : tensor.offset + count]
    if kind == "BFloat16Storage":
        values = (values.astype(np.uint32) << 16).view(np.float32)
    return values.reshape(tensor.size).astype(np.float32)


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    return None


def read_checkpoint(checkpoint: PathLike) -> Tuple[Dict[str, np.ndarray], Any]:
    checkpoint = Path(checkpoint)
    if not zipfile.is_zipfile(checkpoint):
        raise ValueError("only zip-format torch checkpoints (torch >= 1.6) are supported")
    with zipfile.ZipFile(checkpoint) as archive:
        pickled = next((name for name in archive.namelist() if name.endswith("/data.pkl")), None)
        if pickled is None:
            raise ValueError("no data.pkl in the checkpoint")
        root = pickled.rsplit("/", 1)[0]
        order = f"{root}/byteorder"
        little = archive.read(order).decode().strip() != "big" if order in archive.namelist() else True
        with archive.open(pickled) as stream:
            saved = _Restricted(stream).load()
        state = saved.get("model") if isinstance(saved, Mapping) and "model" in saved else saved
        if not isinstance(state, Mapping):
            raise ValueError("the checkpoint holds no state dict")
        arrays = {str(name): _array(archive, root, str(name), tensor, little) for name, tensor in state.items()}
    return arrays, saved


def convert(
    checkpoint: PathLike,
    out_dir: PathLike,
    encoder_dir: Optional[PathLike] = None,
    *,
    config: Optional[Mapping[str, Any]] = None,
    contract: Contract = DEFAULT_CONTRACT,
    encoder: str = DEFAULT_ENCODER,
    languages: Sequence[str] = ("python",),
) -> Dict[str, Any]:
    arrays, saved = read_checkpoint(checkpoint)
    stored = saved.get("config") if isinstance(saved, Mapping) else None
    chosen = config if config is not None else _plain(stored)
    if not isinstance(chosen, Mapping):
        raise ValueError("the checkpoint has no plain config: pass config=")
    meta = saved if isinstance(saved, Mapping) else {}
    source = {
        "file": Path(checkpoint).name,
        "sha256": sha256(checkpoint),
        "epoch": _plain(meta.get("epoch")),
        "selection": _plain(meta.get("selection")),
        "source_checkpoint_sha256": _plain(meta.get("source_checkpoint_sha256")),
    }
    return write_model(
        out_dir,
        arrays,
        dict(chosen),
        contract=contract,
        encoder=encoder,
        encoder_dir=encoder_dir,
        source=source,
        languages=languages,
    )


def load_config(path: Optional[PathLike]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("the config file must hold a JSON object")
    return data.get("config", data) if isinstance(data.get("config"), dict) else data
