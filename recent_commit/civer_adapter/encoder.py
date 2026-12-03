from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

MAX_TOKENS = 256
CJK_RANGES = (
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0xF900, 0xFAFF),
    (0x2F800, 0x2FA1F),
)

Runner = Callable[[np.ndarray, np.ndarray, np.ndarray], Any]


def _is_punctuation(char: str) -> bool:
    code = ord(char)
    if 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126:
        return True
    return unicodedata.category(char).startswith("P")


def _is_control(char: str) -> bool:
    if char in "\t\n\r":
        return False
    return unicodedata.category(char).startswith("C")


def _is_whitespace(char: str) -> bool:
    return char in " \t\n\r" or unicodedata.category(char) in ("Zs", "Zl", "Zp")


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in CJK_RANGES)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


class WordPieceTokenizer:
    def __init__(
        self,
        vocab: Dict[str, int],
        *,
        lowercase: bool = True,
        strip_accents: Optional[bool] = None,
        clean_text: bool = True,
        handle_chinese_chars: bool = True,
        unk_token: str = "[UNK]",
        cls_token: str = "[CLS]",
        sep_token: str = "[SEP]",
        prefix: str = "##",
        max_word_chars: int = 100,
    ) -> None:
        self._vocab = vocab
        self._lowercase = lowercase
        self._strip_accents = lowercase if strip_accents is None else strip_accents
        self._clean_text = clean_text
        self._chinese = handle_chinese_chars
        self._prefix = prefix
        self._max_word_chars = max_word_chars
        self.unk_id = vocab[unk_token]
        self.cls_id = vocab[cls_token]
        self.sep_id = vocab[sep_token]

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> WordPieceTokenizer:
        path = Path(path)
        if path.suffix == ".txt":
            lines = path.read_text(encoding="utf-8").split("\n")
            return cls({token: index for index, token in enumerate(lines) if token})
        data = json.loads(path.read_text(encoding="utf-8"))
        model = data.get("model") or {}
        if model.get("type") != "WordPiece":
            raise ValueError("tokenizer.json is not a WordPiece tokenizer")
        normalizer = data.get("normalizer")
        if normalizer is not None and normalizer.get("type") != "BertNormalizer":
            raise ValueError("only BertNormalizer tokenizers are supported")
        options: Dict[str, Any] = {
            "lowercase": False,
            "strip_accents": False,
            "clean_text": False,
            "handle_chinese_chars": False,
        }
        if normalizer is not None:
            options = {
                "lowercase": bool(normalizer.get("lowercase", True)),
                "strip_accents": normalizer.get("strip_accents"),
                "clean_text": bool(normalizer.get("clean_text", True)),
                "handle_chinese_chars": bool(normalizer.get("handle_chinese_chars", True)),
            }
        post = data.get("post_processor") or {}
        if post.get("type") == "BertProcessing":
            options["cls_token"], options["sep_token"] = post["cls"][0], post["sep"][0]
        return cls(
            {str(token): int(index) for token, index in model["vocab"].items()},
            unk_token=model.get("unk_token", "[UNK]"),
            prefix=model.get("continuing_subword_prefix", "##"),
            max_word_chars=int(model.get("max_input_chars_per_word", 100)),
            **options,
        )

    def _normalize(self, text: str) -> str:
        if self._clean_text:
            text = "".join(
                " " if _is_whitespace(char) else char
                for char in text
                if not (ord(char) in (0, 0xFFFD) or _is_control(char))
            )
        if self._chinese:
            text = "".join(f" {char} " if _is_cjk(char) else char for char in text)
        if self._strip_accents:
            text = "".join(char for char in unicodedata.normalize("NFD", text) if unicodedata.category(char) != "Mn")
        if self._lowercase:
            text = "".join(char.lower() for char in text)
        return text

    def words(self, text: str) -> List[str]:
        words: List[str] = []
        for raw in self._normalize(text).split():
            current = ""
            for char in raw:
                if _is_punctuation(char):
                    if current:
                        words.append(current)
                    words.append(char)
                    current = ""
                else:
                    current += char
            if current:
                words.append(current)
        return words

    def _pieces(self, word: str) -> List[int]:
        if len(word) > self._max_word_chars:
            return [self.unk_id]
        pieces: List[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            found = None
            while start < end:
                piece = word[start:end] if start == 0 else self._prefix + word[start:end]
                if piece in self._vocab:
                    found = self._vocab[piece]
                    break
                end -= 1
            if found is None:
                return [self.unk_id]
            pieces.append(found)
            start = end
        return pieces

    def encode(self, text: str, max_tokens: int = MAX_TOKENS) -> List[int]:
        ids = [piece for word in self.words(text) for piece in self._pieces(word)]
        return [self.cls_id, *ids[: max(0, max_tokens - 2)], self.sep_id]


class SentenceEncoder:
    def __init__(
        self,
        tokenizer: WordPieceTokenizer,
        run: Runner,
        *,
        max_tokens: int = MAX_TOKENS,
        batch_size: int = 32,
        normalize: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self._run = run
        self._max_tokens = max_tokens
        self._batch_size = max(1, batch_size)
        self._normalize = normalize

    @classmethod
    def from_onnx(
        cls,
        folder: Union[str, Path],
        *,
        threads: int = 1,
        providers: Optional[Sequence[str]] = None,
        **options: Any,
    ) -> SentenceEncoder:
        import onnxruntime

        folder = Path(folder)
        tokenizer = WordPieceTokenizer.from_file(folder / "tokenizer.json")
        settings = onnxruntime.SessionOptions()
        settings.intra_op_num_threads = threads
        session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), settings, providers=list(providers or ["CPUExecutionProvider"])
        )
        names = {item.name for item in session.get_inputs()}

        def run(ids: np.ndarray, mask: np.ndarray, types: np.ndarray) -> np.ndarray:
            feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
            return np.asarray(session.run(None, {key: value for key, value in feeds.items() if key in names})[0])

        return cls(tokenizer, run, **options)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        batches = []
        for start in range(0, len(texts), self._batch_size):
            rows = [self.tokenizer.encode(text or " ", self._max_tokens) for text in texts[start : start + self._batch_size]]
            width = max(len(row) for row in rows)
            ids = np.zeros((len(rows), width), dtype=np.int64)
            mask = np.zeros((len(rows), width), dtype=np.int64)
            for index, row in enumerate(rows):
                ids[index, : len(row)] = row
                mask[index, : len(row)] = 1
            tokens = np.asarray(self._run(ids, mask, np.zeros_like(ids)), dtype=np.float32)
            weights = mask[..., None].astype(np.float32)
            batches.append((tokens * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9))
        vectors = np.concatenate(batches).astype(np.float32)
        return normalize_rows(vectors) if self._normalize else vectors


class SentenceTransformersEncoder:
    def __init__(self, model: Any = "sentence-transformers/all-MiniLM-L6-v2", *, normalize: bool = True, **options: Any) -> None:
        if isinstance(model, (str, os.PathLike)):
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(str(model), **options)
        self._model = model
        self._normalize = normalize

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        texts = [text or " " for text in texts]
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        vectors = np.asarray(vectors, dtype=np.float32).reshape(len(texts), -1)
        return normalize_rows(vectors) if self._normalize else vectors


class FunctionEncoder:
    def __init__(self, function: Callable[[List[str]], Any], *, normalize: bool = True) -> None:
        self._function = function
        self._normalize = normalize

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        texts = [text or " " for text in texts]
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = np.asarray(self._function(texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("an encoder function must return one vector per text")
        return normalize_rows(vectors) if self._normalize else vectors


def as_encoder(value: Any) -> Any:
    if hasattr(value, "encode") and callable(value.encode) and not isinstance(value, (str, bytes)):
        return value
    if isinstance(value, (str, os.PathLike)):
        folder = Path(value)
        if (folder / "model.onnx").is_file() and (folder / "tokenizer.json").is_file():
            return SentenceEncoder.from_onnx(folder)
        return SentenceTransformersEncoder(str(value))
    if callable(value):
        return FunctionEncoder(value)
    raise TypeError("an encoder is an object with encode(texts), a function, a model name or an ONNX folder")
