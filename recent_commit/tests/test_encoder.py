import json
import os
from pathlib import Path

import numpy as np
import pytest

from civer_adapter.encoder import (
    FunctionEncoder,
    SentenceEncoder,
    SentenceTransformersEncoder,
    WordPieceTokenizer,
    as_encoder,
)

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world", "!", "un", "##aff", "##able", "cafe", "def", "(", ")", ":", "x", "中", "文"]
TEXTS = [
    "def total(items):\n    return sum(i.price for i in items) - discount",
    "Café naïve résumé Ångström",
    "中文测试 mixed with English",
    "emoji \U0001f600 and symbols → ≤ ©",
    "Off-by-one: range(len(xs) - 1) skips the last element!!",
    "tabs\tand\nnewlines\r\nand non-breaking spaces",
    "URL https://example.com/a?b=c&d=e#frag",
    "x" * 150,
    "",
]


def snapshot():
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    found = sorted((home / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").glob("*/tokenizer.json"))
    if not found:
        pytest.skip("all-MiniLM-L6-v2 is not in the local Hugging Face cache")
    return found[0].parent


@pytest.fixture
def tiny(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(
        json.dumps(
            {
                "normalizer": {"type": "BertNormalizer", "lowercase": True, "strip_accents": None},
                "model": {"type": "WordPiece", "vocab": {token: index for index, token in enumerate(VOCAB)}},
            }
        )
    )
    return WordPieceTokenizer.from_file(path)


def test_the_tokenizer_lowercases_and_splits_punctuation(tiny):
    assert tiny.encode("Hello, World!") == [2, 4, 1, 5, 6, 3]


def test_the_tokenizer_splits_words_into_pieces_and_strips_accents(tiny):
    assert tiny.encode("unaffable CAFÉ") == [2, 7, 8, 9, 10, 3]
    assert tiny.encode("中文") == [2, 16, 17, 3]


def test_the_tokenizer_truncates_inside_cls_and_sep(tiny):
    assert tiny.encode("hello " * 10, max_tokens=4) == [2, 4, 4, 3]


def test_a_vocab_txt_works_too(tmp_path):
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(VOCAB) + "\n")
    assert WordPieceTokenizer.from_file(path).encode("def x():") == [2, 11, 15, 12, 13, 14, 3]


def test_the_sentence_encoder_pools_over_the_mask_and_normalizes(tiny):
    seen = []

    def run(ids, mask, types):
        seen.append(ids.shape)
        tokens = np.zeros(ids.shape + (3,), dtype=np.float32)
        tokens[..., 0] = ids
        tokens[..., 1] = 1
        return tokens

    encoder = SentenceEncoder(tiny, run, batch_size=2, normalize=False)
    vectors = encoder.encode(["hello", "hello world world", "x"])
    assert seen == [(2, 5), (1, 3)]
    np.testing.assert_allclose(vectors[0], [(2 + 4 + 3) / 3, 1, 0])
    np.testing.assert_allclose(vectors[2], [(2 + 15 + 3) / 3, 1, 0])
    unit = SentenceEncoder(tiny, run).encode(["hello"])
    assert np.isclose(np.linalg.norm(unit), 1)


def test_the_function_encoder_checks_its_output():
    encoder = FunctionEncoder(lambda texts: [[3.0, 4.0] for _ in texts])
    np.testing.assert_allclose(encoder.encode(["a", "b"]), [[0.6, 0.8], [0.6, 0.8]])
    with pytest.raises(ValueError):
        FunctionEncoder(lambda texts: [[1.0]]).encode(["a", "b"])
    assert isinstance(as_encoder(lambda texts: [[1.0] for _ in texts]), FunctionEncoder)
    with pytest.raises(TypeError):
        as_encoder(42)


def test_the_tokenizer_matches_hugging_face():
    tokenizers = pytest.importorskip("tokenizers")
    folder = snapshot()
    ours = WordPieceTokenizer.from_file(folder / "tokenizer.json")
    theirs = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
    theirs.no_truncation()
    theirs.no_padding()
    for text in TEXTS:
        assert ours.encode(text, 10**6) == theirs.encode(text).ids, text
    long = " ".join(TEXTS) * 20
    expected = theirs.encode(long).ids
    assert ours.encode(long, 256) == expected[:255] + [expected[-1]]


def test_the_encoder_matches_sentence_transformers(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    sentence_transformers = pytest.importorskip("sentence_transformers")
    folder = snapshot()
    if not (folder / "model.safetensors").exists() and not (folder / "pytorch_model.bin").exists():
        pytest.skip("the cached MiniLM has no weights")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    model = transformers.AutoModel.from_pretrained(str(folder)).eval()

    def run(ids, mask, types):
        with torch.no_grad():
            out = model(
                input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask), token_type_ids=torch.tensor(types)
            )
        return out.last_hidden_state.numpy()

    ours = SentenceEncoder(WordPieceTokenizer.from_file(folder / "tokenizer.json"), run, batch_size=4)
    reference = sentence_transformers.SentenceTransformer(str(folder), device="cpu")
    texts = [text or " " for text in TEXTS] + ["This is an example sentence"]
    expected = reference.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    vectors = ours.encode(texts)
    np.testing.assert_allclose(vectors, expected, atol=2e-5)
    np.testing.assert_allclose(vectors[-1][:5], [0.0677, 0.0635, 0.0487, 0.0793, 0.0374], atol=1e-4)
    np.testing.assert_allclose(SentenceTransformersEncoder(reference).encode(texts), expected, atol=1e-6)
