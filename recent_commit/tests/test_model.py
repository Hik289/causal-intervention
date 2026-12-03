import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from civer_adapter.cli import main
from civer_adapter.convert import convert, read_checkpoint
from civer_adapter.features import DEFAULT_CONTRACT, FindingStates
from civer_adapter.model import (
    Config,
    CritiqueModule,
    InterventionModule,
    VerifierModule,
    expected_shapes,
    gelu,
    select_findings,
)
from civer_adapter.scorer import CiverScorer
from civer_adapter.weights import ModelUnavailable, load_weights, write_model
from conftest import CONFIG, HashEncoder, make_model, random_arrays

REPO = Path(__file__).resolve().parents[2]


def rewrite_manifest(folder, **changes):
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(changes)
    path.write_text(json.dumps(manifest))


def test_weights_load_when_the_manifest_matches(model_dir):
    loaded = load_weights(model_dir)
    assert loaded.config.hidden == 32
    assert set(loaded.weights) == set(expected_shapes(loaded.config))
    assert loaded.manifest["needs_reviewer_logit"] is False


def test_a_missing_folder_is_unavailable(tmp_path):
    with pytest.raises(ModelUnavailable, match="no CIVER model"):
        load_weights(tmp_path)


def test_weights_built_for_another_feature_contract_are_refused(model_dir):
    rewrite_manifest(model_dir, feature_contract="something-else")
    with pytest.raises(ModelUnavailable, match="feature contract"):
        load_weights(model_dir)


def test_changed_weight_bytes_are_refused(model_dir):
    with (model_dir / "weights.npz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ModelUnavailable, match="sha256"):
        load_weights(model_dir)


def test_a_missing_or_misshapen_array_is_refused(tmp_path):
    arrays = random_arrays(CONFIG)
    arrays.pop("verifier.selection_head.bias")
    with pytest.raises(ModelUnavailable, match="differ"):
        write_model(tmp_path / "a", arrays, CONFIG)
    arrays = random_arrays(CONFIG)
    arrays["critique.scorer.8.weight"] = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ModelUnavailable, match="shape"):
        write_model(tmp_path / "b", arrays, CONFIG)


def test_a_pinned_encoder_file_that_changed_is_refused(tmp_path):
    source = tmp_path / "minilm"
    source.mkdir()
    (source / "model.onnx").write_bytes(b"onnx")
    (source / "tokenizer.json").write_text("{}")
    folder = make_model(tmp_path / "model", encoder_dir=source)
    load_weights(folder)
    (folder / "encoder" / "model.onnx").write_bytes(b"changed")
    with pytest.raises(ModelUnavailable, match="encoder/model.onnx"):
        load_weights(folder)


def test_a_folder_without_an_encoder_needs_one_passed_in(model_dir):
    with pytest.raises(ModelUnavailable, match="no encoder"):
        CiverScorer.load(model_dir)
    assert CiverScorer.load(model_dir, HashEncoder()).config.hidden == 32


def test_an_encoder_of_the_wrong_width_is_refused(model_dir):
    with pytest.raises(ModelUnavailable, match="384"):
        CiverScorer.load(model_dir, HashEncoder(dim=16))


def test_config_validation():
    with pytest.raises(ValueError, match="divisible"):
        Config.from_dict({**CONFIG, "hidden": 30})
    with pytest.raises(ValueError, match="temperature"):
        Config.from_dict({**CONFIG, "temperature": 0})
    anchored = Config.from_dict({**CONFIG, "condition_on_reviewer": False, "residual_logit_cap": None})
    assert anchored.needs_reviewer_logit and not anchored.condition_on_reviewer
    assert not Config.from_dict(CONFIG).needs_reviewer_logit


def test_gelu_is_the_exact_erf_form():
    values = np.array([-3.0, -1.0, 0.0, 0.5, 2.0], dtype=np.float32)
    expected = [0.5 * v * (1 + math.erf(v / math.sqrt(2))) for v in values]
    np.testing.assert_allclose(gelu(values), expected, rtol=1e-6, atol=1e-7)


def test_the_ranker_never_picks_a_masked_candidate(model_dir):
    loaded = load_weights(model_dir)
    ranker = InterventionModule(loaded.weights, loaded.config)
    rng = np.random.default_rng(1)
    context = rng.standard_normal((2, 32)).astype(np.float32)
    deltas = rng.standard_normal((2, 3, 384)).astype(np.float32)
    mask = np.array([[True, False, False], [False, True, True]])
    ranking = ranker(context, deltas, mask)
    assert ranking.selected[0] == 0 and ranking.selected[1] in (1, 2)
    assert ranking.probabilities[0, 1] == 0 and ranking.probabilities[1, 0] == 0
    with pytest.raises(ValueError):
        ranker(context, deltas, np.zeros((2, 3), dtype=bool))


def states(finding="the loop skips the last item", repairs=("a", "b"), **controls):
    return FindingStates(finding=finding, original="original code", repairs=tuple(repairs), **controls)


def test_verify_scores_every_state_and_picks_one_repair(model_dir):
    scorer = CiverScorer.load(model_dir, HashEncoder())
    result = scorer.verify(states(unrelated=("u1", None), rewrites=("r1", "r2"), rewritten_findings=(None, "renamed")))
    assert len(result.repair_scores) == 2 and result.chosen_repair in (0, 1)
    assert 0 <= result.probability <= 1 and 0 <= result.selection_probability <= 1
    assert math.isclose(sum(result.repair_ranking), 1, rel_tol=1e-5)
    assert (result.unrelated_score is None) == (result.chosen_repair == 1)
    assert result.rewrite_score is not None


def test_identical_states_give_zero_responses(model_dir):
    loaded = load_weights(model_dir)
    verifier = VerifierModule(loaded.weights, loaded.config)
    original = np.array([1.5], dtype=np.float32)
    same = np.full((1, 2), 1.5, dtype=np.float32)
    out = verifier(
        original,
        same,
        unrelated=same,
        rewrites=same,
        selected=np.array([0]),
        available=np.ones((1, 2, 3), dtype=bool),
    )
    assert out.repair_response[0] == 0 and out.unrelated_response[0] == 0 and out.rewrite_response[0] == 0


def test_verify_needs_a_repair_and_a_reviewer_logit_when_the_model_asks(tmp_path):
    scorer = CiverScorer.load(make_model(tmp_path / "plain"), HashEncoder())
    with pytest.raises(ValueError, match="repair"):
        scorer.verify(states(repairs=()))
    config = {**CONFIG, "condition_on_reviewer": True, "residual_logit_cap": 3.0, "use_measured_target_availability": False}
    anchored = CiverScorer.load(make_model(tmp_path / "anchored", config), HashEncoder())
    with pytest.raises(ValueError, match="logit"):
        anchored.verify(states())
    assert 0 <= anchored.verify(states(), reviewer_logit=0.3).probability <= 1


def test_select_drops_a_repeated_finding():
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    assert select_findings(np.array([0.9, 0.8, 0.7]), vectors) == [0, 2]
    assert select_findings(np.array([0.4, 0.3]), vectors[:2]) == []
    assert select_findings(np.array([0.9, 0.8, 0.7]), vectors, max_findings=1) == [0]


@pytest.fixture(scope="module")
def civic():
    torch = pytest.importorskip("torch")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    models = pytest.importorskip("civic.models")
    ranking = pytest.importorskip("civic.ranking")
    return torch, models, ranking


def torch_model(torch, models, config, seed=0):
    torch.manual_seed(seed)
    arguments = {key: value for key, value in config.items()}
    model = models.CIVER(**arguments).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    return model


VARIANTS = {
    "standard": dict(CONFIG, code_dim=24, critique_dim=24, paired_dim=24),
    "unpaired": dict(CONFIG, code_dim=24, critique_dim=24, paired_dim=None),
    "reviewer": dict(
        CONFIG,
        code_dim=24,
        critique_dim=24,
        paired_dim=24,
        condition_on_reviewer=True,
        residual_logit_cap=2.5,
        use_measured_target_availability=False,
    ),
    "anchored": dict(
        CONFIG,
        code_dim=24,
        critique_dim=24,
        paired_dim=24,
        condition_on_reviewer=False,
        residual_logit_cap=None,
        use_measured_target_availability=False,
    ),
}


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_the_numpy_modules_match_the_torch_model(civic, variant, tmp_path):
    torch, models, _ranking = civic
    config = VARIANTS[variant]
    model = torch_model(torch, models, config)
    write_model(tmp_path, {k: v.numpy() for k, v in model.state_dict().items()}, config)
    loaded = load_weights(tmp_path)
    rng = np.random.default_rng(2)
    batch, count, dim = 3, 4, 24

    def features(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    original, critique, transformed_critique = features(batch, dim), features(batch, dim), features(batch, dim)
    candidates, unrelated, transformed = features(batch, count, dim), features(batch, count, dim), features(batch, count, dim)
    pairs = {name: features(batch, count, dim) for name in ("candidates", "unrelated", "transformed")}
    pair_original = features(batch, dim)
    unrelated_mask = rng.random((batch, count)) > 0.4
    transformed_mask = rng.random((batch, count)) > 0.4
    reviewer = features(batch)
    paired = config["paired_dim"] is not None
    anchored = variant in ("reviewer", "anchored")
    inputs = dict(
        original=torch.tensor(original),
        critique=torch.tensor(critique),
        candidates=torch.tensor(candidates),
        unrelated=torch.tensor(unrelated),
        transformed=torch.tensor(transformed),
        transformed_critique=torch.tensor(transformed_critique),
        unrelated_available_mask=torch.tensor(unrelated_mask),
        transformed_available_mask=torch.tensor(transformed_mask),
    )
    if paired:
        inputs.update(
            pair_original=torch.tensor(pair_original),
            pair_candidates=torch.tensor(pairs["candidates"]),
            pair_unrelated=torch.tensor(pairs["unrelated"]),
            pair_transformed=torch.tensor(pairs["transformed"]),
        )
    if anchored:
        inputs["frozen_reviewer_logit"] = torch.tensor(reviewer)
    with torch.no_grad():
        expected = model(**inputs)

    critic = CritiqueModule(loaded.weights, loaded.config)

    def state_scores(states, finding, pair):
        flat = states.reshape(batch * count, dim)
        repeated = np.repeat(finding, count, axis=0)
        out = critic(flat, repeated, None if pair is None else pair.reshape(batch * count, dim))
        return out.score.reshape(batch, count)

    base = critic(original, critique, pair_original if paired else None)
    target = state_scores(candidates, critique, pairs["candidates"] if paired else None)
    unrel = state_scores(unrelated, critique, pairs["unrelated"] if paired else None)
    trans = state_scores(transformed, transformed_critique, pairs["transformed"] if paired else None)
    ranking = InterventionModule(loaded.weights, loaded.config)(
        base.representation, candidates - original[:, None], np.ones((batch, count), dtype=bool)
    )
    available = np.stack((np.ones((batch, count), dtype=bool), unrelated_mask, transformed_mask), axis=-1)
    verdict = VerifierModule(loaded.weights, loaded.config)(
        base.score,
        target,
        unrelated=unrel,
        rewrites=trans,
        selected=ranking.selected,
        available=available,
        reviewer_logit=reviewer if anchored else None,
    )
    tolerance = dict(rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(base.score, expected["original_score"].numpy(), **tolerance)
    np.testing.assert_allclose(target, expected["target_scores"].numpy(), **tolerance)
    np.testing.assert_allclose(unrel[unrelated_mask], expected["unrelated_scores"].numpy()[unrelated_mask], **tolerance)
    np.testing.assert_allclose(trans[transformed_mask], expected["transformed_scores"].numpy()[transformed_mask], **tolerance)
    np.testing.assert_allclose(ranking.probabilities, expected["ranking_probabilities"].numpy(), **tolerance)
    np.testing.assert_array_equal(ranking.selected, expected["selected_index"].numpy())
    np.testing.assert_allclose(verdict.validity_logit, expected["validity_logits"].numpy(), **tolerance)
    np.testing.assert_allclose(verdict.probability, expected["probability"].numpy(), **tolerance)
    np.testing.assert_allclose(verdict.selection_probability, expected["selection_probability"].numpy(), **tolerance)


def test_the_scorer_matches_the_torch_model_end_to_end(civic, tmp_path):
    torch, models, _ranking = civic
    config = dict(CONFIG)
    model = torch_model(torch, models, config, seed=3)
    write_model(tmp_path, {k: v.numpy() for k, v in model.state_dict().items()}, config)
    encoder = HashEncoder()
    scorer = CiverScorer.load(tmp_path, encoder)
    finding, renamed = "total ignores the discount", "total ignores the rebate"
    example = FindingStates(
        finding=finding,
        original="total = price * qty",
        repairs=("total = price * qty - discount", "total = (price - discount) * qty", "total = 0"),
        unrelated=("total = price * qty\nlog(total)", None, "total = price * qty  "),
        rewrites=("total = cost * qty", "total = cost * qty", None),
        rewritten_findings=(renamed, renamed, None),
    )
    result = scorer.verify(example)
    pair = DEFAULT_CONTRACT.pair

    def vec(texts):
        return torch.tensor(encoder.encode(texts))

    zero = "unused state"
    unrelated = [text or zero for text in example.unrelated]
    rewrites = [text or zero for text in example.rewrites]
    with torch.no_grad():
        expected = model(
            original=vec([example.original]),
            critique=vec([finding]),
            candidates=vec(list(example.repairs))[None],
            unrelated=vec(unrelated)[None],
            transformed=vec(rewrites)[None],
            transformed_critique=vec([renamed]),
            unrelated_available_mask=torch.tensor([[True, False, True]]),
            transformed_available_mask=torch.tensor([[True, True, False]]),
            pair_original=vec([pair(finding, example.original)]),
            pair_candidates=vec([pair(finding, code) for code in example.repairs])[None],
            pair_unrelated=vec([pair(finding, code) for code in unrelated])[None],
            pair_transformed=vec([pair(renamed, code) for code in rewrites])[None],
        )
    assert result.chosen_repair == int(expected["selected_index"][0])
    assert math.isclose(result.probability, float(expected["probability"][0]), rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(result.original_score, float(expected["original_score"][0]), rel_tol=1e-4, abs_tol=1e-4)
    np.testing.assert_allclose(result.repair_scores, expected["target_scores"][0].numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("count,lambda_size", [(9, 0.5), (12, 0.0), (25, 0.5), (30, 0.1)])
def test_selection_matches_the_reference_implementation(civic, count, lambda_size):
    torch, _models, ranking = civic
    rng = np.random.default_rng(count)
    probabilities = rng.random(count).astype(np.float32)
    vectors = rng.standard_normal((count, 8)).astype(np.float32)
    vectors[1] = vectors[0]
    expected = ranking.select_critiques(
        torch.tensor(probabilities),
        critique_features=torch.tensor(vectors),
        method="auto",
        lambda_size=lambda_size,
    )["indices"].tolist()
    assert select_findings(probabilities, vectors, lambda_size=lambda_size) == expected


def test_the_converter_reads_a_torch_checkpoint_without_torch(civic, tmp_path):
    torch, models, _ranking = civic
    config = dict(CONFIG)
    model = torch_model(torch, models, config, seed=4)
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint = tmp_path / "validation_selected.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "epoch": 7,
            "selection_key": (np.float64(0.71), 3),
            "validation": {"auroc": np.float32(0.7)},
            "args": {"output": Path("outputs/run")},
        },
        checkpoint,
    )
    manifest = convert(checkpoint, tmp_path / "model")
    loaded = load_weights(tmp_path / "model")
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(loaded.weights[name], value.numpy())
    assert manifest["source"]["epoch"] == 7 and manifest["source"]["file"] == checkpoint.name
    assert manifest["parameters"] == sum(value.numel() for value in model.state_dict().values())


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float64"])
def test_the_converter_reads_other_float_types(civic, tmp_path, dtype):
    torch, models, _ranking = civic
    config = dict(CONFIG)
    model = torch_model(torch, models, config, seed=5)
    kind = getattr(torch, dtype)
    state = {name: value.to(kind) for name, value in model.state_dict().items()}
    torch.save({"model": state, "config": config}, tmp_path / "half.pt")
    arrays, _saved = read_checkpoint(tmp_path / "half.pt")
    for name, value in state.items():
        np.testing.assert_array_equal(arrays[name], value.float().numpy())


def test_the_converter_never_runs_code_from_the_pickle(civic, tmp_path):
    torch, models, _ranking = civic
    marker = tmp_path / "ran"

    class Payload:
        def __reduce__(self):
            return (Path.write_text, (marker, "executed"))

    config = dict(CONFIG)
    model = torch_model(torch, models, config, seed=6)
    torch.save({"model": model.state_dict(), "config": config, "extra": Payload()}, tmp_path / "evil.pt")
    convert(tmp_path / "evil.pt", tmp_path / "model")
    assert not marker.exists()


def test_the_convert_command_writes_a_loadable_folder(civic, tmp_path, capsys):
    torch, models, _ranking = civic
    config = dict(CONFIG)
    model = torch_model(torch, models, config, seed=7)
    torch.save(model.state_dict(), tmp_path / "raw.pt")
    (tmp_path / "config.json").write_text(json.dumps({"config": config}))
    assert main(["convert", str(tmp_path / "raw.pt"), str(tmp_path / "model"), "--config", str(tmp_path / "config.json")]) == 0
    assert json.loads(capsys.readouterr().out)["feature_contract"] == DEFAULT_CONTRACT.name
    assert load_weights(tmp_path / "model").config.hidden == 32
