# CIVER adapter (recent commit)

`civer_adapter` brings CIVER's causal verification of code-review findings into any app. Review bots, IDE plugins, CI checks, code-review dashboards and LLM reviewers produce findings; the adapter checks each one with the three trained modules and tells the app which findings to show, which to hold as likely false positives, and which are near-duplicates.

It runs the trained modules in numpy, so an app needs no PyTorch at run time. The sentence encoder runs on onnxruntime or sentence-transformers, and the intervention generator is whatever LLM the app already uses. The LLM writes test edits only; it never judges a finding.

## How it works

1. **Findings in.** Reviewer lines, JSON objects, SARIF, GitHub or GitLab review comments, or reviewdog diagnostics become `Finding` objects.
2. **Code in.** The reviewed revision of each file comes from a dict, a folder, a git ref, or a function of the app.
3. **Interventions.** For each finding, the LLM writes up to K groups: a targeted repair, an unrelated modification and a semantics-preserving rewrite. Fixes that arrive with a finding (GitHub and GitLab suggestions, SARIF fixes, `fixes` in JSON) are used instead. Missing controls fall back to another finding's repair or to the repository's rename transform, and are never faked.
4. **Scoring.** Every program state is encoded; $F_\theta$ scores the finding on each state, $R_\phi$ picks the repair, and $G_\psi$ returns the validity probability. Optional Eq. 8 selection marks near-duplicates.
5. **Results out.** Each finding is `kept`, `false_positive`, `duplicate` or `not_checked`, with its reason, probability, the tested repair and the original code window, as JSON, Markdown, SARIF, a GitHub review or plain lines.

## Install

```bash
pip install ./recent_commit
pip install "./recent_commit[onnx]"
pip install "./recent_commit[openai]"
```

The base install needs numpy only. `onnx` adds onnxruntime for the bundled MiniLM encoder; `openai`, `anthropic` and `sentence-transformers` add optional clients.

## Model folder

```text
civer-model/manifest.json        config, feature contract, sha256 of every file
civer-model/weights.npz          F_theta, R_phi and G_psi as float32 arrays
civer-model/encoder/model.onnx   sentence-transformers/all-MiniLM-L6-v2
civer-model/encoder/tokenizer.json
```

Build it from a checkpoint trained with this repository (`scripts/train_full.py` or `scripts/train_finding_filter.py`). The converter reads the checkpoint with a restricted unpickler that only rebuilds tensors, so it needs no torch and runs no code from the file:

```bash
python -m civer_adapter convert outputs/joint/validation_selected.pt civer-model --encoder-dir minilm-onnx/
python -m civer_adapter check --model civer-model
```

`minilm-onnx/` holds `model.onnx` and `tokenizer.json` of sentence-transformers/all-MiniLM-L6-v2; its Hugging Face repository ships `onnx/model.onnx`. Without an ONNX encoder, pass `encoder="sentence-transformers/all-MiniLM-L6-v2"` or any function that embeds a list of texts. Loading refuses a folder whose manifest, sha256, feature contract, array names or shapes, or encoder width do not match, and raises `ModelUnavailable`, so the app can fall back to its usual flow.

## Quick start

```python
from civer_adapter import CausalReview, OpenAIChat

review = CausalReview.from_model_dir("civer-model", llm=OpenAIChat(model="<your-model>"))
report = review.run(
    findings="app/cart.py:3 — high — the loop skips the last item — iterate over all items",
    source="path/to/checkout",
)
print(report.to_markdown())
for verdict in report.verdicts:
    print(verdict.finding.location, verdict.status, verdict.probability)
```

`run` has an async twin, `arun`, for apps that already run an event loop.

## Ports

| Port | What the app can pass |
| --- | --- |
| Findings | `Finding` objects; dicts with `file`/`path`, `line`, `text`/`body`/`message`; lines `path:LINE — severity — problem — fix` or `path:LINE:COL: message`; SARIF 2.1.0; GitHub pull-request review comments; GitLab merge-request discussions; reviewdog rdjson or rdjsonl. `format="auto"` detects the shape |
| Code | a dict of files, a folder, `GitSource(repo, ref)`, an object with `read(path)`, or a sync or async function of the path |
| LLM | a function `(system, user) -> str` or `(prompt) -> str`, sync or async; an object with `complete(system, user)`; `OpenAIChat` for OpenAI-compatible servers; `AnthropicChat`; or `"openai:<model>"` and `"anthropic:<model>"` |
| Encoder | the ONNX folder in the model, `SentenceTransformersEncoder`, or any function from texts to vectors |
| Output | `report.to_dict()`, `to_markdown()`, `to_sarif()`, `to_github_review()`, `to_lines()` |
| Transport | Python, an `AppAdapter`, the command line, an HTTP server, an ASGI app or a WSGI app |

## Write an adapter for your app

An adapter tells CIVER where the findings and the code of one event come from and what to do with the result:

```python
from civer_adapter import AppAdapter, CausalReview


class MyApp(AppAdapter):
    def findings(self, event):
        return event["comments"]

    def read_file(self, event, path):
        return my_storage.read(event["commit"], path)

    def publish(self, event, report):
        my_app.post_summary(event["pull_request"], report.to_markdown())
        return [verdict.finding.id for verdict in report.kept]


review = CausalReview.from_model_dir("civer-model", llm=my_llm)
review.run_app(MyApp(), event)
```

`findings`, `read_file`, `options` and `publish` may be async. `options(event)` can return per-event settings such as `threshold`, and `source(event)` can return a whole source instead of `read_file`. `examples/custom_adapter.py` is a complete example.

## HTTP, ASGI and WSGI

Apps in any language can call the adapter as a service:

```bash
python -m civer_adapter serve --model civer-model --llm openai:<your-model> --port 8080
curl -s localhost:8080/v1/review -d @recent_commit/examples/request.json
```

A request carries `findings` (any supported format, with an optional `format`), the reviewed `files`, and optional `threshold`, `k`, `dedupe`, `languages`, and `output` (`json`, `markdown`, `sarif`, `github` or `lines`). A server reads local repositories (`repo` and `ref`) only when it was started with `--root`, and only under that folder. `GET /health` reports the loaded model.

Inside an existing Python web app:

```python
from fastapi import FastAPI
from civer_adapter import asgi_app

app = FastAPI()
app.mount("/civer", asgi_app(review))
```

`wsgi_app(review)` gives the same endpoint to Flask, Django or gunicorn, and `handle(review, payload)` is the plain function behind all of them.

## Command line

```bash
python -m civer_adapter review recent_commit/examples/request.json --model civer-model --output markdown
python -m civer_adapter review request.json --model civer-model --llm anthropic:<your-model> --output sarif
```

Without `--llm`, each finding needs its own `fixes` or `groups`.

## Statuses

| Status | Meaning |
| --- | --- |
| `kept` | $G_\psi$'s validity probability is at or above the threshold |
| `false_positive` | below the threshold: held, never deleted |
| `duplicate` | with `dedupe`, a near-duplicate of a kept finding under Eq. 8 |
| `not_checked` | the language is not enabled, the file was not found, no repair could be written, the generator failed or timed out, or the model needs a reviewer logit the finding lacks |

## Settings

| Setting | Default | Notes |
| --- | --- | --- |
| `threshold` | 0.5 | Not calibrated. Set it from labelled findings of your app with `threshold_at_recall(probabilities, labels, 0.9)` |
| `k` | 4 | Intervention groups per finding |
| `dedupe` | `False` | Eq. 8 redundancy penalty over kept findings |
| `languages` | `(".py",)` | The released recipe trains on Python; `"*"` checks every file |
| `concurrency` | 4 | Parallel LLM calls |
| `timeout` | 120 s | Per LLM call |

Checkpoints from `scripts/train_finding_filter.py` also read the frozen reviewer's logit: pass `reviewer_logit`, or `confidence` as a probability, with each finding.

## Feature contract

The weights expect the features they were trained on. The default contract, `civer-pooled-minilm-v0`, is one pooled, L2-normalised 384-dimension all-MiniLM-L6-v2 vector per text; a code window of the changed lines with three lines around them, at most 6,000 characters, cut on the same span in every program state; and the pair text `"{finding}\n{code}"`. If your feature archive used another recipe, pass a `Contract` with its settings and a new name, and convert the checkpoint with the same contract so the loader can match them.

## Tests

```bash
cd recent_commit
pip install -e ".[test]"
python -m pytest -q
```

The tests use small random weights with the real parameter names. With torch installed, they also check that the numpy modules, the selection and the converter match `civic/models.py` and `civic/ranking.py`; with all-MiniLM-L6-v2 in the local Hugging Face cache, they check the tokenizer and the encoder against Hugging Face and sentence-transformers.

## Layout

| File | Holds |
| --- | --- |
| `civer_adapter/pipeline.py` | `CausalReview`, `ReviewConfig`, `threshold_at_recall` |
| `civer_adapter/adapters.py` | `AppAdapter`, `PayloadAdapter`, `handle` |
| `civer_adapter/findings.py` | `Finding` and the input formats |
| `civer_adapter/sources.py` | Inline, folder, git and function sources |
| `civer_adapter/llm.py` | LLM adapters and reply parsing |
| `civer_adapter/generator.py` | Intervention groups and the generator prompt |
| `civer_adapter/interventions.py` | Program states and fallback controls |
| `civer_adapter/scorer.py` | `CiverScorer` |
| `civer_adapter/model.py` | $F_\theta$, $R_\phi$, $G_\psi$ and Eq. 8 selection in numpy |
| `civer_adapter/encoder.py` | WordPiece tokenizer and sentence encoders |
| `civer_adapter/weights.py` | Model folder loading and writing |
| `civer_adapter/convert.py` | Torch-free checkpoint converter |
| `civer_adapter/report.py` | Verdicts and output formats |
| `civer_adapter/server.py` | HTTP server, ASGI and WSGI apps |
| `civer_adapter/cli.py` | `review`, `serve`, `convert`, `check` |
