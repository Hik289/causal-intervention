import asyncio
import io
import json
import subprocess
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

import civer_adapter.encoder as encoder_module
from civer_adapter import (
    AppAdapter,
    CausalReview,
    ChainSource,
    CiverScorer,
    DirectorySource,
    Finding,
    Fix,
    FunctionModel,
    FunctionSource,
    GitSource,
    InlineSource,
    PayloadAdapter,
    PayloadError,
    ReviewConfig,
    StaticInterventions,
    asgi_app,
    handle,
    make_server,
    threshold_at_recall,
    wsgi_app,
)
from civer_adapter.cli import main
from civer_adapter.generator import LLMInterventions, apply_fix, make_group
from civer_adapter.interventions import build_states, changed_lines, distractors_for, rewrite
from civer_adapter.llm import as_chat_model, extract_json
from civer_adapter.sources import as_source, clean_path, read_from
from conftest import CONFIG, HashEncoder, make_model

SOURCE = "\n".join(
    [
        "def total(items, discount):",
        "    result = 0",
        "    for i in range(len(items) - 1):",
        "        result += items[i].price",
        "    return result",
        "",
        "def label(name):",
        "    return name.upper()",
    ]
)
FIX = {"start": 3, "end": 3, "replacement": "    for i in range(len(items)):"}
OTHER_FIX = {"start": 8, "end": 8, "replacement": "    return name.title()"}


def reply_for(line):
    return {
        "groups": [
            {
                "repair": FIX,
                "unrelated": {"start": 8, "end": 8, "replacement": "    return name.lower()"},
                "rewrite": {"start": 3, "end": 4, "replacement": "    for k in range(len(items) - 1):\n        result += items[k].price", "renames": {"i": "k"}},
            }
        ]
    }


class FakeLLM:
    def __init__(self, reply=None, fail=None, delay=0.0):
        self.prompts = []
        self._reply = reply
        self._fail = fail
        self._delay = delay

    async def complete(self, system, user):
        self.prompts.append((system, user))
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._fail:
            raise self._fail
        return self._reply if self._reply is not None else "```json\n" + json.dumps(reply_for(3)) + "\n```"


@pytest.fixture
def scorer(model_dir, encoder):
    return CiverScorer.load(model_dir, encoder)


def finding(ident="f1", path="cart.py", line=3, text="the loop skips the last item", **extra):
    return Finding(ident, path, line, text, **extra)


def test_apply_fix_replaces_an_inclusive_line_range():
    assert apply_fix("a\nb\nc\nd", 2, 3, "x") == "a\nx\nd"
    assert apply_fix("a\nb\nc", 2, 2, "") == "a\nc"


def test_a_group_keeps_parts_that_match_the_papers_definitions():
    group = make_group(
        SOURCE,
        3,
        Fix(3, 3, FIX["replacement"]),
        Fix(8, 8, "    return name.lower()"),
        Fix(3, 4, "    for k in range(len(items) - 1):\n        result += items[k].price"),
        renames={"i": "k"},
    )
    assert group.repair != SOURCE and group.unrelated is not None and group.rewrite is not None
    assert group.renames == (("i", "k"),)


def test_a_group_drops_parts_that_do_not_match():
    assert make_group(SOURCE, 3, Fix(3, 3, SOURCE.split("\n")[2])) is None
    assert make_group(SOURCE, 3, Fix(30, 30, "x")) is None
    touching = make_group(SOURCE, 3, Fix(3, 3, FIX["replacement"]), Fix(2, 3, "    result = 1\n    pass"))
    assert touching.unrelated is None
    comment_only = make_group(SOURCE, 3, Fix(3, 3, FIX["replacement"]), Fix(8, 8, "    return name.upper()  # note"))
    assert comment_only.unrelated is None
    reshaped = make_group(SOURCE, 3, Fix(3, 3, FIX["replacement"]), rewrite=Fix(4, 4, "        result = result + 1"))
    assert reshaped.rewrite is None and reshaped.renames == ()


def test_changed_lines_and_the_fallback_rewrite():
    assert changed_lines("a\nb\nc", "a\nB\nc") == [1]
    assert changed_lines("a\nb", "a\nx\nb") == [1]
    assert rewrite("for i in x:\n    n += i", "m.py") == "# refactored\nfor idx in val:\n    count += idx"
    assert rewrite("let s = 1", "m.ts").startswith("// refactored\nlet text")


def groups_for(*fixes):
    return [make_group(SOURCE, 3, Fix(**fix)) for fix in fixes]


def test_states_hold_one_control_pair_per_group():
    target = finding()
    groups = [make_group(SOURCE, 3, Fix(**FIX), Fix(8, 8, "    return name.lower()"))]
    states = build_states(target, SOURCE, groups)
    assert len(states.repairs) == 1 and states.unrelated[0] is not None
    assert states.rewrites[0].startswith("# refactored")
    assert states.rewritten_findings[0] == "the loop skips the last item"
    assert "range(len(items))" in states.repairs[0] and "range(len(items) - 1)" in states.original


def test_another_findings_repair_stands_in_only_when_it_is_a_real_control():
    target, near, far = finding(), finding("f2", line=5, text="returns None"), finding("f3", line=8, text="label case")
    near_fix = {"start": 5, "end": 5, "replacement": "    return result or 0"}
    groups = {"f1": groups_for(FIX), "f2": groups_for(near_fix), "f3": groups_for(OTHER_FIX)}
    distractors = distractors_for(target, [target, near, far], groups)
    assert len(distractors) == 2
    states = build_states(target, SOURCE, groups["f1"], distractors)
    assert states.unrelated[0] is not None and "result or 0" in states.unrelated[0]
    outside = build_states(target, SOURCE, groups["f1"], [groups["f3"][0].repair])
    assert outside.unrelated[0] is None
    same_line = build_states(target, SOURCE, groups["f1"], [apply_fix(SOURCE, 3, 3, "    pass")])
    assert same_line.unrelated[0] is None


def test_no_real_repair_means_no_states():
    assert build_states(finding(), SOURCE, []) is None


def test_extract_json_reads_fenced_and_embedded_replies():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Here:\n```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json('Sure! {"a": 3} done') == {"a": 3}
    assert extract_json("no json") is None


def test_function_models_take_one_or_two_arguments():
    def two(system, user):
        return f"{len(system)}|{user}"

    async def one(prompt):
        return prompt[-4:]

    assert asyncio.run(FunctionModel(two).complete("sys", "user")) == "3|user"
    assert asyncio.run(FunctionModel(one).complete("sys", "user")) == "user"
    assert asyncio.run(FunctionModel(lambda prompt, temperature=0: "ok").complete("a", "b")) == "ok"
    with pytest.raises(ValueError):
        as_chat_model("openai")
    with pytest.raises(ValueError):
        as_chat_model("other:model")


def test_the_llm_generator_asks_for_groups_without_asking_for_a_verdict():
    llm = FakeLLM()
    generator = LLMInterventions(llm)
    groups = asyncio.run(generator.groups(finding(), SOURCE, 2))
    system, user = llm.prompts[0]
    assert "Do not decide whether the finding is right" in system and "2 different intervention groups" in system
    assert "3:     for i in range(len(items) - 1):" in user and "Finding: the loop skips the last item" in user
    assert len(groups) == 1 and groups[0].unrelated is not None and groups[0].rewrite is not None


def test_the_llm_generator_drops_edits_outside_the_window():
    far = "\n".join(f"x{n} = {n}" for n in range(200))
    reply = {"groups": [{"repair": {"start": 150, "end": 150, "replacement": "x149 = 0"}}, {"repair": {"start": 3, "end": 3, "replacement": "x2 = 0"}}]}
    generator = LLMInterventions(FakeLLM(json.dumps(reply)), window_lines=10)
    groups = asyncio.run(generator.groups(finding(line=5), far, 4))
    assert len(groups) == 1 and "x2 = 0" in groups[0].repair


def test_sources_read_inline_folders_git_and_functions(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("print(1)\n")
    (tmp_path.parent / "secret.txt").write_text("secret")
    inline = InlineSource({"./pkg/a.py": "inline"})
    assert inline.read("pkg/a.py") == "inline" and inline.read("pkg/b.py") is None
    folder = DirectorySource(tmp_path)
    assert folder.read("pkg/a.py") == "print(1)\n"
    assert folder.read("../secret.txt") is None and folder.read("/etc/hosts") is None
    assert clean_path("C:/x.py") is None and clean_path("-x") is None and clean_path("a//b.py") == "a/b.py"
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", "HOME": str(tmp_path), "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
    (repo / "m.py").write_text("v = 1\n")
    subprocess.run(["git", "add", "m.py"], cwd=repo, check=True, env=env)
    subprocess.run(["git", "commit", "-qm", "one"], cwd=repo, check=True, env=env)
    (repo / "m.py").write_text("v = 2\n")
    assert GitSource(repo, "HEAD").read("m.py") == "v = 1\n"
    assert GitSource(repo, "HEAD").read("missing.py") is None
    with pytest.raises(ValueError):
        GitSource(repo, "--output=x")

    async def fetch(path):
        return None if path == "none.py" else f"text of {path}"

    chain = ChainSource({"a.py": "first"}, fetch)
    assert asyncio.run(read_from(chain, "a.py")) == "first"
    assert asyncio.run(read_from(chain, "b.py")) == "text of b.py"
    assert asyncio.run(read_from(as_source(lambda path: b"bytes"), "x")) == "bytes"
    assert asyncio.run(read_from(FunctionSource(fetch), "none.py")) is None


def test_review_keeps_or_holds_each_finding(scorer):
    review = CausalReview(scorer, FakeLLM())
    findings = [finding(), finding("f2", line=8, text="label should be title case")]
    kept = review.run(findings, {"cart.py": SOURCE}, threshold=0.0)
    assert [v.status for v in kept.verdicts] == ["kept", "kept"]
    assert all(v.repair and v.original and v.result for v in kept.verdicts)
    held = review.run(findings, {"cart.py": SOURCE}, threshold=1.0)
    assert [v.status for v in held.verdicts] == ["false_positive", "false_positive"]
    assert held.verdicts[0].reason.startswith("validity")


def test_review_says_why_a_finding_was_not_checked(scorer):
    findings = [
        finding("js", path="ui.js", line=1),
        finding("missing", path="gone.py"),
        finding("nofix", line=4, text="the price may be None"),
        finding("own", line=3, fixes=(Fix(**FIX),)),
    ]
    report = CausalReview(scorer).run(findings, {"cart.py": SOURCE}, threshold=0.0)
    statuses = {v.finding.id: (v.status, v.reason) for v in report.verdicts}
    assert statuses["js"] == ("not_checked", ".js is not enabled for this model")
    assert statuses["missing"] == ("not_checked", "file not found")
    assert statuses["nofix"][0] == "not_checked" and "configure an llm" in statuses["nofix"][1]
    assert statuses["own"][0] == "kept"
    assert [v.finding.id for v in report.verdicts] == ["js", "missing", "nofix", "own"]
    everything = CausalReview(scorer, languages="*").run([finding("js", path="ui.js", line=3, fixes=(Fix(**FIX),))], {"ui.js": SOURCE}, threshold=0.0)
    assert everything.verdicts[0].status == "kept"


def test_generator_failures_and_timeouts_hold_only_their_finding(scorer):
    findings = [finding()]
    failed = CausalReview(scorer, FakeLLM(fail=RuntimeError("rate limited"))).run(findings, {"cart.py": SOURCE})
    assert failed.verdicts[0].status == "not_checked" and "rate limited" in failed.verdicts[0].reason
    slow = CausalReview(scorer, FakeLLM(delay=1.0), timeout=0.05).run(findings, {"cart.py": SOURCE})
    assert slow.verdicts[0].reason == "the intervention generator timed out"
    empty = CausalReview(scorer, FakeLLM(reply="I cannot help with that")).run(findings, {"cart.py": SOURCE})
    assert empty.verdicts[0].reason == "no repair could be written"


def test_concurrency_is_bounded(scorer):
    active, peak = [0], [0]

    async def slow(system, user):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        await asyncio.sleep(0.02)
        active[0] -= 1
        return json.dumps(reply_for(3))

    findings = [finding(f"f{n}", text=f"claim {n}") for n in range(6)]
    CausalReview(scorer, slow, concurrency=2).run(findings, {"cart.py": SOURCE})
    assert peak[0] == 2


def test_dedupe_marks_a_repeated_finding(scorer):
    findings = [finding("a"), finding("b"), finding("c", line=8, text="label should be title case")]
    report = CausalReview(scorer, FakeLLM()).run(findings, {"cart.py": SOURCE}, threshold=0.0, dedupe=True)
    assert [v.status for v in report.verdicts] == ["kept", "duplicate", "kept"]


def test_a_reviewer_anchored_model_needs_each_findings_logit(tmp_path, encoder):
    config = {**CONFIG, "condition_on_reviewer": True, "residual_logit_cap": None, "use_measured_target_availability": False}
    review = CausalReview.from_model_dir(make_model(tmp_path / "m", config), FakeLLM(), encoder=encoder)
    report = review.run([finding("no"), finding("yes", reviewer_logit=1.2)], {"cart.py": SOURCE}, threshold=0.0)
    assert [v.status for v in report.verdicts] == ["not_checked", "kept"]


def test_static_interventions_can_replace_the_generator(scorer):
    groups = {"f1": [make_group(SOURCE, 3, Fix(**FIX))]}
    report = CausalReview(scorer, generator=StaticInterventions(groups)).run([finding()], {"cart.py": SOURCE}, threshold=0.0)
    assert report.verdicts[0].status == "kept"


def test_run_works_inside_a_running_event_loop(scorer):
    async def inside():
        return CausalReview(scorer, FakeLLM()).run([finding()], {"cart.py": SOURCE}, threshold=0.0)

    assert asyncio.run(inside()).verdicts[0].status == "kept"


def test_the_threshold_keeps_the_target_share_of_true_findings():
    assert threshold_at_recall([0.9, 0.8, 0.3, 0.7], [True, True, False, True], 0.66) == 0.8
    assert threshold_at_recall([0.9, 0.8], [True, True], 1.0) == 0.8
    with pytest.raises(ValueError):
        threshold_at_recall([0.1], [False], 0.5)
    with pytest.raises(ValueError):
        ReviewConfig(threshold=2)


def report_for(scorer):
    findings = [
        finding("a", severity="high"),
        finding("b", line=8, text="label | should be title case", severity="low"),
        finding("c", path="ui.js", line=1, text="js claim"),
    ]
    review = CausalReview(scorer, FakeLLM())
    first = review.run(findings[:1], {"cart.py": SOURCE}, threshold=0.0)
    rest = review.run(findings, {"cart.py": SOURCE}, threshold=1.0)
    return first, rest


def test_reports_render_as_json_markdown_sarif_github_and_lines(scorer):
    first, rest = report_for(scorer)
    data = rest.to_dict()
    assert data["correct"] == [] and [h["status"] for h in data["held"]] == ["false_positive", "false_positive", "not_checked"]
    assert data["summary"]["false_positive"] == 2 and data["details"][0]["scores"]["chosen_repair"] == 0
    json.dumps(data)
    markdown = rest.to_markdown()
    assert "0 of 3 findings kept" in markdown and "label \\| should be title case" in markdown
    sarif = rest.to_sarif()
    results = sarif["runs"][0]["results"]
    assert sarif["version"] == "2.1.0" and len(results) == 3
    assert results[0]["suppressions"][0]["kind"] == "external" and results[0]["level"] == "error"
    assert "suppressions" not in results[2]
    assert len(rest.to_sarif(include_held=False)["runs"][0]["results"]) == 1
    review = first.to_github_review()
    assert review["comments"][0]["path"] == "cart.py" and review["comments"][0]["line"] == 3
    assert first.to_lines().startswith("cart.py:3 \u2014 high \u2014 the loop skips the last item")
    assert "Tested repair" in first.to_markdown(evidence=True)
    with pytest.raises(ValueError):
        first.render("xml")


def payload(**extra):
    body = {"findings": ["cart.py:3 \u2014 high \u2014 the loop skips the last item"], "files": {"cart.py": SOURCE}, "threshold": 0.0}
    body.update(extra)
    return body


def test_handle_runs_a_json_request(scorer):
    review = CausalReview(scorer, FakeLLM())
    out = handle(review, payload())
    assert out["summary"]["kept"] == 1 and out["correct"][0]["file"] == "cart.py"
    assert handle(review, payload(output="lines")).startswith("cart.py:3")
    assert handle(review, payload(output="sarif"))["version"] == "2.1.0"
    with pytest.raises(PayloadError):
        handle(review, {"files": {}})
    with pytest.raises(PayloadError):
        handle(review, payload(threshold="high"))
    with pytest.raises(PayloadError):
        handle(review, payload(output="xml"))


def test_payloads_may_read_repositories_only_when_allowed(scorer, tmp_path):
    (tmp_path / "cart.py").write_text(SOURCE)
    review = CausalReview(scorer, FakeLLM())
    body = payload(files={}, repo=str(tmp_path))
    with pytest.raises(PayloadError, match="disabled"):
        handle(review, body)
    assert handle(review, body, PayloadAdapter(allow_local=True))["summary"]["kept"] == 1
    assert handle(review, body, PayloadAdapter(root=tmp_path))["summary"]["kept"] == 1
    with pytest.raises(PayloadError, match="outside"):
        handle(review, body, PayloadAdapter(root=tmp_path / "elsewhere"))


def test_a_custom_app_adapter_plugs_in(scorer):
    published = []

    class TrackerApp(AppAdapter):
        def findings(self, event):
            return [{"id": t["key"], "file": t["file"], "line": t["line"], "text": t["summary"]} for t in event["tickets"]]

        async def read_file(self, event, path):
            return event["snapshot"].get(path)

        def options(self, event):
            return {"threshold": 0.0}

        def publish(self, event, report):
            published.append(report.to_markdown())
            return [verdict.finding.id for verdict in report.kept]

    event = {"tickets": [{"key": "T-1", "file": "cart.py", "line": 3, "summary": "loop misses one item"}], "snapshot": {"cart.py": SOURCE}}
    review = CausalReview(scorer, FakeLLM())
    assert review.run_app(TrackerApp(), event) == ["T-1"]
    assert "1 of 1 findings kept" in published[0]


def test_the_http_server_answers_reviews_and_health(scorer):
    server = make_server(CausalReview(scorer, FakeLLM()), port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        request = urllib.request.Request(f"{base}/v1/review", data=json.dumps(payload()).encode(), method="POST")
        with urllib.request.urlopen(request, timeout=30) as response:
            assert json.load(response)["summary"]["kept"] == 1
        with urllib.request.urlopen(f"{base}/health", timeout=30) as response:
            assert json.load(response)["ok"] is True
        bad = urllib.request.Request(f"{base}/v1/review", data=b"{not json", method="POST")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(bad, timeout=30)
        assert error.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(f"{base}/nowhere", timeout=30)
        assert missing.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_the_asgi_app_answers_reviews(scorer):
    app = asgi_app(CausalReview(scorer, FakeLLM()))
    sent = []
    body = json.dumps(payload(output="markdown")).encode()
    messages = [{"type": "http.request", "body": body[:10], "more_body": True}, {"type": "http.request", "body": body[10:]}]

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/review/v1/review", "root_path": "/review"}
    asyncio.run(app(scope, receive, send))
    assert sent[0]["status"] == 200
    assert "1 of 1 findings kept" in json.loads(sent[1]["body"])["text"]


def test_the_wsgi_app_answers_reviews(scorer):
    app = wsgi_app(CausalReview(scorer, FakeLLM()))
    body = json.dumps(payload()).encode()
    statuses = []
    environ = {"REQUEST_METHOD": "POST", "PATH_INFO": "/v1/review", "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body)}
    chunks = app(environ, lambda status, headers: statuses.append(status))
    assert statuses == ["200 OK"] and json.loads(b"".join(chunks))["summary"]["kept"] == 1
    health = app({"REQUEST_METHOD": "GET", "PATH_INFO": "/health"}, lambda status, headers: statuses.append(status))
    assert json.loads(b"".join(health))["model"]["feature_contract"] == "civer-pooled-minilm-v0"


def test_the_review_command_reads_a_request_file(tmp_path, capsys, monkeypatch):
    model = make_model(tmp_path / "model")
    (model / "encoder").mkdir()
    (model / "encoder" / "model.onnx").write_bytes(b"stub")
    (model / "encoder" / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(encoder_module.SentenceEncoder, "from_onnx", classmethod(lambda cls, folder, **kw: HashEncoder()))
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo" / "cart.py").write_text(SOURCE)
    request = {
        "findings": [{"file": "cart.py", "line": 3, "text": "the loop skips the last item", "fixes": [FIX]}],
        "repo": "repo",
    }
    (tmp_path / "request.json").write_text(json.dumps(request))
    assert main(["review", str(tmp_path / "request.json"), "--model", str(model), "--threshold", "0", "--output", "markdown"]) == 0
    assert "1 of 1 findings kept" in capsys.readouterr().out
    assert main(["check", "--model", str(model)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert main(["review", str(tmp_path / "request.json"), "--model", str(tmp_path / "nothing")]) == 2
    assert "no CIVER model" in capsys.readouterr().err
