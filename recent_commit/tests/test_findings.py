import json

import pytest

from civer_adapter.findings import EditGroup, Finding, Fix, load_findings, parse_line, parse_text


def test_a_reviewer_line_becomes_a_finding():
    finding = parse_line("app/cart.py:42 \u2014 high \u2014 total ignores the discount \u2014 subtract it")
    assert (finding.path, finding.line, finding.severity, finding.text) == ("app/cart.py", 42, "high", "total ignores the discount")
    assert finding.meta == {"suggestion": "subtract it"}
    assert finding.raw.startswith("app/cart.py:42")


@pytest.mark.parametrize(
    "line,expected",
    [
        ("src/a.py:3:7: E501 line too long", ("src/a.py", 3, "", "E501 line too long")),
        ("src/a.py:3: warning: unused variable 'x'", ("src/a.py", 3, "warning", "unused variable 'x'")),
        ("- `src/a.py:10` \u2014 medium \u2014 the lock is never released", ("src/a.py", 10, "medium", "the lock is never released")),
        ("2. **lib/x.ts:5** - low - shadowed name - rename it", ("lib/x.ts", 5, "low", "shadowed name")),
        ("./pkg/m.go:8 | nil map write", ("pkg/m.go", 8, "", "nil map write")),
        ("a.py:12 - Off-by-one in the loop bound", ("a.py", 12, "", "Off-by-one in the loop bound")),
    ],
)
def test_common_line_formats(line, expected):
    finding = parse_line(line)
    assert (finding.path, finding.line, finding.severity, finding.text) == expected


@pytest.mark.parametrize("line", ["Summary: 3 findings", "See https://example.com:8080/x", "a.py: no line", "a.py:0 \u2014 high \u2014 x", ""])
def test_lines_that_are_not_findings(line):
    assert parse_line(line) is None


def test_text_keeps_the_finding_lines_in_order():
    answer = "Review of the branch\n\n1. a.py:3 \u2014 high \u2014 first\nsome prose\n* b.py:9 \u2014 low \u2014 second\n"
    assert [f.text for f in parse_text(answer)] == ["first", "second"]
    assert [f.id for f in load_findings(answer)] == ["finding-1", "finding-2"]


def test_mappings_accept_common_field_names():
    found = load_findings(
        [
            {"file": "a.py", "line": 3, "text": "first", "fixes": [{"start": 3, "end": 3, "replacement": "x = 1"}]},
            {"path": "b.py", "start_line": "7", "message": {"text": "second"}, "level": "error", "confidence": 0.8},
            {"raw": "c.py:2 \u2014 high \u2014 third \u2014 fix", "id": "c"},
            {"filename": "d.py", "lineNumber": 4, "body": "fourth", "groups": [{"repair": [4, 4, "y = 2"], "rewrite": {"start": 4, "end": 4, "replacement": "z = 2", "renames": {"y": "z"}}}]},
        ]
    )
    assert [(f.path, f.line, f.text) for f in found] == [("a.py", 3, "first"), ("b.py", 7, "second"), ("c.py", 2, "third"), ("d.py", 4, "fourth")]
    assert found[0].fixes == (Fix(3, 3, "x = 1"),)
    assert found[1].severity == "error" and found[1].reviewer_logit == pytest.approx(1.386294, rel=1e-5)
    assert found[2].id == "c" and found[2].severity == "high"
    assert found[3].groups[0].repair == Fix(4, 4, "y = 2") and found[3].groups[0].renames == (("y", "z"),)


def test_a_finding_needs_a_place_and_a_text():
    with pytest.raises(ValueError):
        load_findings([{"file": "a.py", "text": "no line"}])
    with pytest.raises(ValueError):
        load_findings([{"file": "a.py", "line": 2, "text": "  "}])
    with pytest.raises(ValueError):
        load_findings([{"raw": "not a finding"}])
    with pytest.raises(ValueError):
        Fix(5, 3, "x")


def test_duplicate_ids_are_made_unique():
    found = load_findings([{"id": "x", "file": "a.py", "line": 1, "text": "a"}, {"id": "x", "file": "a.py", "line": 2, "text": "b"}])
    assert [f.id for f in found] == ["x", "x-2"]


def test_sarif_results_and_their_line_fixes():
    sarif = {
        "version": "2.1.0",
        "runs": [
            {
                "tool": {"driver": {"name": "linter"}},
                "results": [
                    {
                        "ruleId": "R1",
                        "level": "warning",
                        "message": {"text": "possible None dereference"},
                        "locations": [{"physicalLocation": {"artifactLocation": {"uri": "file://src/a.py"}, "region": {"startLine": 4}}}],
                        "fixes": [
                            {
                                "artifactChanges": [
                                    {
                                        "artifactLocation": {"uri": "src/a.py"},
                                        "replacements": [
                                            {"deletedRegion": {"startLine": 4, "endLine": 5}, "insertedContent": {"text": "if x:\n    use(x)\n"}},
                                            {"deletedRegion": {"startLine": 4, "startColumn": 2}, "insertedContent": {"text": "y"}},
                                        ],
                                    }
                                ]
                            }
                        ],
                    },
                    {"message": {"text": "no location"}},
                ],
            }
        ],
    }
    found = load_findings(json.dumps(sarif))
    assert len(found) == 1
    assert (found[0].path, found[0].line, found[0].severity) == ("src/a.py", 4, "warning")
    assert found[0].fixes == (Fix(4, 5, "if x:\n    use(x)"),)
    assert found[0].meta["rule"] == "R1"


def test_github_review_comments_and_suggestions():
    comments = [
        {
            "id": 11,
            "path": "app/models.py",
            "line": 20,
            "start_line": 19,
            "side": "RIGHT",
            "diff_hunk": "@@",
            "body": "This drops the timezone.\n\n```suggestion\nwhen = when.astimezone(tz)\nreturn when\n```",
        },
        {"id": 12, "path": "app/views.py", "line": None, "original_line": 8, "diff_hunk": "@@", "body": "Unused import"},
        {"id": 13, "path": "app/views.py", "line": 9, "diff_hunk": "@@", "body": ""},
    ]
    found = load_findings(comments)
    assert [f.id for f in found] == ["11", "12"]
    assert found[0].text == "This drops the timezone."
    assert found[0].fixes == (Fix(19, 20, "when = when.astimezone(tz)\nreturn when"),)
    assert found[1].line == 8 and found[1].meta["github"]["id"] == 12
    assert load_findings({"comments": comments}, "github")[0].id == "11"


def test_gitlab_discussions_and_suggestions():
    discussions = [
        {
            "id": "d1",
            "notes": [
                {
                    "id": 5,
                    "body": "Wrong comparison\n```suggestion:-1+0\nif a == b:\n    go()\n```",
                    "position": {"new_path": "x.py", "new_line": 10, "old_path": "x.py", "old_line": 9},
                }
            ],
        },
        {"id": "d2", "notes": [{"id": 6, "body": "general comment"}]},
    ]
    found = load_findings(discussions)
    assert len(found) == 1
    assert (found[0].path, found[0].line, found[0].text) == ("x.py", 10, "Wrong comparison")
    assert found[0].fixes == (Fix(9, 10, "if a == b:\n    go()"),)
    notes = load_findings([{"id": 7, "body": "note", "position": {"new_path": "y.py", "new_line": 3}}])
    assert notes[0].path == "y.py"


def test_reviewdog_rdjson_and_json_lines():
    diagnostic = {"message": "shadowed", "location": {"path": "m.go", "range": {"start": {"line": 6}}}, "severity": "WARNING", "code": {"value": "S1"}}
    found = load_findings({"diagnostics": [diagnostic]})
    assert (found[0].path, found[0].line, found[0].meta["rule"]) == ("m.go", 6, "S1")
    lines = "\n".join(json.dumps(item) for item in [diagnostic, diagnostic])
    assert len(load_findings(lines, "rdjson")) == 2
    assert len(load_findings(lines)) == 2


def test_formats_can_be_forced_and_unknown_formats_are_refused():
    assert load_findings("a.py:1 \u2014 high \u2014 x", "text")[0].text == "x"
    with pytest.raises(ValueError):
        load_findings("not json", "sarif")
    with pytest.raises(ValueError):
        load_findings([], "csv")
    assert load_findings(None) == []
    finding = Finding("f", "a.py", 1, "x")
    assert load_findings(finding) == [finding]
    assert load_findings(iter([finding])) == [finding]


def test_findings_round_trip_through_their_dicts():
    finding = load_findings([{"id": "z", "file": "a.py", "line": 2, "text": "t", "severity": "low", "meta": {"k": 1}}])[0]
    again = load_findings([finding.to_dict()])[0]
    assert again == finding and again.meta == {"k": 1}
    group = EditGroup.parse({"repair": {"start": 1, "end": 1, "replacement": "a"}, "unrelated": [3, 3, "b"]})
    assert EditGroup.parse(group.to_dict()) == group
