import sys

from civer_adapter import AppAdapter, CausalReview


class ReviewBotAdapter(AppAdapter):
    def findings(self, event):
        return [
            {"id": comment["id"], "file": comment["path"], "line": comment["line"], "text": comment["body"]}
            for comment in event["comments"]
        ]

    def read_file(self, event, path):
        return event["files"].get(path)

    def publish(self, event, report):
        return {
            "post": [verdict.finding.id for verdict in report.kept],
            "hide": [verdict.finding.id for verdict in report.held],
            "summary": report.to_markdown(),
        }


def my_llm(system, user):
    raise NotImplementedError("call your own model here and return its text reply")


if __name__ == "__main__":
    review = CausalReview.from_model_dir(sys.argv[1], llm=my_llm)
    event = {
        "comments": [{"id": "c1", "path": "app/cart.py", "line": 3, "body": "The loop skips the last item."}],
        "files": {"app/cart.py": "def total(items):\n    result = 0\n    for i in range(len(items) - 1):\n        result += items[i]\n    return result\n"},
    }
    print(review.run_app(ReviewBotAdapter(), event)["summary"])
