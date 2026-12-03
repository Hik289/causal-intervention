from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, List, Optional

from .adapters import PayloadAdapter, PayloadError
from .convert import convert, load_config
from .pipeline import CausalReview
from .report import OUTPUTS
from .weights import ModelUnavailable

MODEL_ENV = "CIVER_MODEL_DIR"


def _model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=os.environ.get(MODEL_ENV), help=f"model folder (default: ${MODEL_ENV})")
    parser.add_argument("--encoder", help="encoder: an ONNX folder or a sentence-transformers name (default: <model>/encoder)")
    parser.add_argument("--llm", help="intervention generator: openai:<model> or anthropic:<model>")


def _review(args: argparse.Namespace) -> CausalReview:
    if not args.model:
        raise ModelUnavailable(f"pass --model or set {MODEL_ENV}")
    return CausalReview.from_model_dir(args.model, args.llm, encoder=args.encoder)


def _print(result: Any) -> None:
    if isinstance(result, str):
        sys.stdout.write(result)
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


def _languages(value: Optional[str]) -> Any:
    if value is None:
        return None
    return "*" if value.strip() == "*" else [item.strip() for item in value.split(",") if item.strip()]


def run_review(args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8")
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise PayloadError("the request must be a JSON object")
    overrides = {
        "threshold": args.threshold,
        "k": args.k,
        "dedupe": True if args.dedupe else None,
        "languages": _languages(args.languages),
        "output": args.output,
    }
    payload.update({key: value for key, value in overrides.items() if value is not None})
    base = Path.cwd() if args.request == "-" else Path(args.request).resolve().parent
    adapter = PayloadAdapter(allow_local=True, base=base)
    _print(_review(args).run_app(adapter, payload))
    return 0


def run_serve(args: argparse.Namespace) -> int:
    from .server import serve

    adapter = PayloadAdapter(root=args.root) if args.root else PayloadAdapter()
    review = _review(args)
    print(f"civer-adapter listening on http://{args.host}:{args.port}/v1/review", file=sys.stderr)
    serve(review, args.host, args.port, adapter, quiet=args.quiet)
    return 0


def run_convert(args: argparse.Namespace) -> int:
    manifest = convert(
        args.checkpoint,
        args.out,
        args.encoder_dir,
        config=load_config(args.config),
        languages=args.language or ["python"],
    )
    _print(manifest)
    return 0


def run_check(args: argparse.Namespace) -> int:
    _print({"ok": True, "model": _review(args).model_info})
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="civer-adapter", description="CIVER causal review of code-review findings")
    commands = root.add_subparsers(dest="command", required=True)

    review = commands.add_parser("review", help="check the findings of one JSON request")
    review.add_argument("request", help="request JSON file, or - for stdin")
    _model_arguments(review)
    review.add_argument("--threshold", type=float)
    review.add_argument("--k", type=int)
    review.add_argument("--dedupe", action="store_true")
    review.add_argument("--languages", help="comma-separated file suffixes, or * for all")
    review.add_argument("--output", choices=OUTPUTS)
    review.set_defaults(handler=run_review)

    serve = commands.add_parser("serve", help="serve POST /v1/review over HTTP")
    _model_arguments(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--root", help="let requests read repositories under this folder")
    serve.add_argument("--quiet", action="store_true")
    serve.set_defaults(handler=run_serve)

    conversion = commands.add_parser("convert", help="turn a torch checkpoint into a model folder, without torch")
    conversion.add_argument("checkpoint")
    conversion.add_argument("out")
    conversion.add_argument("--encoder-dir", help="folder with the encoder's model.onnx and tokenizer.json")
    conversion.add_argument("--config", help="JSON config when the checkpoint has none")
    conversion.add_argument("--language", action="append", help="language the weights were trained on (repeatable)")
    conversion.set_defaults(handler=run_convert)

    check = commands.add_parser("check", help="load a model folder and its encoder")
    _model_arguments(check)
    check.set_defaults(handler=run_check)
    return root


def main(argv: Optional[List[str]] = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ModelUnavailable, PayloadError, ValueError, OSError) as error:
        print(f"civer-adapter: {error}", file=sys.stderr)
        return 2
