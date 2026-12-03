from __future__ import annotations

import asyncio
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional, Tuple

from .adapters import AppAdapter, PayloadAdapter, PayloadError
from .aio import run_sync

MAX_BODY = 20 * 1024 * 1024
REVIEW_PATHS = ("", "/", "/v1/review")
HEALTH_PATHS = ("/health", "/v1/health")


async def respond(review: Any, adapter: AppAdapter, body: bytes) -> Tuple[int, Any]:
    try:
        payload = json.loads(body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, ValueError):
        return 400, {"error": "the body must be JSON"}
    if not isinstance(payload, dict):
        return 400, {"error": "the body must be a JSON object"}
    try:
        result = await review.arun_app(adapter, payload)
    except (PayloadError, ValueError, TypeError) as error:
        return 400, {"error": str(error)}
    except Exception as error:
        return 500, {"error": f"{type(error).__name__}: {error}"}
    return 200, result if isinstance(result, (dict, list)) else {"text": result}


def health(review: Any) -> Dict[str, Any]:
    return {"ok": True, "model": review.model_info}


def _encode(body: Any) -> bytes:
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def _path(raw: str, prefix: str = "") -> str:
    path = raw.split("?", 1)[0]
    if prefix and path.startswith(prefix):
        path = path[len(prefix) :]
    return path.rstrip("/") or "/"


def make_handler(review: Any, adapter: Optional[AppAdapter] = None, *, quiet: bool = False) -> type:
    adapter = adapter or PayloadAdapter()

    class Handler(BaseHTTPRequestHandler):
        server_version = "civer-adapter"

        def _send(self, status: int, body: Any) -> None:
            data = _encode(body)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if _path(self.path) in HEALTH_PATHS:
                self._send(200, health(review))
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if _path(self.path) not in REVIEW_PATHS:
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send(400, {"error": "bad Content-Length"})
                return
            if length > MAX_BODY:
                self._send(413, {"error": "the request is too large"})
                return
            status, body = asyncio.run(respond(review, adapter, self.rfile.read(length)))
            self._send(status, body)

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

    return Handler


def make_server(
    review: Any, host: str = "127.0.0.1", port: int = 8080, adapter: Optional[AppAdapter] = None, *, quiet: bool = False
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(review, adapter, quiet=quiet))


def serve(
    review: Any, host: str = "127.0.0.1", port: int = 8080, adapter: Optional[AppAdapter] = None, *, quiet: bool = False
) -> None:
    server = make_server(review, host, port, adapter, quiet=quiet)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def asgi_app(review: Any, adapter: Optional[AppAdapter] = None) -> Callable[..., Any]:
    adapter = adapter or PayloadAdapter()

    async def app(scope: Dict[str, Any], receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        path = _path(scope.get("path", "/"), scope.get("root_path", ""))
        method = scope.get("method", "GET")
        if method == "GET" and path in HEALTH_PATHS:
            status, body = 200, health(review)
        elif method == "POST" and path in REVIEW_PATHS:
            chunks, size, more = [], 0, True
            while more:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                size += len(chunk)
                if size > MAX_BODY:
                    break
                chunks.append(chunk)
                more = message.get("more_body", False)
            if size > MAX_BODY:
                status, body = 413, {"error": "the request is too large"}
            else:
                status, body = await respond(review, adapter, b"".join(chunks))
        else:
            status, body = 404, {"error": "not found"}
        data = _encode(body)
        headers = [(b"content-type", b"application/json; charset=utf-8"), (b"content-length", str(len(data)).encode())]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": data})

    return app


def wsgi_app(review: Any, adapter: Optional[AppAdapter] = None) -> Callable[..., Any]:
    adapter = adapter or PayloadAdapter()

    def app(environ: Dict[str, Any], start_response: Callable[..., Any]) -> Any:
        path = _path(environ.get("PATH_INFO") or "/")
        method = environ.get("REQUEST_METHOD", "GET")
        if method == "GET" and path in HEALTH_PATHS:
            status, body = 200, health(review)
        elif method == "POST" and path in REVIEW_PATHS:
            try:
                length = int(environ.get("CONTENT_LENGTH") or 0)
            except ValueError:
                length = -1
            if length < 0:
                status, body = 400, {"error": "bad Content-Length"}
            elif length > MAX_BODY:
                status, body = 413, {"error": "the request is too large"}
            else:
                data = environ["wsgi.input"].read(length) if length else b""
                status, body = run_sync(respond(review, adapter, data))
        else:
            status, body = 404, {"error": "not found"}
        data = _encode(body)
        start_response(
            f"{status} {HTTPStatus(status).phrase}",
            [("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(data)))],
        )
        return [data]

    return app
