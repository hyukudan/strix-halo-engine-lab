#!/usr/bin/env python3
"""Loopback-only HTTP/SSE sidecar server for strix-bench-web (stdlib Python only).

Usage:
  python -m tools.bench.web.server --port 8099 --target-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import secrets
import sys
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import SERVICE_NAME
from .runner import BenchRunner, RunConflictError, SuiteError
from .store import RunStore, validate_run_id

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_BODY_BYTES = 1024 * 1024


def is_loopback_host_header(host_header: str | None) -> bool:
    """Return True iff the HTTP Host header targets loopback."""
    if not host_header:
        return False
    raw = host_header.strip()
    if not raw:
        return False
    parsed = urlparse(f"http://{raw}")
    if parsed.username is not None or parsed.password is not None:
        return False
    hostname = (parsed.hostname or "").lower()
    return hostname in LOOPBACK_HOSTS


def _url_origin_str(url: str) -> str | None:
    parsed = urlparse((url or "").strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    default_port = 443 if scheme == "https" else 80
    if port is None or port == default_port:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def is_allowed_origin(origin_header: str | None, allowed_origins: set[str] | None = None) -> bool:
    """Return True if Origin is absent (non-browser client) or a loopback / allowed origin."""
    if origin_header is None:
        return True
    raw = origin_header.strip()
    if not raw or raw.lower() == "null":
        return False
    if allowed_origins and raw in allowed_origins:
        return True
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return False
    if allowed_origins:
        norm = _url_origin_str(raw)
        if norm and norm in allowed_origins:
            return True
    hostname = (parsed.hostname or "").lower()
    return hostname in LOOPBACK_HOSTS


def _has_traversal(raw_path: str) -> bool:
    decoded = unquote(raw_path)
    return ".." in raw_path or ".." in decoded or "\\" in raw_path or "\\" in decoded or "\x00" in decoded


class BenchHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        store: RunStore,
        runner: BenchRunner,
        token: str,
        allowed_origins: set[str] | None = None,
    ) -> None:
        self.store = store
        self.runner = runner
        self.token = token
        self.allowed_origins = allowed_origins or set()
        super().__init__(server_address, BenchRequestHandler)


class BenchRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        # Silence per-request stderr spam; never risk logging auth tokens.
        return

    def _cors_headers(self) -> dict[str, str]:
        origin = self.headers.get("Origin")
        if origin and is_allowed_origin(origin, self.server.allowed_origins):
            return {
                "Access-Control-Allow-Origin": origin,
                "Vary": "Origin",
                "Access-Control-Allow-Headers": "Authorization, Content-Type",
                "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
            }
        return {}

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str = "application/json; charset=utf-8",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in self._cors_headers().items():
            self.send_header(key, value)
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _authorize(self, *, require_token: bool = True) -> bool:
        if not is_loopback_host_header(self.headers.get("Host")):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: invalid host"})
            return False
        if not is_allowed_origin(self.headers.get("Origin"), self.server.allowed_origins):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: invalid origin"})
            return False
        if require_token:
            auth = self.headers.get("Authorization") or ""
            if not auth.startswith("Bearer "):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: missing bearer token"})
                return False
            provided = auth[7:].strip()
            if not provided or not hmac.compare_digest(provided, self.server.token):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: invalid bearer token"})
                return False
        return True

    def _read_json_body(self) -> dict[str, Any] | None:
        length_str = self.headers.get("Content-Length", "0")
        try:
            length = int(length_str)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
            return None
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request body too large"})
            return None
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON body"})
            return None
        if not isinstance(data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
            return None
        return data

    def _parse_route(self) -> tuple[list[str], dict[str, list[str]]] | None:
        parsed = urlparse(self.path)
        if _has_traversal(parsed.path):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid path"})
            return None
        segments = [unquote(seg) for seg in parsed.path.split("/") if seg]
        query = parse_qs(parsed.query)
        return segments, query

    def _validate_id_segment(self, raw_id: str) -> str | None:
        try:
            return validate_run_id(raw_id)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return None

    def do_OPTIONS(self) -> None:  # noqa: N802
        if not self._authorize(require_token=False):
            return
        self._send_bytes(HTTPStatus.NO_CONTENT, b"")

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorize(require_token=True):
            return
        parsed = self._parse_route()
        if parsed is None:
            return
        segments, query = parsed

        if segments == ["v1", "bench", "suites"]:
            self._send_json(HTTPStatus.OK, self.server.runner.suites_payload())
            return

        if segments == ["v1", "bench", "runs"]:
            self._send_json(HTTPStatus.OK, {"runs": self.server.store.list_runs()})
            return

        if len(segments) == 4 and segments[:3] == ["v1", "bench", "runs"]:
            run_id = self._validate_id_segment(segments[3])
            if run_id is None:
                return
            detail = self.server.store.get_run_detail(run_id)
            if detail is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
                return
            self._send_json(HTTPStatus.OK, detail)
            return

        if len(segments) == 5 and segments[:3] == ["v1", "bench", "runs"] and segments[4] == "events":
            run_id = self._validate_id_segment(segments[3])
            if run_id is None:
                return
            self._handle_sse_events(run_id)
            return

        if len(segments) == 5 and segments[:3] == ["v1", "bench", "runs"] and segments[4] == "export":
            run_id = self._validate_id_segment(segments[3])
            if run_id is None:
                return
            fmt = (query.get("format") or ["json"])[0].lower()
            if fmt == "json":
                text = self.server.store.export_json(run_id)
                if text is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    text.encode("utf-8"),
                    "application/json; charset=utf-8",
                    {"Content-Disposition": f'attachment; filename="{run_id}.json"'},
                )
                return
            if fmt == "csv":
                text = self.server.store.export_csv(run_id)
                if text is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    text.encode("utf-8"),
                    "text/csv; charset=utf-8",
                    {"Content-Disposition": f'attachment; filename="{run_id}.csv"'},
                )
                return
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "unsupported export format (use json or csv)"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorize(require_token=True):
            return
        parsed = self._parse_route()
        if parsed is None:
            return
        segments, _ = parsed

        if segments == ["v1", "bench", "run"]:
            body = self._read_json_body()
            if body is None:
                return
            try:
                started = self.server.runner.start_run(body)
            except RunConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return
            except SuiteError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.ACCEPTED, started)
            return

        if len(segments) == 5 and segments[:3] == ["v1", "bench", "runs"] and segments[4] == "cancel":
            run_id = self._validate_id_segment(segments[3])
            if run_id is None:
                return
            if self.server.runner.cancel_run(run_id):
                self._send_json(HTTPStatus.OK, {"id": run_id, "status": "cancelling"})
                return
            if self.server.store.exists(run_id):
                doc = self.server.store.read_run(run_id) or {}
                self._send_json(HTTPStatus.OK, {"id": run_id, "status": doc.get("status", "done")})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_PATCH(self) -> None:  # noqa: N802
        if not self._authorize(require_token=True):
            return
        parsed = self._parse_route()
        if parsed is None:
            return
        segments, _ = parsed

        if len(segments) == 4 and segments[:3] == ["v1", "bench", "runs"]:
            run_id = self._validate_id_segment(segments[3])
            if run_id is None:
                return
            body = self._read_json_body()
            if body is None:
                return
            try:
                updated = self.server.store.write_label(run_id, body)
            except FileNotFoundError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
                return
            self._send_json(HTTPStatus.OK, {"id": run_id, "label": updated})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._authorize(require_token=True):
            return
        parsed = self._parse_route()
        if parsed is None:
            return
        segments, _ = parsed

        if len(segments) == 4 and segments[:3] == ["v1", "bench", "runs"]:
            run_id = self._validate_id_segment(segments[3])
            if run_id is None:
                return
            if self.server.runner.active_run_id() == run_id:
                self._send_json(HTTPStatus.CONFLICT, {"error": "cannot delete an active run"})
                return
            if not self.server.store.delete_run(run_id):
                self.server.runner.forget_job(run_id)
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
                return
            self.server.runner.forget_job(run_id)
            self._send_json(HTTPStatus.OK, {"deleted": run_id})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def _write_sse(self, event_type: str, data: dict[str, Any]) -> None:
        payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        chunk = f"event: {event_type}\ndata: {payload}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def _handle_sse_events(self, run_id: str) -> None:
        job = self.server.runner.get_job(run_id)
        if job is not None and job.done_event.is_set() and not self.server.store.exists(run_id):
            self.server.runner.forget_job(run_id)
            job = None
        if job is None:
            detail = self.server.store.get_run_detail(run_id)
            if detail is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            for key, value in self._cors_headers().items():
                self.send_header(key, value)
            self.end_headers()
            try:
                for sample in detail.get("samples") or []:
                    self._write_sse("sample", sample)
                self._write_sse("summary", {"run_id": run_id, "summary": detail.get("summary") or []})
                self._write_sse("done", {
                    "run_id": run_id,
                    "status": detail.get("status", "done"),
                    "samples": len(detail.get("samples") or []),
                    "summary": detail.get("summary") or [],
                })
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            self.close_connection = True
            return

        backlog, sub, done = job.subscribe()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        for key, value in self._cors_headers().items():
            self.send_header(key, value)
        self.end_headers()
        try:
            for event_type, data in backlog:
                self._write_sse(event_type, data)
            if not done:
                while True:
                    try:
                        item = sub.get(timeout=15.0)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        if job.done_event.is_set():
                            break
                        continue
                    if item is None:
                        break
                    self._write_sse(item[0], item[1])
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            job.unsubscribe(sub)
        self.close_connection = True


def format_startup_urls(bound_host: str, bound_port: int, target_url: str, token: str) -> tuple[str, str]:
    """Return (sidecar_url, dashboard_url) with aligned #bench&bench_token=...&bench_host=... fragment."""
    host_port = f"[{bound_host}]:{bound_port}" if ":" in bound_host else f"{bound_host}:{bound_port}"
    sidecar_url = f"http://{host_port}"
    tok_q = quote(token, safe="-_~.")
    dashboard_url = f"{target_url.rstrip('/')}/dashboard#bench&bench_token={tok_q}&bench_host={host_port}"
    return sidecar_url, dashboard_url


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8099,
    runs_dir: str | Path | None = None,
    suite_path: str | Path | None = None,
    target_url: str = "http://127.0.0.1:8080",
    token: str | None = None,
    allowed_origins: set[str] | None = None,
    allowed_targets: list[str] | set[str] | tuple[str, ...] | None = None,
    allow_env_api_key_non_loopback: bool = False,
    max_retained_jobs: int = 16,
) -> BenchHTTPServer:
    if host.lower() not in LOOPBACK_HOSTS:
        raise ValueError(f"refusing to bind non-loopback host: {host}")
    session_token = token or secrets.token_urlsafe(24)
    store = RunStore(runs_dir=runs_dir)
    runner = BenchRunner(
        store,
        suite_path=suite_path,
        default_target_url=target_url,
        allowed_targets=allowed_targets,
        allow_env_api_key_non_loopback=allow_env_api_key_non_loopback,
        max_retained_jobs=max_retained_jobs,
    )
    effective_origins = set(allowed_origins) if allowed_origins else set()
    target_origin = _url_origin_str(target_url)
    if target_origin is not None:
        effective_origins.add(target_origin)
    return BenchHTTPServer(
        (host, port),
        store=store,
        runner=runner,
        token=session_token,
        allowed_origins=effective_origins,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strix web benchmark sidecar (strix-bench-web)")
    p.add_argument("--host", default="127.0.0.1", help="loopback bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8099, help="TCP port (default: 8099)")
    p.add_argument("--runs-dir", default=None, help="override run storage directory")
    p.add_argument("--suite", default=None, help="override suite JSON path")
    p.add_argument("--target-url", default="http://127.0.0.1:8080", help="default inference server URL")
    p.add_argument(
        "--allow-target",
        action="append",
        default=[],
        help="allowlist an additional non-loopback target URL (repeatable)",
    )
    p.add_argument(
        "--allow-env-api-key-remote",
        action="store_true",
        default=False,
        help="opt-in to forwarding STRIX_API_KEY to a non-loopback --target-url",
    )
    p.add_argument("--token", default=None, help="explicit session token (default: random)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    server = create_server(
        host=args.host,
        port=args.port,
        runs_dir=args.runs_dir,
        suite_path=args.suite,
        target_url=args.target_url,
        token=args.token,
        allowed_targets=args.allow_target,
        allow_env_api_key_non_loopback=args.allow_env_api_key_remote,
    )
    bound_host, bound_port = server.server_address[:2]
    sidecar_url, dashboard_url = format_startup_urls(bound_host, bound_port, args.target_url, server.token)
    print(f"{SERVICE_NAME} listening on {sidecar_url}", flush=True)
    print(f"dashboard URL: {dashboard_url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
