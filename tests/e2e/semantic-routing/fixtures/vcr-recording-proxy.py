#!/usr/bin/env python3
"""Task-only classifier stub and streaming VCR request recorder."""

from __future__ import annotations

import base64
import hashlib
import http.client
import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


LOCK = threading.Lock()
STUB_BUNDLE_DIGEST = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def append_jsonl(path: str, value: dict[str, object]) -> None:
    with LOCK:
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, separators=(",", ":"), ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def send_json(handler: BaseHTTPRequestHandler, status: int, value: dict[str, object]) -> None:
    body = json.dumps(value, separators=(",", ":")).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path in ("/health", "/healthz", "/readyz"):
            send_json(self, 200, {"status": "ok"})
            return
        if self.path in ("/__records", "/__streams", "/__started"):
            receipt_path = os.environ["PSR_RECEIPT_PATH"]
            suffix = {
                "/__records": "",
                "/__streams": ".streams",
                "/__started": ".started",
            }[self.path]
            with LOCK:
                try:
                    body = Path(receipt_path + suffix).read_bytes()
                except FileNotFoundError:
                    body = b""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/v1/models" and os.environ.get("PSR_PROXY_MODE") == "backend":
            target = os.environ["PSR_UPSTREAM"]
            host, port_text = target.rsplit(":", 1)
            conn = http.client.HTTPConnection(host, int(port_text), timeout=10)
            conn.request("GET", self.path)
            upstream = conn.getresponse()
            body = upstream.read()
            self.send_response(upstream.status)
            for name, value in upstream.getheaders():
                if name.lower() not in {"connection", "content-length", "transfer-encoding", "date", "server"}:
                    self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            upstream.close()
            conn.close()
            return
        send_json(self, 404, {"error": "not_found"})

    def do_POST(self) -> None:
        length_text = self.headers.get("Content-Length")
        if length_text is None or not length_text.isdecimal():
            send_json(self, 411, {"error": "content_length_required"})
            return
        length = int(length_text)
        if length > 8 * 1024 * 1024:
            send_json(self, 413, {"error": "request_too_large"})
            return
        mode = os.environ["PSR_PROXY_MODE"]
        receipt_path = os.environ["PSR_RECEIPT_PATH"]
        if mode == "backend":
            append_jsonl(
                receipt_path + ".started",
                {
                    "request_id": self.headers.get("X-Qualification-Request-ID"),
                    "method": self.command,
                    "path": self.path,
                    "received_at_unix": time.time(),
                },
            )
        body = self.rfile.read(length)
        if mode == "classifier":
            self.record_classifier(receipt_path, body)
        elif mode == "backend":
            self.record_and_forward(receipt_path, body)
        else:
            send_json(self, 500, {"error": "invalid_test_mode"})

    def record_classifier(self, receipt_path: str, body: bytes) -> None:
        expected = "Bearer " + os.environ["SEMANTIC_ROUTER_TOKEN"]
        supplied = self.headers.get("Authorization", "")
        if not hmac.compare_digest(supplied, expected):
            send_json(self, 401, {"error": "unauthorized"})
            return
        if self.path != "/v1/decisions":
            send_json(self, 404, {"error": "not_found"})
            return
        try:
            request = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            send_json(self, 400, {"error": "invalid_json"})
            return
        append_jsonl(
            receipt_path,
            {
                "path": self.path,
                "body_base64": base64.b64encode(body).decode("ascii"),
                "body_sha256": hashlib.sha256(body).hexdigest(),
                "request": request,
            },
        )
        text = request.get("input", {}).get("text", "")
        request_id = request.get("request_id")
        catalog_revision = request.get("catalog_revision")
        input_truncated = bool(request.get("input", {}).get("truncated", False))
        if "service-unauthorized" in text:
            send_json(self, 401, {"error": "unauthorized"})
            return
        if "timeout" in text:
            time.sleep(3.0)
        if "invalid-response" in text:
            send_json(self, 200, {"not": "a decision response"})
            return
        if "wrong-revision" in text:
            send_json(
                self,
                200,
                decision(request_id, catalog_revision, "wrong-bundle-v1", "Qwen/Qwen3-0.6B", input_truncated=input_truncated),
            )
            return
        if "wrong-digest" in text:
            response = decision(
                request_id,
                catalog_revision,
                "semantic-router-stub-v1",
                "Qwen/Qwen3-0.6B",
                input_truncated=input_truncated,
            )
            response["bundle_digest"] = "b" * 64
            send_json(self, 200, response)
            return
        if "out-of-policy" in text:
            send_json(
                self,
                200,
                decision(
                    request_id,
                    catalog_revision,
                    "semantic-router-stub-v1",
                    "not-authorized",
                    input_truncated=input_truncated,
                ),
            )
            return
        if "incompatible-selection" in text:
            send_json(
                self,
                200,
                decision(
                    request_id,
                    catalog_revision,
                    "semantic-router-stub-v1",
                    "Qwen/Qwen3-0.6B",
                    input_truncated=input_truncated,
                ),
            )
            return
        if "abstain" in text or "timeout" in text or "revoked-fallback" in text:
            send_json(
                self,
                200,
                {
                    "outcome": "abstained",
                    "api_version": "2",
                    "request_id": request_id,
                    "catalog_revision": catalog_revision,
                    "bundle_revision": "semantic-router-stub-v1",
                    "bundle_digest": STUB_BUNDLE_DIGEST,
                    "reason_codes": ["below_threshold"],
                    "alternatives": [],
                    "encoder_revision": "recording-classifier-v1",
                    "input_truncated": input_truncated,
                },
            )
            return
        model = "Qwen/Qwen3-1.7B" if "write an email" in text else "Qwen/Qwen3-0.6B"
        route_id = "writing" if model.endswith("1.7B") else "coding"
        send_json(
            self,
            200,
            decision(
                request_id,
                catalog_revision,
                "semantic-router-stub-v1",
                model,
                route_id,
                input_truncated=input_truncated,
            ),
        )

    def record_and_forward(self, receipt_path: str, body: bytes) -> None:
        append_jsonl(
            receipt_path,
            {
                "method": self.command,
                "path": self.path,
                "request_id": self.headers.get("X-Qualification-Request-ID"),
                "body_base64": base64.b64encode(body).decode("ascii"),
                "body_sha256": hashlib.sha256(body).hexdigest(),
                "body_text": body.decode("utf-8", errors="replace"),
                "authorization_present": self.headers.get("Authorization") is not None,
                "model_header": self.headers.get("X-Model"),
            },
        )
        target = os.environ["PSR_UPSTREAM"]
        host, port_text = target.rsplit(":", 1)
        started = time.monotonic()
        conn = http.client.HTTPConnection(host, int(port_text), timeout=30)
        forwarded_headers: dict[str, str] = {}
        for name, value in self.headers.items():
            if name.lower() not in {"host", "connection", "content-length", "transfer-encoding"}:
                forwarded_headers[name] = value
        conn.request(self.command, self.path, body=body, headers=forwarded_headers)
        upstream = conn.getresponse()
        self.send_response(upstream.status)
        for name, value in upstream.getheaders():
            if name.lower() not in {"content-length", "transfer-encoding", "connection", "date", "server"}:
                self.send_header(name, value)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        first_chunk_seconds: float | None = None
        first_data_event_seconds: float | None = None
        terminal_done_seconds: float | None = None
        chunks = 0
        ending = b""
        terminal_done = False
        try:
            while True:
                chunk = upstream.read1(4096)
                if not chunk:
                    break
                if first_chunk_seconds is None:
                    first_chunk_seconds = time.monotonic() - started
                chunks += 1
                combined = ending + chunk
                if first_data_event_seconds is None and b"data:" in combined:
                    first_data_event_seconds = time.monotonic() - started
                if not terminal_done and b"data: [DONE]" in combined:
                    terminal_done_seconds = time.monotonic() - started
                    terminal_done = True
                ending = combined[-16:]
                self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                self.wfile.write(chunk)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            append_jsonl(
                receipt_path + ".streams",
                {
                    "path": self.path,
                    "status": upstream.status,
                    "first_chunk_seconds": first_chunk_seconds,
                    "first_data_event_seconds": first_data_event_seconds,
                    "terminal_done_seconds": terminal_done_seconds,
                    "elapsed_seconds": time.monotonic() - started,
                    "chunks": chunks,
                    "terminal_done": terminal_done,
                },
            )
            upstream.close()
            conn.close()


def decision(
    request_id: str,
    catalog_revision: str,
    bundle_revision: str,
    model: str,
    route_id: str = "coding",
    *,
    input_truncated: bool = False,
) -> dict[str, object]:
    return {
        "outcome": "selected",
        "api_version": "2",
        "request_id": request_id,
        "catalog_revision": catalog_revision,
        "bundle_revision": bundle_revision,
        "bundle_digest": STUB_BUNDLE_DIGEST,
        "selection": {
            "route_id": route_id,
            "logical_model": model,
            "score": {"kind": "cosine_similarity", "value": 0.9},
            "reason_codes": ["intent_match"],
        },
        "alternatives": [],
        "encoder_revision": "recording-classifier-v1",
        "input_truncated": input_truncated,
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: recording_proxy.py PORT")
    host = os.environ.get("PSR_LISTEN_HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, int(sys.argv[1])), Handler)
    server.serve_forever(poll_interval=0.1)


if __name__ == "__main__":
    main()
