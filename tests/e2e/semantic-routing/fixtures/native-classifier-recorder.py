#!/usr/bin/env python3
"""Record synthetic classification traffic in the existing replay receipt format."""

import hmac
import json
import os
import select
import socket
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

RECEIPTS = Path(os.environ["CLASSIFIER_RECEIPTS"])
UPSTREAM = os.environ["NATIVE_CLASSIFIER_UPSTREAM"]
IS_STUB = os.environ.get("NATIVE_CLASSIFIER_STUB") == "true"
TOKEN = "Bearer " + os.environ["SEMANTIC_ROUTER_TOKEN"]
LOCK = Lock()
MODE = "valid"


def record(event, request_id, **fields):
    with LOCK, RECEIPTS.open("a", encoding="utf-8") as out:
        out.write(json.dumps(dict(event=event, request_id=request_id, **fields)) + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def respond(self, status, payload=None):
        body = json.dumps(payload).encode() if payload is not None else b""
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return False
        return True

    def do_GET(self):
        self.respond(200 if self.path == "/healthz" else 404)

    def do_POST(self):
        global MODE
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 131072:
            self.respond(413)
            return
        raw = self.rfile.read(size)
        if self.path == "/mode" and IS_STUB:
            mode = raw.decode()
            if mode not in {"valid", "wrong_revision", "invalid_rank", "overload", "remote_timeout", "timeout"}:
                self.respond(400)
                return
            with LOCK:
                MODE = mode
            self.respond(204)
            return
        if self.path != "/v1/classifications" or not hmac.compare_digest(
            self.headers.get("Authorization", ""), TOKEN
        ):
            self.respond(401)
            return
        payload = json.loads(raw)
        request_id = payload["request_id"]
        with LOCK:
            mode = MODE
        record("request", request_id, context=payload["text"], context_completeness="Full",
               signals=["complexity"], session_id="", mode=mode,
               deadline_ms=payload["deadline_ms"], received_at_unix_ms=time.time_ns() // 1_000_000)
        started = time.monotonic()
        if IS_STUB and mode == "timeout":
            readable, _, _ = select.select([self.connection], [], [], 5)
            if readable:
                try:
                    closed = not self.connection.recv(1, socket.MSG_PEEK)
                except ConnectionResetError:
                    closed = True
                if closed:
                    record("cancelled", request_id, finished_at_unix_ms=time.time_ns() // 1_000_000)
                    return
        if IS_STUB and mode in {"overload", "remote_timeout"}:
            self.respond(429 if mode == "overload" else 504)
            return
        request = urllib.request.Request(UPSTREAM + self.path, raw, headers={
            "Content-Type": "application/json", "Authorization": TOKEN,
        })
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                evidence = json.load(response)
        except urllib.error.HTTPError as error:
            self.respond(error.code)
            return
        if IS_STUB and mode == "wrong_revision":
            evidence["artifacts"]["model_revision"] = "wrong"
        if IS_STUB and mode == "invalid_rank":
            evidence["ranks"].append(evidence["ranks"][0])
        record("response", request_id, **evidence["artifacts"], ranked=evidence["ranks"],
               score_kind=evidence["score_kind"], input_tokens=evidence["input_tokens"],
               latency_ms=(time.monotonic() - started) * 1000)
        self.respond(200, evidence)


ThreadingHTTPServer((os.environ.get("CLASSIFIER_HOST", "0.0.0.0"), int(os.environ.get("CLASSIFIER_PORT", "50051"))), Handler).serve_forever()
