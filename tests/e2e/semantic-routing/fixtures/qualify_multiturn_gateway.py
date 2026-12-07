#!/usr/bin/env python3
"""Exercise the task-owned classifier recorder and two VCR routes through Praxis."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from http.client import HTTPConnection
from pathlib import Path
from typing import Any


EVIDENCE = Path(os.environ["QUALIFICATION_EVIDENCE_DIR"])
AUTO_PORT = int(os.environ["GATEWAY_AUTO_PORT"])
EXPLICIT_PORT = int(os.environ["GATEWAY_EXPLICIT_PORT"])
BASELINE_PORT = int(os.environ["GATEWAY_BASELINE_PORT"])
CLASSIFIER_ADMIN = os.environ["CLASSIFIER_ADMIN_URL"].rstrip("/")
SMALL_MODEL = "Qwen/Qwen3-0.6B"
LARGE_MODEL = "Qwen/Qwen3-1.7B"
PASSWORDS = {
    "pilot-user": os.environ["SEMANTIC_ROUTER_PILOT_PASSWORD"],
    "denied-user": os.environ["SEMANTIC_ROUTER_DENIED_PASSWORD"],
    "empty-user": os.environ["SEMANTIC_ROUTER_EMPTY_PASSWORD"],
    "large-only-user": os.environ["SEMANTIC_ROUTER_LARGE_ONLY_PASSWORD"],
}


def records(name: str) -> list[dict[str, Any]]:
    path = EVIDENCE / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def class_requests() -> list[dict[str, Any]]:
    return [row for row in records("classifier.jsonl") if row.get("event") == "request"]


def backend_rows(name: str) -> list[dict[str, Any]]:
    return records(name)


def set_classifier_mode(mode: str) -> None:
    request = urllib.request.Request(
        CLASSIFIER_ADMIN + "/mode",
        data=mode.encode(),
        headers={"Content-Type": "text/plain"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=3) as response:
        if response.status != 204:
            raise AssertionError(f"classifier mode update returned {response.status}")


def wait_for(predicate: Any, description: str, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {description}")


def make_body(
    *,
    content: str,
    user: str,
    model: str = SMALL_MODEL,
    messages: list[dict[str, str]] | None = None,
    max_tokens: int = 32,
    stream: bool = False,
) -> bytes:
    payload = {
        "model": model,
        "messages": messages or [{"role": "user", "content": content}],
        "max_completion_tokens": max_tokens,
        "stream": stream,
        "user": user,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


def post_gateway(
    port: int,
    body: bytes,
    *,
    username: str | None = None,
    password: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    if username is not None:
        raw = f"{username}:{password or ''}".encode()
        headers["Authorization"] = "Basic " + base64.b64encode(raw).decode()
    headers.update(extra_headers or {})
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("POST", "/v1/chat/completions", body=body, headers=headers)
        response = connection.getresponse()
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        return response.status, response_headers, response.read()
    finally:
        connection.close()


def post_stream(port: int, body: bytes) -> tuple[int, dict[str, str], bytes, float, float]:
    headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    connection = HTTPConnection("127.0.0.1", port, timeout=15.0)
    try:
        connection.request("POST", "/v1/chat/completions", body=body, headers=headers)
        response = connection.getresponse()
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        started = time.monotonic()
        first_event: float | None = None
        terminal: float | None = None
        chunks: list[bytes] = []
        while True:
            line = response.readline()
            if not line:
                break
            chunks.append(line)
            if first_event is None and line.startswith(b"data:"):
                first_event = time.monotonic() - started
            if line.strip() == b"data: [DONE]":
                terminal = time.monotonic() - started
        return response.status, response_headers, b"".join(chunks), first_event or -1.0, terminal or -1.0
    finally:
        connection.close()


def decoded_backend(row: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    body = base64.b64decode(row["body_base64"])
    return body, json.loads(body)


def assert_no_dispatch(call: Any, label: str) -> None:
    before = (len(class_requests()), len(backend_rows("backend-small.jsonl")), len(backend_rows("backend-large.jsonl")))
    status, _headers, _body = call()
    after = (len(class_requests()), len(backend_rows("backend-small.jsonl")), len(backend_rows("backend-large.jsonl")))
    if before != after:
        raise AssertionError(f"{label}: expected no classifier or inference call, counts {before} -> {after}")
    if status not in (400, 401, 403):
        raise AssertionError(f"{label}: expected a client rejection, got HTTP {status}")


def check_auto_route(
    *, user: str, password: str, body: bytes, expected_model: str, spoof_header: bool = False
) -> dict[str, Any]:
    before_classifier = len(class_requests())
    before_small = len(backend_rows("backend-small.jsonl"))
    before_large = len(backend_rows("backend-large.jsonl"))
    headers = {"X-Gateway-Model-Name": SMALL_MODEL} if spoof_header else None
    status, response_headers, response_body = post_gateway(
        AUTO_PORT, body, username=user, password=password, extra_headers=headers
    )
    if status != 200:
        raise AssertionError(f"auto route {user}: expected HTTP 200, got {status}: {response_body[:300]!r}")
    if response_headers.get("x-gateway-model-name") != expected_model:
        raise AssertionError(f"auto route {user}: public model header was {response_headers.get('x-gateway-model-name')!r}")
    small_after = backend_rows("backend-small.jsonl")
    large_after = backend_rows("backend-large.jsonl")
    new_small = small_after[before_small:]
    new_large = large_after[before_large:]
    target = new_small if expected_model == SMALL_MODEL else new_large
    other = new_large if expected_model == SMALL_MODEL else new_small
    if len(target) != 1 or other:
        raise AssertionError(
            f"auto route {user}: expected one receipt at {expected_model} and zero elsewhere, "
            f"got small={len(new_small)} large={len(new_large)}"
        )
    if len(class_requests()) - before_classifier != 1:
        raise AssertionError(f"auto route {user}: expected exactly one classifier request")
    request = class_requests()[-1]
    if request.get("context_completeness") != "Full" or request.get("session_id") != "":
        raise AssertionError("classifier request must be FULL with an empty stateless session ID")
    if request.get("signals") != ["complexity"]:
        raise AssertionError(f"unexpected classifier signals: {request.get('signals')!r}")
    classifier_responses = [
        row
        for row in records("classifier.jsonl")
        if row.get("event") == "response" and row.get("request_id") == request.get("request_id")
    ]
    if len(classifier_responses) != 1:
        raise AssertionError("successful classifier call must have one correlated response receipt")
    classifier_response = classifier_responses[0]
    if classifier_response.get("model_revision") != "c5f55ef419d268ba843c544dc00988d1e9878044":
        raise AssertionError("classifier response revision did not match the pinned model")
    _raw, forwarded = decoded_backend(target[0])
    if forwarded.get("model") != expected_model or forwarded.get("max_completion_tokens") != 64:
        raise AssertionError(f"backend body did not carry selected model and explicit output limit: {forwarded!r}")
    if target[0].get("path") != "/v1/chat/completions" or target[0].get("authorization_present"):
        raise AssertionError("backend path or authorization header was incorrect")
    if forwarded.get("messages") != json.loads(body).get("messages"):
        raise AssertionError("model commit changed the ordered inference history")
    return {
        "user": user,
        "expected_model": expected_model,
        "backend_receipt": target[0],
        "classifier_request": request,
        "classifier_response": classifier_response,
        "response_body_sha256": __import__("hashlib").sha256(response_body).hexdigest(),
    }


def main() -> None:
    for name in ("classifier.jsonl", "backend-small.jsonl", "backend-large.jsonl"):
        (EVIDENCE / name).touch(exist_ok=True)
    summary: dict[str, Any] = {"result": "running", "checks": []}

    set_classifier_mode("forward")
    no_auth_body = make_body(content="No credentials", user="no-auth", max_tokens=64)
    assert_no_dispatch(lambda: post_gateway(AUTO_PORT, no_auth_body), "missing auth")
    assert_no_dispatch(
        lambda: post_gateway(AUTO_PORT, no_auth_body, username="pilot-user", password="wrong"), "invalid auth"
    )
    assert_no_dispatch(
        lambda: post_gateway(AUTO_PORT, no_auth_body, username="denied-user", password=PASSWORDS["denied-user"]),
        "disclosure denial",
    )
    assert_no_dispatch(
        lambda: post_gateway(AUTO_PORT, no_auth_body, username="empty-user", password=PASSWORDS["empty-user"]),
        "empty eligible model set",
    )
    summary["checks"].append("pre-disclosure denials had zero classifier and inference receipts")

    simple = make_body(content="What is the capital of Portugal?", user="full-simple", model=LARGE_MODEL, max_tokens=64)
    summary["checks"].append(
        check_auto_route(user="pilot-user", password=PASSWORDS["pilot-user"], body=simple, expected_model=SMALL_MODEL)
    )
    reasoning_messages = [
        {"role": "user", "content": "Prove by induction that the sum of the first n odd numbers is n squared."},
        {"role": "assistant", "content": "Use the base case, then add the next odd number to the induction hypothesis."},
        {"role": "user", "content": "Give me the answer."},
    ]
    reasoning = make_body(content="", user="full-reasoning", messages=reasoning_messages, model=SMALL_MODEL, max_tokens=64)
    summary["checks"].append(
        check_auto_route(
            user="pilot-user",
            password=PASSWORDS["pilot-user"],
            body=reasoning,
            expected_model=LARGE_MODEL,
            spoof_header=True,
        )
    )
    summary["checks"].append("both classifier choices committed the selected model and output limit to the backend body")

    before = (len(class_requests()), len(backend_rows("backend-small.jsonl")), len(backend_rows("backend-large.jsonl")))
    set_classifier_mode("wrong_revision")
    wrong_revision = make_body(content="Prove an invariant", user="wrong-revision", max_tokens=64)
    status, _headers, _body = post_gateway(
        AUTO_PORT, wrong_revision, username="pilot-user", password=PASSWORDS["pilot-user"]
    )
    after = (len(class_requests()), len(backend_rows("backend-small.jsonl")), len(backend_rows("backend-large.jsonl")))
    if status != 502 or after[0] != before[0] + 1 or after[1:] != before[1:]:
        raise AssertionError(f"wrong classifier revision must be rejected before inference (HTTP {status}, {before}->{after})")
    set_classifier_mode("invalid_rank")
    invalid_rank = make_body(content="Prove a property", user="invalid-rank", max_tokens=64)
    before = (len(class_requests()), len(backend_rows("backend-small.jsonl")), len(backend_rows("backend-large.jsonl")))
    status, _headers, _body = post_gateway(
        AUTO_PORT, invalid_rank, username="pilot-user", password=PASSWORDS["pilot-user"]
    )
    after = (len(class_requests()), len(backend_rows("backend-small.jsonl")), len(backend_rows("backend-large.jsonl")))
    if status != 502 or after[0] != before[0] + 1 or after[1:] != before[1:]:
        raise AssertionError(f"malformed ranked evidence must be rejected before inference (HTTP {status}, {before}->{after})")
    summary["checks"].append("wrong revision and malformed ranking each produced zero backend receipts")

    set_classifier_mode("abstain")
    before_small = len(backend_rows("backend-small.jsonl"))
    before_large = len(backend_rows("backend-large.jsonl"))
    before_class = len(class_requests())
    abstain_body = make_body(content="Classify this if possible", user="abstain-fallback", max_tokens=64)
    status, _headers, _body = post_gateway(
        AUTO_PORT, abstain_body, username="pilot-user", password=PASSWORDS["pilot-user"]
    )
    small_after = backend_rows("backend-small.jsonl")
    large_after = backend_rows("backend-large.jsonl")
    if status != 200 or len(small_after) != before_small + 1 or len(large_after) != before_large:
        raise AssertionError("authorized abstention fallback must dispatch once to its configured model")
    if len(class_requests()) != before_class + 1:
        raise AssertionError("abstention fallback must follow exactly one classifier request")
    before_small = len(backend_rows("backend-small.jsonl"))
    before_large = len(backend_rows("backend-large.jsonl"))
    no_fallback = make_body(content="Classify this if possible", user="fallback-not-entitled", max_tokens=64)
    status, _headers, _body = post_gateway(
        AUTO_PORT,
        no_fallback,
        username="large-only-user",
        password=PASSWORDS["large-only-user"],
    )
    if status != 403 or len(backend_rows("backend-small.jsonl")) != before_small or len(backend_rows("backend-large.jsonl")) != before_large:
        raise AssertionError("ineligible fallback must be rejected without inference dispatch")
    summary["checks"].append("abstention fallback dispatched once; ineligible fallback was denied before inference")

    set_classifier_mode("forward")
    raw_stream = (
        b'{ "model" : "Qwen/Qwen3-0.6B", "messages" : '
        b'[{"role":"user","content":"Tell me one short fact."}], '
        b'"max_completion_tokens" : 8, "stream" : true, "user" : "explicit-byte-check" }'
    )
    class_before = len(class_requests())
    for port, label in ((EXPLICIT_PORT, "feature-on respect-client"), (BASELINE_PORT, "feature-off baseline")):
        backend_before = len(backend_rows("backend-small.jsonl"))
        status, headers, stream_body, first, terminal = post_stream(port, raw_stream)
        if status != 200 or b"data: [DONE]" not in stream_body:
            raise AssertionError(f"{label}: stream did not complete with [DONE]")
        if first < 0 or terminal < 0 or first >= terminal:
            raise AssertionError(f"{label}: no progressive SSE evidence ({first=}, {terminal=})")
        new_rows = backend_rows("backend-small.jsonl")[backend_before:]
        if len(new_rows) != 1 or base64.b64decode(new_rows[0]["body_base64"]) != raw_stream:
            raise AssertionError(f"{label}: explicit request bytes changed or backend receipt count was not one")
        if headers.get("x-gateway-model-name") != SMALL_MODEL and label.startswith("feature-on"):
            raise AssertionError("respect-client response did not report the public effective model")
    if len(class_requests()) != class_before:
        raise AssertionError("explicit-model traffic must bypass the classifier")
    streams = records("backend-small.jsonl.streams")
    if len(streams) < 2 or any(not row.get("terminal_done") for row in streams[-2:]):
        raise AssertionError("both explicit paths must stream through [DONE]")
    summary["checks"].append("explicit request bytes matched feature-on and feature-off; both delivered progressive SSE")

    # Hold the only classifier slot with a delayed request. A second auto request
    # must be rejected as overloaded while explicit traffic remains available.
    set_classifier_mode("timeout")
    slow_body = make_body(content="Prove this slowly", user="slot-owner", max_tokens=1)
    second_body = make_body(content="What is 1+1?", user="slot-contender", max_tokens=1)
    slot_before_class = len(class_requests())
    slot_before_small = len(backend_rows("backend-small.jsonl"))
    slot_before_large = len(backend_rows("backend-large.jsonl"))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            slow_future = pool.submit(
                post_gateway,
                AUTO_PORT,
                slow_body,
                username="pilot-user",
                password=PASSWORDS["pilot-user"],
            )
            wait_for(lambda: len(class_requests()) >= slot_before_class + 1, "classifier slot owner request")
            contender_status, _headers, _body = post_gateway(
                AUTO_PORT,
                second_body,
                username="pilot-user",
                password=PASSWORDS["pilot-user"],
            )
            if contender_status != 429:
                raise AssertionError(f"saturated auto classifier slot should return 429, got {contender_status}")
            explicit_status, _headers, _body = post_gateway(
                EXPLICIT_PORT, make_body(content="Answer briefly", user="parallel-explicit", max_tokens=1)
            )
            if explicit_status != 200:
                raise AssertionError(f"explicit request should complete while the auto slot is occupied, got {explicit_status}")
            slow_status, _headers, _body = slow_future.result(timeout=3)
            if slow_status != 200:
                raise AssertionError(f"configured timeout fallback should complete, got {slow_status}")
    finally:
        set_classifier_mode("forward")
    timeout_small = len(backend_rows("backend-small.jsonl")) - slot_before_small
    timeout_large = len(backend_rows("backend-large.jsonl")) - slot_before_large
    if timeout_small != 2 or timeout_large != 0:
        raise AssertionError(f"timeout fallback and parallel explicit route should produce two small receipts, got {timeout_small=}, {timeout_large=}")
    wait_for(
        lambda: any(row.get("event") == "cancelled" for row in records("classifier.jsonl")),
        "fixture cancellation receipt after timeout",
    )
    summary["checks"].append("classifier saturation rejected auto work while explicit traffic completed")

    summary["classifier_receipts"] = records("classifier.jsonl")
    summary["backend_small_receipts"] = backend_rows("backend-small.jsonl")
    summary["backend_large_receipts"] = backend_rows("backend-large.jsonl")
    summary["stream_receipts"] = records("backend-small.jsonl.streams")
    summary["result"] = "passed"
    output = EVIDENCE / "qualification.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"result": summary["result"], "checks": summary["checks"]}, indent=2))


if __name__ == "__main__":
    main()
