#!/usr/bin/env python3
"""Reuse the qualified gateway fixture chains with a native-only classifier binding."""

import hashlib
import json
from pathlib import Path
import shutil
import sys


def artifact_digest(manifest):
    return hashlib.sha256(
        ":".join(manifest[key + "_sha256"] for key in ("weights", "tokenizer", "config", "anchors")).encode()
    ).hexdigest()


def prepare(source, destination, manifest, real_endpoint="classifier-real:50051", stub_endpoint="classifier-stub:50051"):
    shutil.copytree(source, destination)
    config = destination / "gateway-on.yaml"
    body = config.read_text(encoding="utf-8")
    for name, endpoint in (("real", real_endpoint), ("stub", stub_endpoint)):
        old = (
            "        semantic:\n"
            "          classifier:\n"
            f"            endpoint: http://classifier-{name}:50051\n"
        )
        new = (
            f"        outbound_chain: native-classifier-{name}\n"
            "        semantic:\n"
            "          classifier:\n"
            f"            artifact_sha256: {artifact_digest(manifest)}\n"
            "            token_env: SEMANTIC_ROUTER_TOKEN\n"
        )
        if body.count(old) != 1:
            raise ValueError(f"expected exactly one {name} classifier configuration")
        body = body.replace(old, new)
        chain = f"""  - name: native-classifier-{name}
    filters:
      - filter: router
        routes:
          - path: /v1/classifications
            cluster: native-classifier-{name}
      - filter: load_balancer
        clusters:
          - name: native-classifier-{name}
            endpoints: ["{endpoint}"]

"""
        body = body.replace("insecure_options:\n", chain + "insecure_options:\n", 1)
    body = body.replace("            timeout_ms: 1000", "            timeout_ms: 3000", 1)
    config.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    src, dst, pins = map(Path, sys.argv[1:])
    prepare(src, dst, json.loads(pins.read_text()))
