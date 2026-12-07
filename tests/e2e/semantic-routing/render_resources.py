#!/usr/bin/env python3
"""Render the isolated Kind workload manifest from pinned local inputs."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
from pathlib import Path


def native_template(template: str) -> str:
    """Replace only the classifier deployments; preserve Gateway and backend fixtures."""
    docs = []
    for doc in template.split("\n---\n"):
        if "\n  name: llmd-classifier\n" in doc:
            doc = doc.replace("llmd-classifier", "native-classifier").replace("__LLMD_IMAGE__", "__NATIVE_IMAGE__")
            doc = doc.replace("            - {name: LLM_D_SC_LISTEN, value: \"0.0.0.0:50051\"}\n"
                              "            - {name: LLM_D_SC_MODEL_DIR, value: /models}\n"
                              "            - {name: LLM_D_SC_CLASSIFIER, value: complexity}",
                              "            - name: SEMANTIC_ROUTER_TOKEN\n"
                              "              valueFrom:\n"
                              "                secretKeyRef: {name: gateway-test-credentials, key: SEMANTIC_ROUTER_TOKEN}")
            doc = doc.replace("grpc", "http").replace("50051", "8788")
        if "\n  name: classifier-real\n" in doc or "\n  name: classifier-stub\n" in doc:
            doc = "\n".join(line for line in doc.split("\n") if not any(
                name in line for name in ("CLASSIFIER_LISTEN,", "CLASSIFIER_ADMIN_LISTEN,", "CLASSIFIER_MODE,", "containerPort: 8080", "port: 8080")
            ))
            doc = doc.replace("grpc-recorder", "http-recorder").replace("port: admin", "port: http").replace("grpc", "http")
            doc = doc.replace("CLASSIFIER_UPSTREAM, value: \"http://llmd-classifier:50051\"",
                              "NATIVE_CLASSIFIER_UPSTREAM, value: \"http://native-classifier:8788\"")
            if "\n  name: classifier-stub\n" in doc and "\nkind: Deployment\n" in doc:
                doc = doc.replace("          env:", "          env:\n"
                                  "            - {name: NATIVE_CLASSIFIER_UPSTREAM, value: \"http://native-classifier:8788\"}\n"
                                  "            - {name: NATIVE_CLASSIFIER_STUB, value: \"true\"}")
            doc = doc.replace("            - {name: CLASSIFIER_RECEIPTS",
                              "            - name: SEMANTIC_ROUTER_TOKEN\n"
                              "              valueFrom:\n"
                              "                secretKeyRef: {name: gateway-test-credentials, key: SEMANTIC_ROUTER_TOKEN}\n"
                              "            - {name: CLASSIFIER_RECEIPTS")
        if "\nkind: Secret\n" in doc:
            doc = doc.rstrip() + '\n  SEMANTIC_ROUTER_TOKEN: "__NATIVE_TOKEN_B64__"\n'
        docs.append(doc)
    return "\n---\n".join(docs)


def main() -> None:
    if len(sys.argv) != 12:
        raise SystemExit(
            "usage: render_resources.py TEMPLATE OUTPUT NAMESPACE RECEIPTS_PATH "
            "AI_OFF_IMAGE AI_ON_IMAGE VCR_IMAGE VCR_RECORDER_IMAGE "
            "CLASSIFIER_RECORDER_IMAGE LLMD_IMAGE CONFIG_DIR"
        )
    (
        template_path,
        output_path,
        namespace,
        receipts_path,
        ai_off_image,
        ai_on_image,
        vcr_image,
        vcr_recorder_image,
        classifier_recorder_image,
        llmd_image,
        config_dir,
    ) = sys.argv[1:]
    configs = Path(config_dir)
    config_data = {
        "__GATEWAY_OFF_CONFIG__": (configs / "gateway-off.yaml").read_text(encoding="utf-8"),
        "__GATEWAY_ON_CONFIG__": (configs / "gateway-on.yaml").read_text(encoding="utf-8"),
        "__GATEWAY_ROLLBACK_CONFIG__": (configs / "gateway-rollback.yaml").read_text(encoding="utf-8"),
    }
    replacements = {
        "__NAMESPACE__": namespace,
        "__RECEIPTS_NODE_PATH__": receipts_path,
        "__AI_OFF_IMAGE__": ai_off_image,
        "__AI_ON_IMAGE__": ai_on_image,
        "__VCR_IMAGE__": vcr_image,
        "__VCR_RECORDER_IMAGE__": vcr_recorder_image,
        "__CLASSIFIER_RECORDER_IMAGE__": classifier_recorder_image,
        "__LLMD_IMAGE__": llmd_image,
        "__GATEWAY_ON_CONFIG_SHA256__": hashlib.sha256(
            config_data["__GATEWAY_ON_CONFIG__"].encode()
        ).hexdigest(),
        "__PILOT_PASSWORD_B64__": base64.b64encode(
            os.environ["SEMANTIC_ROUTER_PILOT_PASSWORD"].encode()
        ).decode(),
        "__DENIED_PASSWORD_B64__": base64.b64encode(
            os.environ["SEMANTIC_ROUTER_DENIED_PASSWORD"].encode()
        ).decode(),
        "__EMPTY_PASSWORD_B64__": base64.b64encode(
            os.environ["SEMANTIC_ROUTER_EMPTY_PASSWORD"].encode()
        ).decode(),
        "__LARGE_ONLY_PASSWORD_B64__": base64.b64encode(
            os.environ["SEMANTIC_ROUTER_LARGE_ONLY_PASSWORD"].encode()
        ).decode(),
    }
    rendered = Path(template_path).read_text(encoding="utf-8")
    if os.environ.get("SEMANTIC_ROUTING_BACKEND") == "native":
        rendered = native_template(rendered)
        replacements.pop("__LLMD_IMAGE__")
        replacements["__NATIVE_IMAGE__"] = llmd_image
        replacements["__NATIVE_TOKEN_B64__"] = base64.b64encode(os.environ["SEMANTIC_ROUTER_TOKEN"].encode()).decode()
    for marker, value in config_data.items():
        rendered = rendered.replace(marker, "\n".join("    " + line for line in value.splitlines()))
    for marker, value in replacements.items():
        rendered = rendered.replace(marker, json.dumps(value)[1:-1])
    if "__" in rendered:
        raise SystemExit("rendered manifest contains an unresolved placeholder")
    Path(output_path).write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
