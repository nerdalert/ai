#!/usr/bin/env python3
"""Render the isolated Kind workload manifest from pinned local inputs."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
from pathlib import Path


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
    for marker, value in config_data.items():
        rendered = rendered.replace(marker, "\n".join("    " + line for line in value.splitlines()))
    for marker, value in replacements.items():
        rendered = rendered.replace(marker, json.dumps(value)[1:-1])
    if "__" in rendered:
        raise SystemExit("rendered manifest contains an unresolved placeholder")
    Path(output_path).write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
