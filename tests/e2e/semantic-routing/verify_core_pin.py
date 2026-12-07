#!/usr/bin/env python3
"""Read and validate the exact Praxis Core revision resolved by Praxis AI."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ai_checkout", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--core-checkout", type=Path)
    args = parser.parse_args()
    root = args.ai_checkout
    output = args.output_json
    manifest = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))
    required = {
        "praxis": "praxis-proxy",
        "praxis-core": "praxis-proxy-core",
        "praxis-filter": "praxis-proxy-filter",
        "praxis-protocol": "praxis-proxy-protocol",
        "praxis-tls": "praxis-proxy-tls",
    }
    git_url = "https://github.com/nerdalert/praxis"
    dependencies = manifest.get("workspace", {}).get("dependencies", {})
    packages = {item["name"]: item for item in lock.get("package", []) if item["name"] in required.values()}
    revisions = set()
    for dependency, package in required.items():
        spec = dependencies.get(dependency)
        if not isinstance(spec, dict) or spec.get("git") != git_url:
            raise SystemExit(f"Cargo.toml {dependency} must use {git_url}: {spec!r}")
        revision = spec.get("rev")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise SystemExit(f"Cargo.toml {dependency} must pin a full commit SHA: {spec!r}")
        revisions.add(revision)
    if len(revisions) != 1:
        raise SystemExit(f"AI workspace Praxis dependencies resolve to different revisions: {sorted(revisions)}")
    core_sha = next(iter(revisions))
    observed = {}
    for dependency, package in required.items():
        spec = dependencies.get(dependency)
        if not isinstance(spec, dict) or spec.get("git") != git_url or spec.get("rev") != core_sha:
            raise SystemExit(f"Cargo.toml {dependency} must pin {git_url} at {core_sha}: {spec!r}")
        entry = packages.get(package)
        expected_source = f"git+{git_url}?rev={core_sha}#{core_sha}"
        if entry is None or entry.get("source") != expected_source:
            raise SystemExit(f"Cargo.lock {package} must pin {expected_source}: {entry!r}")
        observed[dependency] = {"package": package, "rev": core_sha, "source": expected_source}
    if args.core_checkout:
        import subprocess

        core_root = args.core_checkout
        head = subprocess.run(
            ["git", "-C", str(core_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if head != core_sha:
            raise SystemExit(f"Core checkout HEAD {head} does not match AI Cargo.lock {core_sha}")
        status = subprocess.run(
            ["git", "-C", str(core_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if status:
            raise SystemExit(f"Core checkout must be clean: {status}")
    output.write_text(
        json.dumps({"core_revision": core_sha, "dependencies": observed}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(core_sha)


if __name__ == "__main__":
    main()
