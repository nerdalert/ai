#!/usr/bin/env python3
"""Prepare the pinned llm-d model files and verify every file digest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    pins = json.loads((script_dir / "pins.json").read_text(encoding="utf-8"))
    lock = script_dir / "artifacts.sha256"
    expected: dict[str, str] = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        checksum, relative = line.split(maxsplit=1)
        expected[relative.strip()] = checksum

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    repository = pins["model"]["repository"]
    revision = pins["model"]["revision"]
    for relative, expected_digest in expected.items():
        destination = output_dir / relative
        if destination.is_file() and digest(destination) == expected_digest:
            print(f"verified existing {relative} sha256={expected_digest}")
            continue
        if destination.exists():
            raise SystemExit(f"existing artifact does not match the pinned digest: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repository}/resolve/{revision}/{relative}"
        temporary = destination.with_name(destination.name + ".download")
        request = urllib.request.Request(url, headers={"User-Agent": "praxis-ai-semantic-routing-e2e/1"})
        print(f"downloading {repository}@{revision}/{relative}", flush=True)
        try:
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as target:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
        except (OSError, urllib.error.URLError) as error:
            temporary.unlink(missing_ok=True)
            raise SystemExit(f"artifact download failed for {relative}: {error}") from error
        actual = digest(temporary)
        if actual != expected_digest:
            temporary.unlink(missing_ok=True)
            raise SystemExit(
                f"digest mismatch for {relative}: expected {expected_digest}, received {actual}"
            )
        os.replace(temporary, destination)
        print(f"prepared {relative} sha256={actual}")

    print(f"artifact directory verified: {output_dir}")
    print(f"source: {repository}@{revision}")
    print(f"taxonomy: {pins['classifier']['taxonomy_revision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
