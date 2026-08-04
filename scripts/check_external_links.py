#!/usr/bin/env python3
"""Best-effort concurrent status check for canonical catalog URLs."""

from __future__ import annotations

import argparse
import concurrent.futures
import ssl
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog" / "resources.yaml"


def check(url: str, timeout: float) -> tuple[str, int | str]:
    request = urllib.request.Request(url, headers={"User-Agent": "awesome-post-training-link-check/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=ssl.create_default_context()) as response:
            return url, response.status
    except urllib.error.HTTPError as error:
        return url, error.code
    except Exception as error:  # Network failures are reported, not hidden.
        return url, type(error).__name__


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=15)
    args = parser.parse_args()
    data = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    urls = sorted({resource["url"] for resource in data["resources"]})
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(check, url, args.timeout) for url in urls]
        for future in concurrent.futures.as_completed(futures):
            url, status = future.result()
            ok = isinstance(status, int) and status < 400
            failures += int(not ok)
            print(f"{'OK' if ok else 'WARN':4} {status!s:20} {url}")
    print(f"checked {len(urls)} URLs; {failures} warnings")
    return 0  # Hosted sites often rate-limit bots, so warnings are review input.


if __name__ == "__main__":
    raise SystemExit(main())
