#!/usr/bin/env python3
"""Check local Markdown links and anchors without requiring network access."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")


def anchors(path: Path) -> set[str]:
    found: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            continue
        heading = line.lstrip("#").strip().lower()
        slug = re.sub(r"[^\w\- ]", "", heading, flags=re.UNICODE)
        found.add(re.sub(r"[ _]+", "-", slug).strip("-"))
    return found


def main() -> int:
    failures: list[str] = []
    files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    for source in files:
        for raw in LINK.findall(source.read_text(encoding="utf-8")):
            target = raw.strip().split()[0].strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme in {"http", "https", "mailto"}:
                continue
            path = (source.parent / unquote(parsed.path)).resolve() if parsed.path else source
            try:
                path.relative_to(ROOT)
            except ValueError:
                failures.append(f"{source.relative_to(ROOT)}: link escapes repository: {target}")
                continue
            if not path.exists():
                failures.append(f"{source.relative_to(ROOT)}: missing {target}")
            elif parsed.fragment and path.suffix == ".md" and unquote(parsed.fragment).lower() not in anchors(path):
                failures.append(f"{source.relative_to(ROOT)}: missing anchor {target}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"validated local links in {len(files)} Markdown files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
