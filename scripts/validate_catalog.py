#!/usr/bin/env python3
"""Validate the catalog schema plus curation invariants not expressible in JSON Schema."""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlparse

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog" / "resources.yaml"
SCHEMA = ROOT / "catalog" / "schema.json"


def parsed_date(raw: str, context: str) -> date:
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError as error:
        raise ValueError(f"invalid date for {context}: {raw}") from error


def duplicate_values(values: list[str]) -> list[str]:
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if count > 1)


def main() -> int:
    data = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(
        schema, format_checker=jsonschema.FormatChecker()
    )
    errors = sorted(validator.iter_errors(data), key=lambda error: list(error.path))
    if errors:
        for error in errors:
            location = ".".join(str(item) for item in error.path) or "<root>"
            print(f"schema error at {location}: {error.message}", file=sys.stderr)
        return 1

    resources = data["resources"]
    for field in ("id", "url"):
        found = duplicate_values([resource[field] for resource in resources])
        if found:
            print(f"duplicate {field}: {', '.join(found)}", file=sys.stderr)
            return 1

    catalog_date = parsed_date(data["reviewed"], "catalog")
    if catalog_date > date.today():
        print("catalog review date is in the future", file=sys.stderr)
        return 1

    for resource in resources:
        resource_date = parsed_date(resource["reviewed"], resource["id"])
        if resource_date > catalog_date:
            print(f"{resource['id']} is newer than the catalog review", file=sys.stderr)
            return 1
        if not resource["why"].endswith("."):
            print(f"why must end with a period: {resource['id']}", file=sys.stderr)
            return 1
        for url in [resource["url"], *resource.get("sources", [])]:
            parsed = urlparse(url)
            if parsed.scheme != "https" or not parsed.netloc:
                print(f"invalid HTTPS URL for {resource['id']}: {url}", file=sys.stderr)
                return 1

    print(f"validated {len(resources)} resources (catalog {data['version']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
