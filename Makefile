.PHONY: help setup report validate external-links check clean

help:
	@echo "make setup           Create .venv and install validation dependencies"
	@echo "make report          Regenerate docs/catalog-report.md"
	@echo "make validate        Validate catalog, local links, and generated report"
	@echo "make external-links  Best-effort concurrent check of canonical URLs"
	@echo "make clean           Remove local caches while preserving docs and catalog"

setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements-dev.txt

report:
	.venv/bin/python scripts/generate_catalog_report.py

validate:
	.venv/bin/python scripts/validate_catalog.py
	.venv/bin/python scripts/validate_markdown_links.py
	.venv/bin/python scripts/generate_catalog_report.py --check

external-links:
	.venv/bin/python scripts/check_external_links.py

check: validate

clean:
	find scripts -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
	@echo "Cleaned local caches; preserved catalog and documentation."
