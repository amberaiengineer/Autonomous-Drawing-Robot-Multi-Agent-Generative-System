UV ?= uv

.PHONY: run demo test lint

run:
	$(UV) run python apps/cli.py run

demo:
	$(UV) run python apps/cli.py demo

test:
	$(UV) run pytest -q

lint:
	$(UV) run python -m compileall .
