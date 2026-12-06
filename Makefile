.PHONY: test test-gpu lint format typecheck

test:
	pytest -m "not slow and not gpu"

test-gpu:
	pytest -m gpu --no-cov

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff check --fix src tests
	ruff format src tests

typecheck:
	mypy src
