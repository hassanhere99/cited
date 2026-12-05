.PHONY: install lint fmt test up down logs

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest -m "not integration"

up:
	docker compose up -d --build --wait

down:
	docker compose down

logs:
	docker compose logs -f
