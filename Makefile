.PHONY: help install install-backend install-frontend dev dev-backend dev-api dev-frontend test lint format docker-up docker-down docker-logs clean

help:
	@echo "Targets:"
	@echo "  install         install backend + frontend deps"
	@echo "  dev             run service + api + frontend locally (3 panes)"
	@echo "  dev-backend     run the inference pubsub service"
	@echo "  dev-api         run the FastAPI control plane"
	@echo "  dev-frontend    run the Vite dev server"
	@echo "  test            run backend tests"
	@echo "  lint            ruff (py) + eslint (ts)"
	@echo "  docker-up       docker compose up --build"
	@echo "  docker-down     docker compose down -v"
	@echo "  docker-logs     tail compose logs"
	@echo "  clean           remove caches & build artefacts"

install: install-backend install-frontend

install-backend:
	cd backend && python -m pip install -U pip && pip install -e ".[dev]"

install-frontend:
	cd frontend && npm install

dev-backend:
	cd backend && python scripts/run_service.py

dev-api:
	cd backend && python scripts/run_api.py

dev-frontend:
	cd frontend && npm run dev

dev:
	@echo "Open three terminals and run: make dev-backend / make dev-api / make dev-frontend"

test:
	cd backend && pytest -q

lint:
	cd backend && ruff check src tests
	cd frontend && npm run lint

format:
	cd backend && ruff format src tests
	cd frontend && npm run format

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v

docker-logs:
	docker compose logs -f --tail=200

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
	rm -rf backend/build backend/dist backend/*.egg-info
	rm -rf frontend/dist frontend/.vite
