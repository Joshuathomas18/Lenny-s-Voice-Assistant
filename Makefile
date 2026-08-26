# The Lenny Growth Assistant — operator entrypoints.
#
# Windows without GNU make? Every target is a one-line command; the README
# lists the PowerShell equivalent for each.

SHELL := /bin/bash
COMPOSE := docker compose
PY := backend/.venv/bin/python

.DEFAULT_GOAL := help
.PHONY: help setup up down logs ps restart models ingest reindex eval test lint fmt fresh psql shell

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

# ── First run ────────────────────────────────────────────────────────────────

setup: ## Copy .env and pull the local models (run once)
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")
	@$(MAKE) models

models: ## Pull the Ollama models the local demo needs (~2.3GB total)
	ollama pull nomic-embed-text
	ollama pull llama3.2:3b

# ── Run ──────────────────────────────────────────────────────────────────────

up: ## Start db + api + web (one-command startup)
	$(COMPOSE) up --build -d
	@echo "api  -> http://localhost:8000/docs"
	@echo "web  -> http://localhost:5173"
	@echo "ready-> http://localhost:8000/health/ready"

down: ## Stop everything (keeps data)
	$(COMPOSE) down

fresh: ## Stop and DELETE the database volume, then start clean
	$(COMPOSE) down -v
	$(COMPOSE) up --build -d

logs: ## Tail api logs
	$(COMPOSE) logs -f api

ps: ## Show container status
	$(COMPOSE) ps

restart: ## Restart just the api
	$(COMPOSE) restart api

# ── Corpus ───────────────────────────────────────────────────────────────────

ingest: ## Fetch + index the transcripts
	$(COMPOSE) exec api python -m scripts.ingest

reindex: ## Re-embed everything from scratch (after changing embedding model)
	$(COMPOSE) exec api python -m scripts.ingest --reset

eval: ## Retrieval quality report (hit@k on a fixed question set)
	$(COMPOSE) exec api python -m scripts.eval_retrieval

# ── Development ──────────────────────────────────────────────────────────────

test: ## Run the backend test suite
	cd backend && .venv/bin/python -m pytest -q

lint: ## Ruff check
	cd backend && .venv/bin/python -m ruff check app tests

fmt: ## Ruff format
	cd backend && .venv/bin/python -m ruff format app tests

psql: ## Open a psql shell on the running database
	$(COMPOSE) exec db psql -U lenny -d lenny

shell: ## Shell inside the api container
	$(COMPOSE) exec api /bin/bash
