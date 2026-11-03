#!/usr/bin/env bash
# Linux/macOS helper (the project's main target is Windows: see run.ps1)
cd "$(dirname "$0")" && . .venv/bin/activate && exec python -m uvicorn app.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
