#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

APP_HOST="${APP_HOST:-127.0.0.1}"
APP_PORT="${APP_PORT:-5000}"

usage() {
  cat <<'USAGE'
Usage:
  ./scripts/project.sh setup        Install app dependencies with uv
  ./scripts/project.sh setup-ml     Install app + model loading dependencies
  ./scripts/project.sh setup-train  Install full training/notebook dependencies
  ./scripts/project.sh spacy-sm     Install spaCy small English model
  ./scripts/project.sh spacy-lg     Install spaCy large English model
  ./scripts/project.sh train        Run notebook-export training script
  ./scripts/project.sh embeddings   Rebuild models/vocab_embeddings.pkl
  ./scripts/project.sh analyze      Run resource utilization analysis
  ./scripts/project.sh run          Start the Flask web app
  ./scripts/project.sh all          setup-train, train, analyze, then run

Environment:
  APP_HOST=127.0.0.1 APP_PORT=5000 ./scripts/project.sh run

Notes:
  - Training is heavy and may download large Word2Vec/spaCy assets.
  - Large model/data files are tracked with Git LFS.
  - Use Ctrl+C to stop the Flask server.
USAGE
}

require_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    cat >&2 <<'ERROR'
uv is not installed.

Install on Linux/macOS:
  curl -LsSf https://astral.sh/uv/install.sh | sh

Install on Windows PowerShell:
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
ERROR
    exit 1
  fi
}

setup() {
  require_uv
  uv sync
}

setup_ml() {
  require_uv
  uv sync --extra ml
}

setup_train() {
  require_uv
  uv sync --extra training
}

spacy_sm() {
  require_uv
  uv run python -m spacy download en_core_web_sm
}

spacy_lg() {
  require_uv
  uv run python -m spacy download en_core_web_lg
}

train_models() {
  require_uv
  setup_train
  spacy_lg
  uv run python notebooks/fake_news_classifier.py
}

build_embeddings() {
  require_uv
  uv sync --extra embeddings
  spacy_sm
  uv run python build_vocab_embeddings.py
}

analyze_resources() {
  require_uv
  setup_train
  uv run python "analysis/resource_utilization/Resource Utilization Analysis.py"
}

run_app() {
  require_uv
  setup_ml
  uv run flask --app app run --host "$APP_HOST" --port "$APP_PORT" --debug
}

command="${1:-help}"

case "$command" in
  setup)
    setup
    ;;
  setup-ml)
    setup_ml
    ;;
  setup-train)
    setup_train
    ;;
  spacy-sm)
    spacy_sm
    ;;
  spacy-lg)
    spacy_lg
    ;;
  train)
    train_models
    ;;
  embeddings)
    build_embeddings
    ;;
  analyze)
    analyze_resources
    ;;
  run)
    run_app
    ;;
  all)
    setup_train
    spacy_lg
    uv run python notebooks/fake_news_classifier.py
    uv run python "analysis/resource_utilization/Resource Utilization Analysis.py"
    uv run flask --app app run --host "$APP_HOST" --port "$APP_PORT" --debug
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: $command" >&2
    echo >&2
    usage >&2
    exit 1
    ;;
esac
