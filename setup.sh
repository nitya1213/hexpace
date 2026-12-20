#!/usr/bin/env bash
# One-command setup on macOS/Linux: Python env from the lock file, .env, artifact check.
#
#   ./setup.sh [--recreate] [--with-data]
#
#   --recreate   delete and rebuild .venv from scratch
#   --with-data  also unpack nyc-taxi-trip-duration.zip (Kaggle) into data/raw and download the
#                TLC taxi-zone shapefile; only needed to retrain with `python run.py pipeline`
set -euo pipefail
#
# @file setup.sh
# @brief One-command environment setup for macOS and Linux.
# @author nitya
cd "$(dirname "$0")"

recreate=0
with_data=0
for arg in "$@"; do
  case "$arg" in
    --recreate) recreate=1 ;;
    --with-data) with_data=1 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (see --help)" >&2; exit 2 ;;
  esac
done

step() { printf '\033[36m==> %s\033[0m\n' "$1"; }

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Install it, then re-run this script:" >&2
  echo "  https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

python_version="$(tr -d '[:space:]' < .python-version)"
venv_python=".venv/bin/python"

if [ "$recreate" = 1 ] && [ -d .venv ]; then
  step "Removing existing .venv"
  rm -rf .venv
fi
if [ ! -x "$venv_python" ]; then
  step "Creating .venv with Python $python_version"
  uv venv .venv --python "$python_version"
fi
step "Installing locked dependencies (requirements.txt)"
uv pip sync requirements.txt --python "$venv_python"

# LightGBM and XGBoost wheels on macOS link against the OpenMP runtime from Homebrew.
if ! "$venv_python" -c "import lightgbm, xgboost" >/dev/null 2>&1; then
  if [ "$(uname -s)" = "Darwin" ]; then
    echo "LightGBM/XGBoost cannot load the OpenMP runtime. Install it with: brew install libomp" >&2
  else
    "$venv_python" -c "import lightgbm, xgboost"
  fi
  exit 1
fi

if [ ! -f .env ]; then
  cp .env.example .env
  step "Created .env from .env.example"
fi

if [ "$with_data" = 1 ]; then
  step "Unpacking Kaggle data and taxi zones"
  "$venv_python" run.py setup-data
fi

step "Checking the trained artifacts"
"$venv_python" -c "from src.models.artifacts import latest_version; from src.utils.config import load_config; v = latest_version(load_config().path('artifacts_dir')); print('Artifact version:', v) if v else exit('No trained artifacts in artifacts/. Run: python run.py pipeline')"

printf '\n\033[32mSetup complete. Start the app with: ./run.sh\033[0m\n'
