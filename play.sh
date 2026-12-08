#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/'; exit 1; }
exec uv run python arena.py
