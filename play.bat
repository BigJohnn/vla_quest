@echo off
cd /d "%~dp0"
where uv >nul 2>nul || (echo Install uv first: https://docs.astral.sh/uv/getting-started/installation/ & pause & exit /b 1)
uv run python arena.py
pause
