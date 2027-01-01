@echo off
rem Windows: trains the sign model from ai\dataset\raw with the project's Python.
rem Extra options are passed through, e.g. scripts\train.cmd --epochs 40
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo No .venv - run scripts\setup.cmd first
  exit /b 1
)
".venv\Scripts\python.exe" -m ai.training.train %*
exit /b %ERRORLEVEL%
