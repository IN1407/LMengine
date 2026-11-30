@echo off
setlocal DisableDelayedExpansion
if not exist "%~dp0..\.venv\Scripts\python.exe" (
  echo Run setup.cmd first to install LMengine.
  exit /b 1
)
"%~dp0..\.venv\Scripts\python.exe" "%~dp0..\littlebit_runtime\cli.py" %*
exit /b %ERRORLEVEL%
