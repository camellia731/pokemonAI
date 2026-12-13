@echo off
setlocal
cd /d "%~dp0"
set "SHOWDOWN_PYTHON="
for /f "delims=" %%P in ('uv python find 3.13 2^>nul') do set "SHOWDOWN_PYTHON=%%P"
if defined SHOWDOWN_PYTHON (
  "%SHOWDOWN_PYTHON%" -X utf8 -m pokezero.showdown %*
) else (
  py -3.13 -X utf8 -m pokezero.showdown %*
)
if errorlevel 1 pause
