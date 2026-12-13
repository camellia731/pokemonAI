@echo off
setlocal
cd /d "%~dp0"
set "CHAMPIONS_PYTHON="
set "CHAMPIONS_CHECKPOINT=%~dp0pokezero\champions\local\gen2_v5\ema_best.pt"
for /f "delims=" %%P in ('uv python find 3.13 2^>nul') do set "CHAMPIONS_PYTHON=%%P"
if defined CHAMPIONS_PYTHON (
  "%CHAMPIONS_PYTHON%" -m pokezero.champions --checkpoint "%CHAMPIONS_CHECKPOINT%" %*
) else (
  py -3.13 -m pokezero.champions --checkpoint "%CHAMPIONS_CHECKPOINT%" %*
)
if errorlevel 1 pause
