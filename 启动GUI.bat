@echo off
setlocal
set "HERE=%~dp0"
cd /d "%HERE%"
if not exist "%HERE%venv\Scripts\python.exe" (
  echo venv Python not found: "%HERE%venv\Scripts\python.exe"
  pause
  exit /b 1
)
"%HERE%venv\Scripts\python.exe" "%HERE%dance_gui.py"
if errorlevel 1 pause
endlocal
