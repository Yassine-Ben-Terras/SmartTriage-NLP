@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -c "import flask, numpy, spacy" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
)
echo Open http://127.0.0.1:8766/ when Flask is ready.
".venv\Scripts\python.exe" -m flask --app app:create_app run --host 127.0.0.1 --port 8766
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check Python 3.12, network access for setup and port 8766. See README.md.
pause
exit /b 1
