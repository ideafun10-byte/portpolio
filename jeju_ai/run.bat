@echo off
rem ================================================================
rem  run.bat : double-click to start the app (Windows)
rem  Put this file in the TOP folder (next to requirements.txt and
rem  the code folder):
rem      jeju_ai\run.bat
rem      jeju_ai\requirements.txt
rem      jeju_ai\.env            (API key, made from .env.example)
rem      jeju_ai\.venv\          (made by this file, only one)
rem      jeju_ai\code\app.py
rem   - 1st run : makes .venv and installs requirements.txt
rem               (needs internet, takes a few minutes)
rem   - next runs: starts the app right away
rem  Messages are in English on purpose: Korean text in .bat files
rem  can break depending on the PC's code page.
rem ================================================================
cd /d "%~dp0"

if exist ".venv\installed.ok" goto start

echo [1/3] Creating Python virtual environment (.venv) ...
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" goto nopython

echo [2/3] Installing packages - first run only, a few minutes ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failinstall
echo ok> ".venv\installed.ok"

:start
if not exist ".env" if exist ".env.example" (
    copy ".env.example" ".env" >nul
    echo [!] .env file created. Put your GEMINI_API_KEY in it, or type the key in the app sidebar.
)
echo [3/3] Starting the app. Your web browser will open.
echo       To stop the app, close this window.
".venv\Scripts\python.exe" -m streamlit run code\app.py
pause
exit /b 0

:nopython
echo [ERROR] Python was not found.
echo         Install Python 3.12 or 3.13 from python.org
echo         and check "Add python.exe to PATH" during install.
pause
exit /b 1

:failinstall
echo [ERROR] Package install failed. Check the internet connection, then run this file again.
pause
exit /b 1