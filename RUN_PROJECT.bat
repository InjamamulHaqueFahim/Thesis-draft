@echo off
title ADHD Comment Demo - Thesis
cd /d "%~dp0"
echo.
echo Starting the ADHD comment demo. The models need 15 to 60 seconds to load.
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
) else if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" app.py
) else (
    py -3 app.py
)
echo.
pause
