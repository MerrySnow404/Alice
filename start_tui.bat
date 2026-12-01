@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Usage: start_tui.bat [character] [page]
rem Default: open the TUI character wizard (characters page), not a fixed
rem character. The only runtime entry is cli.py; this script just passes args.

set "CHARACTER=%~1"
set "PAGE=%~2"
set "CHAR_ARG="

if not exist "cli.py" (
    echo.
    echo [start_tui] cli.py was not found next to this script.
    echo [start_tui] Keep start_tui.bat in the project root and run it there.
    echo.
    pause
    exit /b 1
)

if defined CHARACTER set "CHAR_ARG=-c "%CHARACTER%""
if not defined PAGE set "PAGE=characters"

set "PYTHON_CMD="
where python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
)
if not defined PYTHON_CMD (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -c "import sys" >nul 2>nul
        if not errorlevel 1 set "PYTHON_CMD=py -3"
    )
)
if not defined PYTHON_CMD (
    echo.
    echo [start_tui] Python 3.11+ was not found on PATH.
    echo   1. Install Python 3.11 or newer from https://www.python.org/downloads/
    echo   2. Tick "Add python.exe to PATH" during installation.
    echo   3. Open a new terminal window and run start_tui.bat again.
    echo.
    pause
    exit /b 1
)

%PYTHON_CMD% cli.py --tui %CHAR_ARG% --tui-page "%PAGE%"
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [start_tui] TUI exited with code %EXIT_CODE%.
    echo [start_tui] If a page name was rejected, use one of:
    echo             dashboard characters runtime config memory events tools help logs
    echo.
    pause
)
endlocal & exit /b %EXIT_CODE%
