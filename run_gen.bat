@echo off
setlocal EnableExtensions EnableDelayedExpansion

:: Use first argument as model if provided, otherwise default
:: MODIFY THIS LINE TO CHANGE THE DEFAULT MODEL
set "MODEL=%~1"
if "%MODEL%"=="" set "MODEL=llama-3.2-3b-instruct"

set "COUNT=5"
set "RUNS=100"
set "OUT_DIR=data"
set "CATEGORIES=metaphor other_figures_of_speech non-rhetorical"

:: Replace "/" with "_" for safe directory and file names
set "MODEL_SLUG=%MODEL:/=_%"
set "MODEL_DIR=%OUT_DIR%\%MODEL_SLUG%"

:: Locale-independent timestamp (YYYYMMDD_HHMMSS) via PowerShell
for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd_HHmmss'"`) do (
    set "TIMESTAMP=%%T"
)

if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"

for %%C in (%CATEGORIES%) do (
    call :run_category "%%C"
    if errorlevel 1 exit /b 1
)

exit /b 0

:run_category
set "CATEGORY=%~1"
set "OUTPUT_FILE=%MODEL_DIR%\%MODEL_SLUG%_%CATEGORY%_%TIMESTAMP%.csv"

for /L %%R in (1,1,%RUNS%) do (
    echo [%CATEGORY%] run %%R/%RUNS% (model: %MODEL%^) -^> %OUTPUT_FILE%
    uv run narrative-medicine generate "%CATEGORY%" %COUNT% --model "%MODEL%" --output "%OUTPUT_FILE%"
    if errorlevel 1 exit /b 1
)
exit /b 0