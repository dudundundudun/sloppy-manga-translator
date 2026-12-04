@echo off
cd /d "%~dp0"
title Miko-chan Manga Studio - Portable Release Builder
echo ==================================================================
echo   Building Miko-chan Manga Studio Portable Editions (Lite + Full)
echo ==================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\package_release.ps1" -Mode All
if errorlevel 1 (
    echo.
    echo [!] Failed to build portable release.
    pause
    exit /b 1
)
echo.
pause
