@echo off
:: ============================================================
::  Solar Panel Segmentation — Inference Launcher
::  Usage: drag a scene .tif.aux folder onto this script,
::         OR run:  run_inference.bat <scene_folder_name>
:: ============================================================
setlocal

:: --- Paths (edit if you unzipped to a different location) ---
set PROJECT_DIR=%~dp0
set ENV_DIR=%PROJECT_DIR%solar_env

:: --- Offline mode: never contact huggingface.co or pypi ---
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1
set HF_HUB_OFFLINE=1

:: --- Activate the unpacked conda environment ----------------
call "%ENV_DIR%\Scripts\activate.bat"

:: --- Argument: scene folder name or --image path ------------
if "%~1"=="" (
    echo.
    echo  Usage: run_inference.bat  ^<scene_folder^>
    echo  Example: run_inference.bat  C2CMX051926PS044378_..._ort.tif.aux
    echo.
    pause
    goto :eof
)

python "%PROJECT_DIR%inference.py" %*

echo.
echo  Done! Check the project folder for output .tif files.
pause
endlocal
