@REM SPDX-License-Identifier: BSD-3-Clause
@REM Copyright (c) 2026 The Board of Regents of the University of Oklahoma
@REM Software copyright license only; no express or implied patent rights granted.
@REM See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
@echo off
setlocal enabledelayedexpansion

@REM Windows auto-detect build script for _larshGpuExt.
@REM Detects Visual Studio cl.exe, AMD ROCm or NVIDIA CUDA, and active Python,
@REM then compiles _larshGpuExt in-place inside larshNeuron\gpuExt\.

cd /d "%~dp0"

@REM Locate Visual Studio C++ toolchain (vcvars64.bat) if cl.exe is not on PATH
where cl.exe >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    for %%V in ("18\BuildTools" "18\Community" "18\Professional" "18\Enterprise" "2022\BuildTools" "2022\Community" "2022\Professional" "2022\Enterprise" "2019\BuildTools" "2019\Community") do (
        if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\%%~V\VC\Auxiliary\Build\vcvars64.bat" (
            call "%ProgramFiles(x86)%\Microsoft Visual Studio\%%~V\VC\Auxiliary\Build\vcvars64.bat" >nul
            goto :vcvars_found
        )
        if exist "%ProgramFiles%\Microsoft Visual Studio\%%~V\VC\Auxiliary\Build\vcvars64.bat" (
            call "%ProgramFiles%\Microsoft Visual Studio\%%~V\VC\Auxiliary\Build\vcvars64.bat" >nul
            goto :vcvars_found
        )
    )
)
:vcvars_found

@REM Select active Python interpreter (arg1 > LARSH_PYTHON > VIRTUAL_ENV > CONDA_PREFIX > local .venv > PATH)
set "PYTHON_EXEC="
if not "%~1"=="" set "PYTHON_EXEC=%~1"
if "%PYTHON_EXEC%"=="" if not "%LARSH_PYTHON%"=="" set "PYTHON_EXEC=%LARSH_PYTHON%"
if "%PYTHON_EXEC%"=="" if not "%VIRTUAL_ENV%"=="" (
    if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "PYTHON_EXEC=%VIRTUAL_ENV%\Scripts\python.exe"
)
if "%PYTHON_EXEC%"=="" if not "%CONDA_PREFIX%"=="" (
    if exist "%CONDA_PREFIX%\python.exe" set "PYTHON_EXEC=%CONDA_PREFIX%\python.exe"
)
if "%PYTHON_EXEC%"=="" (
    if exist "..\..\.venv\Scripts\python.exe" set "PYTHON_EXEC=..\..\.venv\Scripts\python.exe"
)
if "%PYTHON_EXEC%"=="" (
    if exist "..\..\..\.venv\Scripts\python.exe" set "PYTHON_EXEC=..\..\..\.venv\Scripts\python.exe"
)
if "%PYTHON_EXEC%"=="" set "PYTHON_EXEC=python"

@REM Probe whether active PyTorch is ROCm or CUDA (temp file avoids cmd.exe quote stripping)
for %%I in ("%PYTHON_EXEC%") do set "PY_DIR=%%~dpI"
if exist "%PY_DIR%Library\bin" set "PATH=%PY_DIR%Library\bin;%PY_DIR%Scripts;%PY_DIR%;%PATH%"
set "TORCH_RUNTIME="
set "_LARSH_RT_TMP=%TEMP%\larsh_torch_rt_%RANDOM%.txt"
"%PYTHON_EXEC%" -c "import torch; print('rocm' if getattr(torch.version, 'hip', None) else ('cuda' if getattr(torch.version, 'cuda', None) else 'cpu'))" > "%_LARSH_RT_TMP%" 2>nul
if exist "%_LARSH_RT_TMP%" (
    set /p TORCH_RUNTIME=<"%_LARSH_RT_TMP%"
    del /q "%_LARSH_RT_TMP%" >nul 2>&1
)

if "%TORCH_RUNTIME%"=="cpu" (
    echo [ERROR] Active Python %PYTHON_EXEC% has CPU-only PyTorch. Install ROCm or CUDA PyTorch first.
    exit /b 1
)
if "%TORCH_RUNTIME%"=="" (
    echo [ERROR] Could not import PyTorch using %PYTHON_EXEC%.
    exit /b 1
)

@REM Configure SDK based on detected PyTorch GPU runtime
if "%TORCH_RUNTIME%"=="rocm" (
    if "%HIP_PATH%"=="" (
        for %%D in ("C:\PROGRA~1\AMD\ROCm" "C:\Program Files\AMD\ROCm") do (
            if exist "%%~D" (
                for /f "delims=" %%S in ('dir /b /ad /o-n "%%~D" 2^>nul') do (
                    if "%HIP_PATH%"=="" (
                        if exist "%%~D\%%S\bin\hipcc.exe" set "HIP_PATH=%%~D\%%S"
                        if exist "%%~D\%%S\bin\hipcc" set "HIP_PATH=%%~D\%%S"
                    )
                )
            )
        )
    )
    if not "%HIP_PATH%"=="" (
        set "ROCM_HOME=%HIP_PATH%"
        set "ROCM_PATH=%HIP_PATH%"
        set "PATH=%HIP_PATH%\bin;%PATH%"
    )
) else (
    if "%CUDA_HOME%"=="" if not "%CUDA_PATH%"=="" set "CUDA_HOME=%CUDA_PATH%"
    if "%CUDA_HOME%"=="" (
        for %%R in ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" "D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA") do (
            if exist "%%~R" (
                for /f "delims=" %%S in ('dir /b /ad /o-n "%%~R" 2^>nul') do (
                    if "%CUDA_HOME%"=="" (
                        if exist "%%~R\%%S\bin\nvcc.exe" set "CUDA_HOME=%%~R\%%S"
                    )
                )
            )
        )
    )
    if not "%CUDA_HOME%"=="" (
        set "CUDA_PATH=%CUDA_HOME%"
        set "PATH=%CUDA_HOME%\bin;%PATH%"
    )
)

set DISTUTILS_USE_SDK=1

echo larshNeuron: Building _larshGpuExt (%TORCH_RUNTIME%) via %PYTHON_EXEC%
"%PYTHON_EXEC%" setup.py build_ext --inplace
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Build failed with exit code %ERRORLEVEL%.
    exit /b %ERRORLEVEL%
)
echo [OK] _larshGpuExt built in-place inside %CD%
exit /b 0
