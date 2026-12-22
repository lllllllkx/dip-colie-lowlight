@echo off
setlocal EnableExtensions
chcp 65001 >nul
title CoLIE CPU Environment Setup and Run

REM ================================================================
REM CoLIE official repository: https://github.com/ctom2/colie
REM Official README declares: Python 3.10 and PyTorch 2.3.1.
REM This script installs the CPU-only PyTorch wheel and creates a
REM separate CPU-adapted copy. The untouched official source is kept.
REM ================================================================

set "BASE=%~dp0CoLIE_CPU_Setup"
set "OFFICIAL=%BASE%\colie_official"
set "CPU_REPO=%BASE%\colie_cpu"
set "VENV=%BASE%\.venv"
set "PY=%VENV%\Scripts\python.exe"
set "COLIE_ROOT=%BASE%"
set "COLIE_CPU_REPO=%CPU_REPO%"

echo.
echo ================================================================
echo   CoLIE - Official Python/PyTorch versions, CPU-only local setup
echo ================================================================
echo.
echo Project folder: "%BASE%"
echo.

if not exist "%BASE%" mkdir "%BASE%"

REM --- 1. Check Python 3.10; install it with WinGet if absent. ---
where py >nul 2>nul
if errorlevel 1 goto INSTALL_PYTHON
py -3.10 --version >nul 2>nul
if errorlevel 1 goto INSTALL_PYTHON
goto PYTHON_READY

:INSTALL_PYTHON
echo [1/7] Python 3.10 was not found. Trying the official WinGet package...
where winget >nul 2>nul
if errorlevel 1 goto PYTHON_MANUAL
winget install --id Python.Python.3.10 --exact --silent --accept-package-agreements --accept-source-agreements
if errorlevel 1 goto PYTHON_MANUAL
timeout /t 3 /nobreak >nul
py -3.10 --version >nul 2>nul
if errorlevel 1 goto PYTHON_MANUAL

:PYTHON_READY
echo [1/7] Python version:
py -3.10 --version
py -3.10 -c "import struct,sys; print('Python executable:',sys.executable); print('Architecture:',struct.calcsize('P')*8,'bit'); assert struct.calcsize('P')*8==64"
if errorlevel 1 goto FAIL

REM --- 2. Create/reuse an isolated virtual environment. ---
echo.
echo [2/7] Creating or checking the isolated virtual environment...
if not exist "%PY%" py -3.10 -m venv "%VENV%"
if errorlevel 1 goto FAIL
if not exist "%PY%" goto FAIL

REM --- 3. Install packages. Only Python 3.10 and torch 2.3.1 are
REM     explicitly version-pinned by the authors' README. The other
REM     package pins below are compatibility choices for this setup. ---
echo.
echo [3/7] Installing the author-declared PyTorch version (CPU wheel)...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto FAIL
"%PY%" -m pip install numpy==1.26.4 Pillow==10.4.0 tqdm==4.66.5 matplotlib==3.9.2
if errorlevel 1 goto FAIL
"%PY%" -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto FAIL

REM --- 4. Download the official repository at a fixed commit SHA. ---
echo.
echo [4/7] Downloading the authors' official GitHub repository...
if exist "%OFFICIAL%\colie.py" goto OFFICIAL_READY
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $root=$env:COLIE_ROOT; $src=Join-Path $root 'colie_official'; $tmp=Join-Path $root '_colie_extract'; $zip=Join-Path $root 'colie_source.zip'; $meta=Invoke-RestMethod -Headers @{'User-Agent'='CoLIE-CPU-Setup'} -Uri 'https://api.github.com/repos/ctom2/colie/commits/main'; $sha=$meta.sha; Invoke-WebRequest -Headers @{'User-Agent'='CoLIE-CPU-Setup'} -Uri ('https://github.com/ctom2/colie/archive/'+$sha+'.zip') -OutFile $zip; if(Test-Path $tmp){Remove-Item $tmp -Recurse -Force}; New-Item -ItemType Directory -Path $tmp | Out-Null; Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force; $top=Get-ChildItem -LiteralPath $tmp -Directory | Select-Object -First 1; if($null -eq $top){throw 'Source archive was empty'}; Move-Item -LiteralPath $top.FullName -Destination $src; [IO.File]::WriteAllText((Join-Path $root 'source_commit.txt'),$sha); Remove-Item $zip -Force; Remove-Item $tmp -Recurse -Force; Write-Host ('Official source commit: '+$sha)"
if errorlevel 1 goto DOWNLOAD_FAIL

:OFFICIAL_READY
if not exist "%OFFICIAL%\colie.py" goto DOWNLOAD_FAIL

REM --- 5. Keep original untouched; make a separate CPU copy. ---
echo.
echo [5/7] Preparing a separate CPU-compatible copy...
if not exist "%CPU_REPO%\colie.py" xcopy "%OFFICIAL%\*" "%CPU_REPO%\" /E /I /H /Y >nul
if not exist "%CPU_REPO%\colie.py" goto FAIL

REM The official local scripts contain hard-coded .cuda() calls.
REM Change only the working copy's tensor placement to .cpu().
REM The untouched author version remains in colie_official.
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $repo=$env:COLIE_CPU_REPO; $files=Get-ChildItem -LiteralPath $repo -Filter '*.py' -Recurse; $total=0; foreach($f in $files){$s=[IO.File]::ReadAllText($f.FullName); $n=[regex]::Matches($s,'\.cuda\(\)').Count; if($n -gt 0){$total+=$n; $s=$s.Replace('.cuda()','.cpu()'); [IO.File]::WriteAllText($f.FullName,$s,(New-Object System.Text.UTF8Encoding($false)))}}; $left=0; foreach($f in (Get-ChildItem -LiteralPath $repo -Filter '*.py' -Recurse)){$left += [regex]::Matches([IO.File]::ReadAllText($f.FullName),'\.cuda\(\)').Count}; if($left -gt 0){throw ('CUDA calls remain: '+$left)}; [IO.File]::WriteAllText((Join-Path (Split-Path $repo -Parent) 'cpu_patch_log.txt'),('Replaced .cuda() calls with .cpu(): '+$total+[Environment]::NewLine+'Original source preserved in colie_official.'),(New-Object System.Text.UTF8Encoding($false))); Write-Host ('CPU adaptation complete; replacements: '+$total)"
if errorlevel 1 goto PATCH_FAIL

REM --- 6. Verify all imports, exact declared versions, and CPU mode. ---
echo.
echo [6/7] Verifying installed environment...
"%PY%" -c "import sys,torch,numpy,PIL,tqdm,matplotlib; print('Python:',sys.version.split()[0]); print('PyTorch:',torch.__version__); print('NumPy:',numpy.__version__); print('Pillow:',PIL.__version__); print('tqdm:',tqdm.__version__); print('Matplotlib:',matplotlib.__version__); print('CUDA available:',torch.cuda.is_available()); assert sys.version_info[:2]==(3,10); assert torch.__version__.startswith('2.3.1'); assert not torch.cuda.is_available()"
if errorlevel 1 goto FAIL
"%PY%" -m pip freeze > "%BASE%\environment-lock.txt"

REM Write a clear note about which pins are official and which are not.
(
 echo CoLIE environment notes
 echo ======================
 echo Official repository: https://github.com/ctom2/colie
 echo Official README declares Python 3.10 and pytorch==2.3.1 only.
 echo The README does NOT pin NumPy, Pillow, tqdm, Matplotlib, pip, or a Python patch version.
 echo This setup pins NumPy 1.26.4, Pillow 10.4.0, tqdm 4.66.5, Matplotlib 3.9.2 as compatible helper dependencies; these are not claimed to be the authors' exact versions.
 echo PyTorch is installed from the official CPU wheel index. CUDA is not used by this local run.
 echo The original author source is preserved in colie_official. The local CPU copy in colie_cpu replaces hard-coded .cuda() calls with .cpu().
 echo The official GitHub Colab notebook metadata declares a T4 GPU accelerator. The repository also links a separate CPU demo. Therefore this local setup is a CPU adaptation of the official source, not a byte-for-byte reproduction of the authors' Colab runtime.
 echo Installed package snapshot: environment-lock.txt
 echo Pinned source commit: source_commit.txt
) > "%BASE%\ENVIRONMENT_NOTES.txt"

REM --- 7. Run the official example settings on the repository input folder. ---
echo.
echo [7/7] Checking input images and starting the CPU demo...
if not exist "%CPU_REPO%\input" mkdir "%CPU_REPO%\input"
pushd "%CPU_REPO%"
"%PY%" -c "from pathlib import Path; import sys; p=Path('input'); fs=[x for x in p.iterdir() if x.is_file() and x.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}]; print('Images found in input:',len(fs)); sys.exit(0 if fs else 1)"
if errorlevel 1 goto NO_INPUT
"%PY%" colie.py --input_folder input --output_folder output --down_size 256 --epochs 100 --window 1 --L 0.5 --alpha 1 --beta 20 --gamma 8 --delta 5
if errorlevel 1 goto RUN_FAIL
popd

echo.
echo ================================================================
echo Setup and CPU demo completed.
echo Output images: "%CPU_REPO%\output"
echo Environment lock: "%BASE%\environment-lock.txt"
echo ================================================================
echo.
pause
exit /b 0

:NO_INPUT
popd
echo.
echo Environment setup completed, but no image files were found in:
echo "%CPU_REPO%\input"
echo Copy your test images directly into that folder, then double-click this BAT again.
echo Supported extensions: png, jpg, jpeg, bmp, tif, tiff, webp.
echo.
pause
exit /b 0

:PYTHON_MANUAL
echo.
echo ERROR: Python 3.10 could not be installed automatically.
echo Install 64-bit Python 3.10 from https://www.python.org/downloads/windows/
echo Make sure the Python Launcher (py.exe) is installed, then run this BAT again.
echo.
pause
exit /b 1

:DOWNLOAD_FAIL
echo.
echo ERROR: Could not download the official CoLIE repository.
echo Check your Internet connection and GitHub access, then run this BAT again.
echo Official repository: https://github.com/ctom2/colie
echo.
pause
exit /b 1

:PATCH_FAIL
echo.
echo ERROR: CPU adaptation failed. The original source was not modified.
echo Check PowerShell permissions and try again.
echo.
pause
exit /b 1

:RUN_FAIL
echo.
echo ERROR: CoLIE did not finish. Check the console output above.
echo The installed environment and source files have been retained for diagnosis.
echo.
pause
exit /b 1

:FAIL
echo.
echo ERROR: Setup failed. Check the error message above.
echo You can rerun this BAT after correcting the issue.
echo.
pause
exit /b 1
