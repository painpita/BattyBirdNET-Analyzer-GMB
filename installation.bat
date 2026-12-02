@echo off
REM ---------------------------------------------------------------------------
REM Build Bat-Signal (the bat-call sorter) as a one-folder Windows app.
REM Run this on Windows (PyInstaller cannot cross-compile from Linux/macOS).
REM
REM TIP: run from an already-open terminal so the window can't close:
REM        cd path\to\bat-signal-build
REM        installation.bat
REM
REM Uses Python 3.11 explicitly via the py launcher, so it does NOT matter what
REM the bare `python` command points to. Requires 64-bit Python 3.11 installed.
REM Everything is logged to build_log.txt. Output: bat-signal\
REM On SUCCESS every build input is deleted, leaving only bat-signal\ (and the
REM log is removed too); on FAILURE all files are kept so you can read the log.
REM ---------------------------------------------------------------------------
setlocal
set LOG=build_log.txt
set PY=py -3.11

echo Build started > "%LOG%"

echo === Checking for Python 3.11 (see build_log.txt) ===
%PY% --version >> "%LOG%" 2>&1 || goto :nopython

echo === Removing any old build environment ===
if exist .build-venv rmdir /s /q .build-venv

echo === Creating build virtual environment with Python 3.11 ===
%PY% -m venv .build-venv >> "%LOG%" 2>&1 || goto :error
call .build-venv\Scripts\activate.bat >> "%LOG%" 2>&1 || goto :error

echo === Verifying the venv interpreter (must be 3.11) ===
python --version >> "%LOG%" 2>&1
python --version | findstr /c:"3.11" >nul || goto :wrongpy

echo === Installing dependencies (this takes a while) ===
python -m pip install --upgrade pip >> "%LOG%" 2>&1 || goto :error
pip install -r requirements-build.txt >> "%LOG%" 2>&1 || goto :error

echo === Cleaning previous build ===
REM Remove any previous output (bat-signal\) and leftover PyInstaller working
REM/output dirs from older runs.
if exist bat-signal rmdir /s /q bat-signal
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

echo === Running PyInstaller ===
REM --distpath .  -> the finished one-folder app lands directly in .\bat-signal\
REM                 (no dist\ wrapper).
REM --workpath build -> intermediate build files go to .\build\, deleted below.
pyinstaller --clean --noconfirm --log-level DEBUG ^
    --distpath . --workpath build bat-signal.spec >> "%LOG%" 2>&1 || goto :error

echo === Removing intermediate build files ===
REM PyInstaller's working dir and any dist\ shim are build cruft, not shipped.
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

REM Safety guard: only wipe the source inputs once the app really exists, so a
REM mis-launch from the wrong directory can never mass-delete unrelated files.
if not exist "bat-signal\bat-signal.exe" goto :noresult

echo === Removing build inputs, keeping only the result (bat-signal\) ===
REM Everything here is a build input (source, venv, spec, models, this script) -
REM only the finished bat-signal\ folder is shipped. Re-extract the zip to build
REM again. Sub-folders first, then top-level files (this script is removed last).
for /d %%D in (*) do if /I not "%%~nxD"=="bat-signal" rmdir /s /q "%%D" >nul 2>&1
for %%F in (*) do if /I not "%%~nxF"=="%~nx0" del /f /q "%%F" >nul 2>&1

echo.
echo === Done. Only bat-signal\ remains - zip it and ship it. ===
echo Users unzip and run bat-signal.exe next to a
echo put-your-files-here\bat-samples\ folder holding their audio.
pause
REM Delete this script itself, last, so nothing is read after it's gone.
(goto) 2>nul & del "%~f0"

:noresult
echo.
echo *** Build finished but bat-signal\bat-signal.exe is missing. ***
echo Leaving all files in place; check build_log.txt.
pause
goto :eof

:nopython
echo.
echo *** Python 3.11 was not found (py -3.11 failed). ***
echo Install 64-bit Python 3.11 from python.org, then re-run this script.
pause
exit /b 1

:wrongpy
echo.
echo *** The venv is not Python 3.11 (see build_log.txt). ***
echo Delete the .build-venv folder and make sure Python 3.11 is installed.
pause
exit /b 1

:error
echo.
echo *** BUILD FAILED ***
echo Full log: build_log.txt
echo.
echo --- last 40 lines of build_log.txt ---
if exist "%LOG%" powershell -NoProfile -Command "Get-Content '%LOG%' -Tail 40"
echo.
echo Send me build_log.txt and I'll fix it.
pause
exit /b 1
