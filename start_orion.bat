@echo off
cd /d "%~dp0"
title Orion 1.2

if not exist "llama\llama-server.exe" (
  echo [!] Can't find llama\llama-server.exe
  echo     Unzip the llama.cpp Windows download so llama-server.exe is directly inside the "llama" folder.
  pause & exit /b
)

set MODEL=
for %%f in (models\*.gguf) do set MODEL=%%f
if "%MODEL%"=="" (
  echo [!] No .gguf model found in the "models" folder.
  echo     Put a compatible chat GGUF model into the "models" folder.
  pause & exit /b
)

set MMPROJ=
for %%f in (models\vision\*.gguf) do set MMPROJ=--mmproj "%%f"
if defined MMPROJ echo Vision is ON (found a vision file in models\vision)
echo Starting Orion's engine with %MODEL% ...
start "Orion engine - keep this window open" /min llama\llama-server.exe -m "%MODEL%" %MMPROJ% --jinja --reasoning-format deepseek -c 8192 -t 4 --host 127.0.0.1 --port 8080

echo Loading the model into memory (about 10-30 seconds)...
:wait
timeout /t 2 /nobreak >nul
powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/health).StatusCode } catch { 0 }" | findstr 200 >nul || goto wait

echo Engine ready. Opening Orion in your browser...
set PY=python
where python >nul 2>nul || set PY=py
echo Using %PY%
%PY% orion_app.py
pause
