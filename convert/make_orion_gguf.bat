@echo off
cd /d "%~dp0"
title Building Orion 1.2 model file
set PY=python
where python >nul 2>nul || set PY=py

echo Installing the tools this needs (one time, a few minutes)...
%PY% -m pip install torch --index-url https://download.pytorch.org/whl/cpu
%PY% -m pip install "transformers==5.26.0" "peft==0.22.0" accelerate safetensors huggingface_hub numpy sentencepiece "protobuf<5"

echo.
echo Close other apps (especially Chrome) - the merge step needs about 10 GB of RAM.
echo Plug in your laptop and keep it awake. This takes about 30-60 minutes.
pause
%PY% make_orion_gguf.py
pause
