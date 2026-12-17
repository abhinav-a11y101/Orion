@echo off
taskkill /im llama-server.exe /f >nul 2>nul
echo Orion's engine stopped.
timeout /t 2 >nul
