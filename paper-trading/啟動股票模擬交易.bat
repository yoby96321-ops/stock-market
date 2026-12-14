@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=C:\Users\User\AppData\Local\Programs\Python\Python311\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" "%~dp0local_app\paper_trade_simulator.py"
endlocal