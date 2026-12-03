@echo off
cd /d "%~dp0"
"%~dp0.env\python.exe" "%~dp0collect_so101.py" calibrate --arm both
pause
