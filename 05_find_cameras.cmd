@echo off
cd /d "%~dp0"
"%~dp0.env\python.exe" "%~dp0collect_so101.py" cameras
if not errorlevel 1 start "" "%~dp0outputs\selected_cameras"
pause
