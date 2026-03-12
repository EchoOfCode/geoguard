@echo off
REM run.bat - Start all GeoGuard services

echo Starting GeoGuard...

REM Activate conda environment
call conda activate geoguard

REM Start backend in new terminal
start cmd /k "cd E:\geoguard\backend && python app.py"

REM Start edge in new terminal
timeout /t 3
start cmd /k "cd E:\geoguard\edge && python main.py"



echo All services started!
echo Backend: http://localhost:8000
pause
