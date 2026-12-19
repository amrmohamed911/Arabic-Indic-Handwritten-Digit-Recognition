@echo off
setlocal
cd /d "%~dp0"
if exist "..\..\work\digits\train.py" if exist "..\..\work\venv\Scripts\python.exe" (
    set "PY=..\..\work\venv\Scripts\python.exe"
    goto launch
)
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Setting up the project with Python 3.11 ...
    py -3.11 -m venv .venv || python -m venv .venv
    if errorlevel 1 goto problem
)
"%PY%" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 goto problem
:launch
"%PY%" -m streamlit run app.py --server.address 127.0.0.1 --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false --server.fileWatcherType none
if errorlevel 1 goto problem
exit /b 0
:problem
echo Check that 64-bit Python 3.11 is installed and that the first setup has internet access.
pause
exit /b 1
