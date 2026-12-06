@echo off
setlocal
set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\rumbleenv\Scripts\python.exe"
set "MODELSCOPE_CACHE=%ROOT%\modelscope_cache"
set "PATH=%ROOT%\bin\ffmpeg;%PATH%"
cd /d "%ROOT%"
"%PY%" "%ROOT%\web_server_diarized.py"
if errorlevel 1 pause
endlocal
