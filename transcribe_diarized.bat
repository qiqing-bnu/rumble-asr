@echo off
setlocal
set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\rumbleenv\Scripts\python.exe"
set "SCRIPT=%ROOT%\transcribe_diarized.py"
set "MODELSCOPE_CACHE=%ROOT%\modelscope_cache"
set "PATH=%ROOT%\bin\ffmpeg;%PATH%"
"%PY%" "%SCRIPT%" %*
echo.
pause
endlocal
