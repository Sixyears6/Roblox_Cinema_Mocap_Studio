@echo off
setlocal
chcp 65001 >nul
title Roblox Cinema Mocap Studio v8.3 (RTX 3050 GPU + DepthV2 3D + RSI + Blender 5.3)
cd /d "%~dp0"

echo ============================================================================
echo   ROBLOX CINEMA MOCAP STUDIO v8.3 (100%% OFFLINE - KHONG TON TOKEN AI!)
echo   GPU: NVIDIA GeForce RTX 3050 DirectML  ^|  Cong: http://localhost:8765
echo ============================================================================
echo.

REM Giai phong cong 8765 neu co phien cu con treo ngam
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8765 " ^| findstr "LISTENING"') do (
    echo Dang tat server cu tren cong 8765 - PID %%a
    taskkill /F /PID %%a >nul 2>&1
)

REM Tu dong mo trinh duyet sau 2 giay (khi server da san sang)
echo Dang nap AI RTMW3D-X + Depth-Anything-V2 len card RTX 3050 (cho ~5 giay)...
echo (Giu cua so den nay mo trong luc dung. Muon tat han thi dong cua so nay!)
echo.

py -3.13 -c "import backend.server" >nul 2>&1
if not errorlevel 1 goto RUN313

py -3.14 -c "import backend.server" >nul 2>&1
if not errorlevel 1 goto RUN314

py -3.12 -c "import backend.server" >nul 2>&1
if not errorlevel 1 goto RUN312

py -3.11 -c "import backend.server" >nul 2>&1
if not errorlevel 1 goto RUN311

echo.
echo [LOI] Khong tim thay Python 3.11-3.14 hoac Python launcher.
echo Cai Python 3.13 roi mo lai START_STUDIO.bat.
pause
exit /b 1

:RUN313
echo Dang dung Python 3.13
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 5; Start-Process 'http://localhost:8765'"
py -3.13 -m backend.server
goto SERVER_EXIT

:RUN314
echo Dang dung Python 3.14
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 5; Start-Process 'http://localhost:8765'"
py -3.14 -m backend.server
goto SERVER_EXIT

:RUN312
echo Dang dung Python 3.12
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 5; Start-Process 'http://localhost:8765'"
py -3.12 -m backend.server
goto SERVER_EXIT

:RUN311
echo Dang dung Python 3.11
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 5; Start-Process 'http://localhost:8765'"
py -3.11 -m backend.server
goto SERVER_EXIT

:SERVER_EXIT
if not errorlevel 1 goto DONE
echo.
echo [LOI] Server da thoat. Doc dong loi o tren.
echo Cai lai dependencies:
echo py -3.13 -m pip install -r requirements.txt

:DONE
pause
