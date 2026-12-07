@echo off
title Roblox Cinema Mocap Studio v8.3 (RTX 3050 GPU + DepthV2 3D + RSI + Blender 5.3)
cd /d "%~dp0"

echo ============================================================================
echo   ROBLOX CINEMA MOCAP STUDIO v8.3 (100%% OFFLINE - KHONG TON TOKEN AI!)
echo   GPU: NVIDIA GeForce RTX 3050 DirectML  ^|  Cong: http://localhost:8765
echo ============================================================================
echo.

REM Giai phong cong 8765 neu co phien cu con treo ngam
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8765 " ^| findstr "LISTENING"') do (
    echo Dang tat server cu tren cong 8765 (PID %%a)...
    taskkill /F /PID %%a >nul 2>&1
)

REM Tu dong mo trinh duyet sau 2 giay (khi server da san sang)
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; Start-Process 'http://localhost:8765'"

echo Dang nap AI RTMW3D-X + Depth-Anything-V2 len card RTX 3050 (cho ~5 giay)...
echo (Giu cua so den nay mo trong luc dung. Muon tat han thi dong cua so nay!)
echo.
py -3.13 -m backend.server
pause
