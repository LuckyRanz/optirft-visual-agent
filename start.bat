@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 OptiRFT-Agent 光学遥感视觉强化定位工作台 http://127.0.0.1:6008/ ...
start "" "http://127.0.0.1:6008/"
python scripts\web_server.py
pause
