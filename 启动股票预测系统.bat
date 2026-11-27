@echo off
setlocal
chcp 936 >nul
title 股票预测排序台
cd /d "E:\dsh-workspace\stock_prediction"

set "PY=C:\Users\15118\AppData\Local\Programs\Python\Python313\python.exe"
set "URL=http://127.0.0.1:8501"

rem 如果服务已经在跑，就直接打开浏览器
curl -s -o nul --max-time 2 -f "%URL%/_stcore/health"
if not errorlevel 1 (
  echo 服务已在运行，正在打开浏览器 ...
  start "" "%URL%"
  ping -n 3 127.0.0.1 >nul
  exit /b 0
)

echo ===============================================
echo  股票预测排序台  正在启动 ...
echo.
echo  浏览器会在 5 到 15 秒后自动打开。
echo  若没有自动打开，请手动访问： %URL%
echo.
echo  注意：这个黑窗口就是服务本体，答辩期间请最小化，不要关。
echo        关闭窗口 = 服务停止。
echo ===============================================
echo.
"%PY%" -m streamlit run app.py --server.port 8501 --server.headless false --browser.gatherUsageStats false

echo.
echo 服务已退出。若上方出现红色报错，请把该窗口截图留存。
pause
