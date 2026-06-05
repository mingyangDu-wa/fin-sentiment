@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================
echo   AI 多源财经新闻情绪分析系统
echo ========================================
echo.
echo 启动中，请稍候...
echo.
python -m streamlit run fin_sentiment_interactive.py
pause
