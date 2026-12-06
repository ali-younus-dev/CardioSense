@echo off
title CardioSense
cd /d "%~dp0"
echo ============================================
echo   CardioSense - Heart Disease Prediction
echo ============================================
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
  (echo [general]& echo email = "") > "%USERPROFILE%\.streamlit\credentials.toml"
)
if not exist venv\Scripts\activate.bat (
  echo Creating virtual environment, first time only...
  py -3.13 -m venv venv
  if errorlevel 1 python -m venv venv
)
call venv\Scripts\activate.bat
if not exist venv\.installed (
  echo Installing libraries, first time only, 2 to 5 minutes...
  pip install -r requirements.txt
  if errorlevel 1 ( echo. & echo INSTALL FAILED - send a screenshot of this window. & pause & exit /b 1 )
  echo ok> venv\.installed
)
echo Starting the app. Your browser will open. Close this window to stop.
streamlit run app.py
pause
