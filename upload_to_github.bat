@echo off
title Upload CardioSense to GitHub
cd /d "%~dp0"
where git >nul 2>nul
if errorlevel 1 (
  echo Git is not installed. Install it from https://git-scm.com/download/win , then double-click this file again.
  pause
  exit /b 1
)
echo.
echo Paste your GitHub repository link and press Enter.
echo It looks like: https://github.com/yourname/CardioSense.git
set /p URL=Link: 
if "%URL%"=="" (
  echo No link entered.
  pause
  exit /b 1
)
set HAVE=
for /f "delims=" %%i in ('git config --global user.name 2^>nul') do set HAVE=1
if not defined HAVE (
  set /p GN=Your name: 
  set /p GE=Your email: 
  git config --global user.name "%GN%"
  git config --global user.email "%GE%"
)
if not exist .git git init
git add .
git commit -m "CardioSense heart disease prediction"
git branch -M main
git remote remove origin >nul 2>nul
git remote add origin %URL%
echo.
echo Uploading... if a sign-in window opens, choose "Sign in with browser".
git push -u origin main
echo.
if errorlevel 1 (echo UPLOAD FAILED - send a screenshot of this window.) else (echo DONE. Refresh your GitHub page to see the files.)
pause
