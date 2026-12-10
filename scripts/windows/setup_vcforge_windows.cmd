@echo off
REM Iraqi Voice Studio — Windows CMD wrapper for setup_vcforge_windows.ps1
setlocal
set "SCRIPT=%~dp0setup_vcforge_windows.ps1"
if not exist "%SCRIPT%" (
  echo [error] setup_vcforge_windows.ps1 not found next to this wrapper.
  exit /b 1
)
where powershell >nul 2>nul || (echo [error] PowerShell is required & exit /b 1)
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
endlocal
exit /b %ERRORLEVEL%
