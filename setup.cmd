@echo off
setlocal DisableDelayedExpansion
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
pushd "%~dp0"
if errorlevel 1 goto failed
if not exist ".venv\Scripts\python.exe" (
  where uv >nul 2>nul
  if errorlevel 1 (
    echo Install uv from https://docs.astral.sh/uv/getting-started/installation/ and rerun setup.cmd.
    goto failed
  )
  uv venv --python 3.13 .venv
  if errorlevel 1 goto failed
)
rem Discover an installed Visual Studio C++ toolchain for builds from Explorer.
where cl >nul 2>nul
if errorlevel 1 if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
  for /f "usebackq tokens=* delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%i\Common7\Tools\VsDevCmd.bat" -no_logo -arch=x64
)
".venv\Scripts\python.exe" setup_windows.py %*
if errorlevel 1 goto failed
popd
exit /b 0
:failed
echo.
echo Setup did not finish. Read the error above.
pause
exit /b 1
