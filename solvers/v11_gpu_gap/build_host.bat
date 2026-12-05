@echo off
setlocal
if not defined VCToolsInstallDir (
    if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
    call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" > nul
    if errorlevel 1 exit /b 1
)
pushd "%~dp0"
set "target=host_search.exe"
if not "%~1"=="" set "target=%~1"
cl /nologo /O2 /arch:AVX2 /std:c++17 /EHsc /Fe:host_pending.exe host_search.cpp
if errorlevel 1 exit /b 1
.\host_pending.exe selftest
if errorlevel 1 exit /b 1
move /y host_pending.exe "%target%" > nul
if errorlevel 1 exit /b 1
popd
