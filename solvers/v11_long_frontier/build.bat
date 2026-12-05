@echo off
setlocal
cd /d "%~dp0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cl /nologo /std:c++17 /utf-8 /O2 /openmp /arch:AVX2 /EHsc %1.cpp /Fe:%1.exe
