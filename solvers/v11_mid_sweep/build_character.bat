@setlocal
@cd /d "%~dp0"
@set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
@call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
@if errorlevel 1 exit /b %errorlevel%
@cl /std:c++17 /O2 /openmp /arch:AVX2 /EHsc /W4 /nologo character_mid.cpp /Fe:character_sweep.exe
