@echo off
setlocal

rem ---------------------------------------------------------------------------
rem Prerequisites:
rem   - Visual Studio 2022 (or Build Tools) with "Desktop development with C++"
rem   - NVIDIA CUDA Toolkit (installed AFTER Visual Studio so it registers with it)
rem   - vcpkg (set VCPKG_ROOT, or clone to C:\vcpkg)
rem ---------------------------------------------------------------------------

rem --- Locate vcpkg ---
if not defined VCPKG_ROOT set "VCPKG_ROOT=C:\vcpkg"
if not exist "%VCPKG_ROOT%\vcpkg.exe" (
    echo ERROR: vcpkg not found at "%VCPKG_ROOT%".
    echo   git clone https://github.com/microsoft/vcpkg C:\vcpkg
    echo   C:\vcpkg\bootstrap-vcpkg.bat
    echo or set VCPKG_ROOT to your vcpkg folder.
    goto :fail
)

rem --- Locate Visual Studio 2022 ---
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :novs
set "VSPATH="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -version [17.0^,18.0^) -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
if not defined VSPATH goto :novs

rem --- Locate CUDA Toolkit ---
rem The shell may predate the CUDA install, so fall back to the system-wide CUDA_PATH in the registry.
if not defined CUDA_PATH (
    for /f "tokens=2,*" %%a in ('reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v CUDA_PATH 2^>nul ^| find "CUDA_PATH"') do set "CUDA_PATH=%%b"
)
if not defined CUDA_PATH goto :nocuda
if not exist "%CUDA_PATH%\bin\nvcc.exe" goto :nocuda
set "PATH=%CUDA_PATH%\bin;%PATH%"
echo Using CUDA at %CUDA_PATH%

echo Installing dependencies with vcpkg...
"%VCPKG_ROOT%\vcpkg.exe" install openssl:x64-windows json-c:x64-windows libmicrohttpd:x64-windows opencl:x64-windows blake3:x64-windows pthreads:x64-windows gmp:x64-windows
if errorlevel 1 goto :fail

echo Removing existing build folder...
if exist build rmdir /s /q build

echo Configuring CMake project...
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -T "cuda=%CUDA_PATH%" "-DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake"
if errorlevel 1 goto :fail

echo Building project...
cmake --build build --config Release
if errorlevel 1 goto :fail

echo Copying build/Release files to releases/hoominer...
if not exist releases\hoominer mkdir releases\hoominer
copy /y build\Release\*.* releases\hoominer\ >nul
if errorlevel 1 goto :fail

echo Done.
pause
exit /b 0

:nocuda
echo ERROR: CUDA Toolkit not found ^(CUDA_PATH not set or nvcc.exe missing^).
echo   winget install Nvidia.CUDA
goto :fail

:novs
echo ERROR: Visual Studio 2022 with the C++ workload was not found.
echo   winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

:fail
echo.
echo BUILD FAILED.
pause
exit /b 1
