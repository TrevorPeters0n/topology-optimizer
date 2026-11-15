@echo off
rem Configure + build (Release, Ninja, MSVC, CUDA).  Usage: build.bat [extra cmake configure args]
rem Needs: VS 2022 Build Tools (C++ workload), CUDA Toolkit, vcpkg at C:\vcpkg (override with TOPOPT_VCPKG).
setlocal
set "VCVARS="
for %%E in (BuildTools Community Professional Enterprise) do (
  if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
  if exist "%ProgramFiles%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
)
if not defined VCVARS (
  echo Visual Studio 2022 C++ tools not found
  exit /b 1
)
call "%VCVARS%" >nul || exit /b 1
rem vcvars points VCPKG_ROOT at the copy bundled with Visual Studio; use the standalone clone instead.
if not defined TOPOPT_VCPKG set "TOPOPT_VCPKG=C:\vcpkg"
set "VCPKG_ROOT=%TOPOPT_VCPKG%"
rem CUDA_PATH is set by the NVIDIA installer, but only for shells started afterwards: fall back to the default location.
if not defined CUDA_PATH for /d %%D in ("%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*") do if exist "%%D\bin\nvcc.exe" set "CUDA_PATH=%%D"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
rem Build directory: "build" unless TOPOPT_BUILD_DIR is set (e.g. build-double for -DTOPOPT_DOUBLE=ON).
if not defined TOPOPT_BUILD_DIR set "TOPOPT_BUILD_DIR=build"
cmake -S "%~dp0." -B "%~dp0%TOPOPT_BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows-release -DVCPKG_HOST_TRIPLET=x64-windows-release -DVCPKG_INSTALLED_DIR="%~dp0build\vcpkg_installed_m3" -DVCPKG_INSTALL_OPTIONS=--clean-after-build %* || exit /b 1
cmake --build "%~dp0%TOPOPT_BUILD_DIR%" || exit /b 1
