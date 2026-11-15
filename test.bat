@echo off
rem Run all validation tests (after build.bat).  Usage: test.bat [extra ctest args, e.g. -R test_patch]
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
if not defined CUDA_PATH for /d %%D in ("%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*") do if exist "%%D\bin\nvcc.exe" set "CUDA_PATH=%%D"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
if not defined TOPOPT_BUILD_DIR set "TOPOPT_BUILD_DIR=build"
ctest --test-dir "%~dp0%TOPOPT_BUILD_DIR%" --output-on-failure %*
