@echo off
rem Build and package the Windows CUDA release (ZIP; plus NSIS or WiX when makensis / candle is on PATH).
rem   packaging\windows\package.cmd BUILD_DIR qwen|ds41|core|full|all|all-families [CUDA_ARCHS] [TIERSTREAM_DIR]
rem Needs Visual Studio 2022 (x64 tools), CUDA >= 13.0 (CUDA_PATH), CMake >= 3.24 and Ninja. Nothing is downloaded.
rem ds41 and all need a tierstream checkout with its CUDA library built (docs/discrete-gpu.md); all-families uses it when given and skips ds41 otherwise.
setlocal
set "SRC=%~dp0..\.."
set "BUILD=%~1"
set "MODE=%~2"
set "ARCHS=%~3"
set "TIERSTREAM=%~4"
rem No labels or goto: cmd mis-scans labels in LF-only batch files (the repository stores text as LF).
set "USAGE=usage: package.cmd BUILD_DIR qwen|ds41|core|full|all|all-families [CUDA_ARCHS, default 120] [TIERSTREAM_DIR, ds41/all; optional for all-families]"
if "%BUILD%"=="" (echo %USAGE% & exit /b 2)
if "%ARCHS%"=="" set "ARCHS=120"
if /i "%MODE%"=="all" set "MODE=cuda-all"
if /i "%MODE%"=="cuda-all" (
  if "%TIERSTREAM%"=="" (echo %USAGE% & exit /b 2)
  call "%~f0" "%BUILD%-qwen" qwen "%ARCHS%" || exit /b 1
  call "%~f0" "%BUILD%-ds41" ds41 "%ARCHS%" "%TIERSTREAM%" || exit /b 1
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$q = Get-ChildItem -LiteralPath '%BUILD%-qwen' -Filter 'strix-cuda-qwen-*-windows-*.zip' | Select-Object -First 1; $d = Get-ChildItem -LiteralPath '%BUILD%-ds41' -Filter 'strix-cuda-ds41-*-windows-*.zip' | Select-Object -First 1; if (-not $q -or -not $d) { throw 'missing qwen or ds41 ZIP to merge' }; & '%~dp0merge-bundle.ps1' -Archives @($q.FullName, $d.FullName) -OutDir '%BUILD%'" || exit /b 1
  echo PACKAGE OK: %BUILD%
  dir /b "%BUILD%\strix-*-windows-*.zip" "%BUILD%\strix-*-windows-*.zip.sha256" 2>nul
  exit /b 0
)
if /i "%MODE%"=="all-families" (
  call "%~f0" "%BUILD%-qwen" qwen "%ARCHS%" || exit /b 1
  call "%~f0" "%BUILD%-full" full "%ARCHS%" || exit /b 1
  if "%TIERSTREAM%"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$q = Get-ChildItem -LiteralPath '%BUILD%-qwen' -Filter 'strix-cuda-qwen-*-windows-*.zip' | Select-Object -First 1; $f = Get-ChildItem -LiteralPath '%BUILD%-full' -Filter 'strix-cuda-full-*-windows-*.zip' | Select-Object -First 1; if (-not $q -or -not $f) { throw 'missing qwen or full ZIP to merge' }; & '%~dp0merge-bundle.ps1' -Archives @($q.FullName, $f.FullName) -OutDir '%BUILD%'" || exit /b 1
  ) else (
    call "%~f0" "%BUILD%-ds41" ds41 "%ARCHS%" "%TIERSTREAM%" || exit /b 1
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$q = Get-ChildItem -LiteralPath '%BUILD%-qwen' -Filter 'strix-cuda-qwen-*-windows-*.zip' | Select-Object -First 1; $d = Get-ChildItem -LiteralPath '%BUILD%-ds41' -Filter 'strix-cuda-ds41-*-windows-*.zip' | Select-Object -First 1; $f = Get-ChildItem -LiteralPath '%BUILD%-full' -Filter 'strix-cuda-full-*-windows-*.zip' | Select-Object -First 1; if (-not $q -or -not $d -or -not $f) { throw 'missing qwen, ds41, or full ZIP to merge' }; & '%~dp0merge-bundle.ps1' -Archives @($q.FullName, $d.FullName, $f.FullName) -OutDir '%BUILD%'" || exit /b 1
  )
  echo PACKAGE OK: %BUILD%
  dir /b "%BUILD%\strix-*-windows-*.zip" "%BUILD%\strix-*-windows-*.zip.sha256" 2>nul
  exit /b 0
)
if "%CUDA_PATH%"=="" (echo package.cmd: CUDA_PATH is not set & exit /b 2)
where cl >nul 2>nul || if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" call "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>nul || if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" call "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>nul || if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>nul || (echo package.cmd: no MSVC x64 compiler; run from a VS x64 developer prompt & exit /b 2)
set "REQUIRE_TAG=OFF"
if /i "%STRIX_PACKAGE_REQUIRE_TAG%"=="ON" set "REQUIRE_TAG=ON"
set "COMMON=-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl -DBUILD_TESTING=OFF -DSTRIX_PACKAGING=ON -DSTRIX_PACKAGE_REQUIRE_TAG=%REQUIRE_TAG% -DCMAKE_SKIP_INSTALL_ALL_DEPENDENCY=ON -DCMAKE_CUDA_ARCHITECTURES=%ARCHS% "-DCMAKE_CUDA_COMPILER=%CUDA_PATH:\=/%/bin/nvcc.exe""
if /i "%MODE%"=="qwen" (
  set "OPTS=-DSTRIX_CUDA_QWEN_ONLY=ON"
) else if /i "%MODE%"=="ds41" (
  if "%TIERSTREAM%"=="" (echo %USAGE% & exit /b 2)
  set "OPTS=-DSTRIX_CUDA_DS41_ONLY=ON -DSTRIX_ENABLE_CUDA_DS41=ON -DSTRIX_FAMILY_DEEPSEEK41=ON -DSTRIX_ENABLE_HIP_RUNTIME=OFF -DSTRIX_TIERSTREAM_DIR=%TIERSTREAM%"
) else if /i "%MODE%"=="core" (
  set "OPTS=-DSTRIX_CUDA_CORE_ONLY=ON"
) else if /i "%MODE%"=="full" (
  set "OPTS=-DSTRIX_CUDA_CORE=ON -DSTRIX_ENABLE_CUDA=ON -DSTRIX_ENABLE_CUDA_RUNTIME=ON -DSTRIX_FAMILY_NEMOTRON_CASCADE3=ON -DSTRIX_FAMILY_H3=ON -DSTRIX_MINIMAX_CUDA=ON -DSTRIX_ENABLE_HIP_RUNTIME=OFF"
) else (echo %USAGE% & exit /b 2)
for %%I in ("%BUILD%-configure.log") do if not exist "%%~dpI" (mkdir "%%~dpI" || exit /b 1)
cmake -S "%SRC%" -B "%BUILD%" %COMMON% %OPTS% > "%BUILD%-configure.log" 2>&1 || (echo configure failed: %BUILD%-configure.log & exit /b 1)
set "RECEIPT=%BUILD%\packaging\build-cuda-%MODE%.txt"
if not exist "%RECEIPT%" (echo missing build receipt: %RECEIPT% & exit /b 1)
set "TARGETS="
for /f "usebackq delims=" %%L in (`powershell -NoProfile -Command "$i=$false; (Get-Content -LiteralPath '%RECEIPT%' | ForEach-Object { if ($_ -eq 'executables:') { $i=$true } elseif ($i -and $_ -match '^  (core|tools|cuda):([A-Za-z0-9_.-]+)$') { $Matches[2] } elseif ($i) { $i=$false } }) -join ' '"`) do set "TARGETS=%%L"
if "%TARGETS%"=="" (echo no packaged executables in %RECEIPT% & exit /b 1)
cmake --build "%BUILD%" --target %TARGETS% > "%BUILD%-build.log" 2>&1 || (echo build failed: %BUILD%-build.log & exit /b 1)
pushd "%BUILD%"
cpack > cpack.log 2>&1 || (echo cpack failed: %BUILD%\cpack.log & popd & exit /b 1)
popd
echo PACKAGE OK: %BUILD%
dir /b "%BUILD%\strix-*-windows-*.zip" "%BUILD%\strix-*-windows-*.exe" "%BUILD%\strix-*-windows-*.msi" 2>nul
exit /b 0
