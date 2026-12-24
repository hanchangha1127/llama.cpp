@echo off
setlocal
set ROOT=%~dp0
set PATH=%ROOT%bin;%ROOT%bin\rocm;%PATH%
set HIP_PATH=%ROOT%bin\rocm
set ROCBLAS_PATH=%ROOT%bin\rocm
set MODEL=%MUSE_MODEL%
if "%MODEL%"=="" set MODEL=%ROOT%models\Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid.gguf
if not exist "%MODEL%" set MODEL=%ROOT%models\Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf
if not exist "%MODEL%" set MODEL=%ROOT%models\Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf
if not exist "%MODEL%" set MODEL=%ROOT%models\Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf
if not exist "%MODEL%" (
  echo Model not found. Run download-text-hybrid.bat, download-text.bat, or a download-*-tq1_0.bat helper first.
  exit /b 1
)
"%ROOT%bin\llama-server.exe" -m "%MODEL%" -ngl 99 --fit off -t 1 -b 2048 -ub 512 -c 4096 -ctk fp4 -ctv fp4 -fa on --host 127.0.0.1 --port 8080 %*
