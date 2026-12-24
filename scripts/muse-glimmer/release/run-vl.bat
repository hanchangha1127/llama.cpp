@echo off
setlocal
if "%~1"=="" (
  echo Usage: run-vl.bat image.png ["optional prompt"] [extra llama-mtmd-cli args...]
  exit /b 1
)
set ROOT=%~dp0
set PATH=%ROOT%bin;%ROOT%bin\rocm;%PATH%
set HIP_PATH=%ROOT%bin\rocm
set ROCBLAS_PATH=%ROOT%bin\rocm
set MODEL=%MUSE_MODEL%
if "%MODEL%"=="" set MODEL=%ROOT%models\Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-VL.gguf
if not exist "%MODEL%" set MODEL=%ROOT%models\Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-VL.gguf
if not exist "%MODEL%" set MODEL=%ROOT%models\Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-VL-TQ1_0.gguf
if not exist "%MODEL%" set MODEL=%ROOT%models\Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-VL-TQ1_0.gguf
if not exist "%MODEL%" (
  echo Model not found. Run download-vl-hybrid.bat, download-vl.bat, or a download-vl*-tq1_0.bat helper first.
  exit /b 1
)
set IMAGE=%~1
shift
set PROMPT=Describe the image.
set ARG1=%~1
if not "%ARG1%"=="" (
  if not "%ARG1:~0,1%"=="-" (
    set PROMPT=%~1
    shift
  )
)
set EXTRA=
:collect_args
if "%~1"=="" goto run_cmd
set EXTRA=%EXTRA% %1
shift
goto collect_args
:run_cmd
"%ROOT%bin\llama-mtmd-cli.exe" -m "%MODEL%" --mmproj "%MODEL%" --image "%IMAGE%" -p "%PROMPT%" -n 128 -c 4096 -t 8 -ngl 99 --fit off -ctk fp4 -ctv fp4 -fa on --jinja%EXTRA%
