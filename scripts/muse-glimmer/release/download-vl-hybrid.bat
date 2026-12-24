@echo off
setlocal
set ROOT=%~dp0
set OUT=%ROOT%models\Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-VL.gguf
if not exist "%ROOT%models" mkdir "%ROOT%models"
curl.exe -L --fail --retry 3 -C - -o "%OUT%" "https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-VL.gguf"
echo Saved to %OUT%
