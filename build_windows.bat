@echo off
REM Builds dist\ytsplit\ytsplit.exe on your own Windows PC.
REM Needs Python 3.12 (python.org) installed and on PATH. Run from the repo folder.
setlocal
cd /d "%~dp0"

if not exist .build-venv (
  python -m venv .build-venv || goto :error
)
call .build-venv\Scripts\activate.bat || goto :error

python -m pip install --upgrade pip || goto :error
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 || goto :error
pip install -r packaging\requirements-app.txt || goto :error
pip install clearvoice --no-deps || goto :error
pip install -e . --no-deps || goto :error

if not exist packaging\bin mkdir packaging\bin
if not exist packaging\bin\ffmpeg.exe (
  powershell -NoProfile -Command "Invoke-WebRequest https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip -OutFile ffmpeg.zip; Expand-Archive ffmpeg.zip -DestinationPath ffmpeg_tmp -Force; Get-ChildItem ffmpeg_tmp -Recurse -Include ffmpeg.exe,ffprobe.exe | Copy-Item -Destination packaging\bin; Remove-Item -Recurse ffmpeg.zip,ffmpeg_tmp" || goto :error
)
if not exist packaging\bin\deno.exe (
  powershell -NoProfile -Command "Invoke-WebRequest https://github.com/denoland/deno/releases/latest/download/deno-x86_64-pc-windows-msvc.zip -OutFile deno.zip; Expand-Archive deno.zip -DestinationPath packaging\bin -Force; Remove-Item deno.zip" || goto :error
)

pyinstaller --noconfirm packaging\ytsplit.spec || goto :error
copy /y packaging\README-windows.txt dist\ytsplit\README.txt >nul
echo.
echo Done: dist\ytsplit\ytsplit.exe
explorer dist\ytsplit
exit /b 0

:error
echo Build failed.
exit /b 1
