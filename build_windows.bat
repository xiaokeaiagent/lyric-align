@echo off
chcp 65001 >nul
cd /d %~dp0
where python >nul 2>nul
if errorlevel 1 (
  echo 没找到 Python。请先装 Python 3.10 或更高版本，安装时勾选 Add python.exe to PATH。
  pause
  exit /b 1
)
rem LyricAlign Windows 打包脚本（在 Windows 上双击运行）
rem 产物：dist\LyricAlign\LyricAlign.exe（整个文件夹一起发，体积大但完整）
python -m pip install --upgrade pip
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm --windowed --name LyricAlign ^
  --icon assets\icon.ico ^
  --add-data "assets;assets" ^
  --add-data "examples;examples" ^
  --collect-all stable_whisper ^
  --collect-all faster_whisper ^
  --collect-all demucs ^
  --collect-all torch ^
  --collect-all torchaudio ^
  --hidden-import stable_whisper ^
  --hidden-import faster_whisper ^
  lyric_align.py
echo.
echo 整个 dist\LyricAlign 文件夹一起压缩再发，不要只发 exe。
echo 打包完成：dist\LyricAlign\LyricAlign.exe
pause
