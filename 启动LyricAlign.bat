@echo off
chcp 65001 >nul
cd /d %~dp0
rem LyricAlign 一键启动：第一次自动装依赖，之后双击直接打开
where python >nul 2>nul
if errorlevel 1 (
  echo 没找到 Python。请先装 Python 3.10 或更高版本，安装时勾选 Add python.exe to PATH。
  echo 下载：https://www.python.org/downloads/
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  echo 第一次运行，正在建虚拟环境……
  python -m venv .venv
  if errorlevel 1 goto :fail
)
.venv\Scripts\python.exe -c "import stable_whisper, demucs" >nul 2>nul
if errorlevel 1 (
  echo 正在装依赖，体积较大（约 2GB），第一次要等一会儿……
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 goto :fail
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto :fail
)
.venv\Scripts\python.exe lyric_align.py
if errorlevel 1 goto :fail
exit /b 0
:fail
echo.
echo 出错了，看上面最后一行。常见原因：网络中断、磁盘空间不足、Python 版本太旧。
pause
exit /b 1
