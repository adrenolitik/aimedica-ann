@echo off
REM Сборка aimedica-ann.exe (PyInstaller, режим onedir)
chcp 65001 >nul
cd /d "%~dp0"

pip install pyinstaller || goto :err

pyinstaller --name aimedica-ann --onedir --clean --noconfirm entry.py ^
  --exclude-module=torchvision ^
  --exclude-module=transformers ^
  --exclude-module=onnxruntime ^
  --exclude-module=matplotlib ^
  --exclude-module=PIL ^
  --exclude-module=IPython ^
  --hidden-import=torch ^
  --hidden-import=numpy ^
  --hidden-import=pandas ^
  --hidden-import=pandas.plotting ^
  --hidden-import=sklearn ^
  --hidden-import=scipy ^
  --hidden-import=aimedica_ann.core.engine ^
  --hidden-import=aimedica_ann.data.reader ^
  --hidden-import=aimedica_ann.data.project ^
  --hidden-import=aimedica_ann.cli.main || goto :err

echo.
echo Готово: dist\aimedica-ann\aimedica-ann.exe
exit /b 0

:err
echo Ошибка сборки.
exit /b 1
