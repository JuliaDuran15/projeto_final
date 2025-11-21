@echo off
echo ===========================================
echo    SETUP AUTOMATICO DO PROJETO FER
echo ===========================================
echo.

REM ============================================
REM 1. INSTALAR PYTHON 3.11 (SE NÃO EXISTE)
REM ============================================

echo Verificando Python 3.11...

where python >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo Python nao encontrado. Instalando Python 3.11...
    curl -L -o python-installer.exe https://www.python.org/ftp/python/3.11.7/python-3.11.7-amd64.exe
    python-installer.exe /quiet InstallAllUsers=1 PrependPath=1 Include_test=0
    echo Python 3.11 instalado!
) ELSE (
    echo Python encontrado!
)

echo.
python --version
echo.

REM ============================================
REM 2. CRIAR AMBIENTE VIRTUAL
REM ============================================

echo Criando ambiente virtual...
python -m venv venv
echo Ambiente criado!

echo Ativando ambiente virtual...
call venv\Scripts\activate

echo Instalando dependencias...
pip install --upgrade pip
pip install torch torchvision numpy opencv-python pillow kaggle

echo Dependencias instaladas!
echo.

REM ============================================
REM 3. VERIFICAR KAGGLE.JSON
REM ============================================

IF NOT EXIST "%USERPROFILE%\.kaggle\kaggle.json" (
    echo =============================================================
    echo ERRO: kaggle.json nao encontrado!
    echo Baixe suas credenciais em https://www.kaggle.com/account
    echo E coloque em:  %USERPROFILE%\.kaggle\kaggle.json
    echo Depois rode o setup novamente.
    echo =============================================================
    pause
    exit /b
)

echo kaggle.json encontrado!
echo.

REM ============================================
REM 4. BAIXAR DATASET FER2013
REM ============================================

echo Baixando FER2013 do Kaggle...
kaggle datasets download -d msambare/fer2013 --force

echo Extraindo dataset...
powershell -command "Expand-Archive -Force 'fer2013.zip' 'FER_temp'"

echo Organizando pastas...
IF EXIST FER rmdir /s /q FER
mkdir FER

move FER_temp\train FER\train
move FER_temp\test FER\test

rmdir /s /q FER_temp
del fer2013.zip

echo Dataset pronto!
echo.

echo ===========================================
echo SETUP FINALIZADO COM SUCESSO!
echo Ambiente criado: venv\
echo Dataset pronto:  FER/
echo Agora voce pode rodar:
echo    python fix_dataset.py
echo    python balancear_fer.py
echo    python train_focallosspy
echo    python test_fer_ensemble.py
echo ===========================================

pause
