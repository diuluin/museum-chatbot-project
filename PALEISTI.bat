@echo off
chcp 65001 >nul
title 🏛️ Muziejaus Pokalbių Robotas
color 0A

echo.
echo  ╔══════════════════════════════════════════════════╗
echo  ║      🏛️  MUZIEJAUS POKALBIŲ ROBOTAS             ║
echo  ║          Automatinis paleidimas                  ║
echo  ╚══════════════════════════════════════════════════╝
echo.

:: ── 1. Virtualus aplinkos kūrimas ───────────────────────────────────────────
if not exist "venv\Scripts\activate.bat" (
    echo  [1/4]  Kuriamas virtualus aplinkas (pirmą kartą)...
    python -m venv venv
    if errorlevel 1 (
        echo.
        echo  KLAIDA: Python nerastas. Atsisiųskite iš https://python.org
        pause
        exit /b 1
    )
) else (
    echo  [1/4]  Virtualus aplinkas jau yra.
)

call venv\Scripts\activate.bat

:: ── 2. Priklausomybių diegimas ───────────────────────────────────────────────
echo  [2/4]  Tikrinamos priklausomybės...
python -c "import streamlit, transformers, sklearn, openpyxl" 2>nul
if errorlevel 1 (
    echo         Diegiamos bibliotekos (tik pirmą kartą)...
    pip install -q -r requirements.txt
)

:: ── 3. PyTorch su CUDA (jei ne CPU) ─────────────────────────────────────────
python -c "import torch; assert torch.cuda.is_available()" 2>nul
if errorlevel 1 (
    python -c "import torch" 2>nul
    if errorlevel 1 (
        echo         Diegiamas PyTorch su CUDA palaikymu...
        pip install -q torch --index-url https://download.pytorch.org/whl/cu121
    )
)

:: ── 4. Modelio mokymas (jei modelis neegzistuoja) ───────────────────────────
if not exist "models\museum_bert\config.json" (
    echo.
    echo  [3/4]  Modelis nerastas – pradedamas mokymas...
    echo         Su GPU tai užtruks ~5-10 min. Nespauskite nieko.
    echo.
    python train.py
    if errorlevel 1 (
        echo.
        echo  KLAIDA: Mokymas nepavyko. Žiūrėkite klaidos pranešimą viršuje.
        pause
        exit /b 1
    )
    echo.
    echo  ✔  Mokymas baigtas!
) else (
    echo  [3/4]  Modelis jau apmokytas.
)

:: ── 5. Paleidimas ────────────────────────────────────────────────────────────
echo.
echo  [4/4]  Paleidžiamas pokalbių robotas naršyklėje...
echo.
echo  ► Naršyklė atsidarys per kelias sekundes.
echo  ► Jei neatsidaro – eikite į: http://localhost:8501
echo  ► Sustabdyti: spauskite Ctrl+C šiame lange.
echo.
echo  ══════════════════════════════════════════════════
echo.

:: Atidaryti naršyklę po 2 sek.
start "" cmd /c "timeout /t 2 >nul && start http://localhost:8501"

streamlit run app.py --server.headless true --server.port 8501

pause
