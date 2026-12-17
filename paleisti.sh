#!/usr/bin/env bash
set -e

echo ""
echo " ╔══════════════════════════════════════════════════╗"
echo " ║      🏛️  MUZIEJAUS POKALBIŲ ROBOTAS             ║"
echo " ║          Automatinis paleidimas                  ║"
echo " ╚══════════════════════════════════════════════════╝"
echo ""

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ── 1. Virtualus aplinkas ────────────────────────────────────────────────────
if [ ! -f "venv/bin/activate" ]; then
    echo " [1/4]  Kuriamas virtualus aplinkas..."
    python3 -m venv venv
else
    echo " [1/4]  Virtualus aplinkas jau yra."
fi
source venv/bin/activate

# ── 2. Priklausomybės ────────────────────────────────────────────────────────
echo " [2/4]  Tikrinamos priklausomybės..."
python -c "import streamlit, transformers, sklearn, openpyxl" 2>/dev/null || {
    echo "        Diegiamos bibliotekos..."
    pip install -q -r requirements.txt
}

# ── 3. Modelio mokymas ───────────────────────────────────────────────────────
if [ ! -f "models/museum_bert/config.json" ]; then
    echo ""
    echo " [3/4]  Modelis nerastas – pradedamas mokymas..."
    echo "        Su GPU tai užtruks ~5-10 min."
    echo ""
    python train.py
    echo " ✔  Mokymas baigtas!"
else
    echo " [3/4]  Modelis jau apmokytas."
fi

# ── 4. Paleidimas ────────────────────────────────────────────────────────────
echo ""
echo " [4/4]  Paleidžiamas pokalbių robotas..."
echo ""
echo " ► Atidaryti: http://localhost:8501"
echo " ► Sustabdyti: Ctrl+C"
echo ""

# Automatiškai atidaryti naršyklę
(sleep 2 && {
    if command -v xdg-open &>/dev/null; then xdg-open "http://localhost:8501"
    elif command -v open &>/dev/null; then open "http://localhost:8501"
    fi
}) &

streamlit run app.py --server.headless true --server.port 8501
