#!/usr/bin/env bash

# Lanza un lote de simulaciones variando paquetes y potenciales.
# Cada ejecución crea figures/<run-id>/results_<run-id>.csv.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  PYTHON_BIN="python3"
fi

BATCH_ID="$(date +%Y%m%d_%H%M%S)_$$"

# Define el GRID que se quiere emplear
GRID=(--tf 20 --xmin -40 --xmax 40 --dx 0.5 --dt 0.05)

# === CASOS === #
# 1) Una barrera rectangular y un paquete.
"$PYTHON_BIN" main.py barrier \
  --run-id "${BATCH_ID}_barrera_1paquete" \
  --save-data "results_${BATCH_ID}_barrera_1paquete.csv" \
  "${GRID[@]}" \
  --packets 1 --x0 -15 \
  --V0 1.0 --x1 -1 --x2 1

# 2) La misma barrera, pero con dos paquetes.
"$PYTHON_BIN" main.py barrier \
  --run-id "${BATCH_ID}_barrera_2paquetes" \
  --save-data "results_${BATCH_ID}_barrera_2paquetes.csv" \
  "${GRID[@]}" \
  --packets 2 --x0 -15 15 \
  --V0 1.0 --x1 -1 --x2 1

# 3) Una barrera más alta y ancha.
"$PYTHON_BIN" main.py barrier \
  --run-id "${BATCH_ID}_barrera_alta" \
  --save-data "results_${BATCH_ID}_barrera_alta.csv" \
  "${GRID[@]}" \
  --packets 1 --x0 -15 \
  --V0 2.0 --x1 -2 --x2 2

# 4) Red de tres barreras y un paquete.
"$PYTHON_BIN" main.py lattice \
  --run-id "${BATCH_ID}_red_3barreras" \
  --save-data "results_${BATCH_ID}_red_3barreras.csv" \
  "${GRID[@]}" \
  --packets 1 --x0 -15 \
  --V0 1.0 --x1 -2 --x2 -1 \
  --n-barriers 3 --gap 2.0

# 5) Red de cinco barreras y dos paquetes.
"$PYTHON_BIN" main.py lattice \
  --run-id "${BATCH_ID}_red_5barreras_2paquetes" \
  --save-data "results_${BATCH_ID}_red_5barreras_2paquetes.csv" \
  "${GRID[@]}" \
  --packets 2 --x0 -15 15 \
  --V0 1.0 --x1 -3 --x2 -2 \
  --n-barriers 5 --gap 1.0

# 6) Potencial de Dirac y un paquete.
"$PYTHON_BIN" main.py dirac \
  --run-id "${BATCH_ID}_dirac_1paquete" \
  --save-data "results_${BATCH_ID}_dirac_1paquete.csv" \
  "${GRID[@]}" \
  --packets 1 --x0 -15 \
  --V0 1.0 --x1 0

# 7) Potencial de Dirac más intenso y dos paquetes.
"$PYTHON_BIN" main.py dirac \
  --run-id "${BATCH_ID}_dirac_2paquetes" \
  --save-data "results_${BATCH_ID}_dirac_2paquetes.csv" \
  "${GRID[@]}" \
  --packets 2 --x0 -15 15 \
  --V0 2.0 --x1 0

echo
echo "Lote terminado: ${BATCH_ID}"
echo "Para generar la figura comparativa:"
echo "  $PYTHON_BIN batch_analysis.py --pattern 'results_${BATCH_ID}_*.csv' --rows 2 --cols 4"
