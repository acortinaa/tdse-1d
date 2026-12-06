#!/usr/bin/env bash

# El lote y sus comparativas se generan desde el mismo script Python.
# De todos modos, se puede llamar directamente como python3 src/batch_analysis.py
exec "${PYTHON_BIN:-python3}" "$(dirname "${BASH_SOURCE[0]}")/batch_analysis.py" "$@"
