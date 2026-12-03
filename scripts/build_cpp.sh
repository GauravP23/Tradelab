#!/usr/bin/env bash
# Build the optional pybind11 performance kernel into tradelab/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
BUILD_DIR="${BUILD_DIR:-build/cpp}"

cmake -S cpp -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$("$PYTHON" -m pybind11 --cmakedir)" \
  -DPython3_EXECUTABLE="$(command -v "$PYTHON")"

cmake --build "$BUILD_DIR" --parallel

echo
echo "Native kernel built. Verify with:"
echo "  $PYTHON -c 'from tradelab.metrics import native_version; print(native_version())'"
