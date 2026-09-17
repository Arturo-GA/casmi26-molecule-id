#!/usr/bin/env bash
# Sube el script a Kaggle y lo pone a correr.
set -euo pipefail
cd "$(dirname "$0")/.."
kaggle kernels push -p kaggle
echo
echo "Seguimiento:  bash tools/kernel_status.sh"
