#!/usr/bin/env bash
# Run Kyle's Nautilus comparison matrix (reuses existing Ray cluster).
set -e

export PATH="$HOME/.kube/bin:$PATH"
# Windows Git Bash: add winget kubectl/helm if not on PATH
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
  KUBECTL_DIR="/c/Users/Tony Stark/AppData/Local/Microsoft/WinGet/Packages/Kubernetes.kubectl_Microsoft.Winget.Source_8wekyb3d8bbwe"
  HELM_DIR="/c/Users/Tony Stark/AppData/Local/Microsoft/WinGet/Packages/Helm.Helm_Microsoft.Winget.Source_8wekyb3d8bbwe/windows-amd64"
  export PATH="$KUBECTL_DIR:$HELM_DIR:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

HPO_ITER="${1:-200}"

echo "==> Nautilus matrix (baseline/scaled/hpo, 4w+16w)"
./cluster/run.sh --skip-deploy --name kyle_matrix_baseline --profile baseline --workers 4,16 --iterations 30
./cluster/run.sh --skip-deploy --name kyle_matrix_scaled --profile scaled --workers 4,16 --iterations 30
./cluster/run.sh --skip-deploy --name kyle_matrix_hpo --profile hpo --workers 4,16 --iterations "$HPO_ITER"

echo "==> Done. Compare with:"
echo "  python src/compare_matrix.py kyle_matrix_baseline --workers 4 16"
echo "  python src/compare_matrix.py kyle_matrix_scaled --workers 4 16"
echo "  python src/compare_matrix.py kyle_matrix_hpo --workers 4 16"
