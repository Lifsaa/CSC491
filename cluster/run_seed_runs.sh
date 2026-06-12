#!/usr/bin/env bash
# Multi-seed HPO runs on Nautilus (4w + 16w, reuses existing Ray cluster).
set -e

export PATH="$HOME/.kube/bin:$PATH"
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
  KUBECTL_DIR="/c/Users/Tony Stark/AppData/Local/Microsoft/WinGet/Packages/Kubernetes.kubectl_Microsoft.Winget.Source_8wekyb3d8bbwe"
  HELM_DIR="/c/Users/Tony Stark/AppData/Local/Microsoft/WinGet/Packages/Helm.Helm_Microsoft.Winget.Source_8wekyb3d8bbwe/windows-amd64"
  export PATH="$KUBECTL_DIR:$HELM_DIR:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

HPO_ITER="${1:-200}"

echo "==> Multi-seed HPO runs (seeds 0, 1, 2)"
for seed in 0 1 2; do
  echo ""
  echo "==> Seed $seed"
  ./cluster/run.sh --skip-deploy \
    --name "kyle_matrix_hpo_s${seed}" \
    --profile hpo \
    --workers 4,16 \
    --iterations "$HPO_ITER" \
    --seed "$seed"
done

echo ""
echo "==> Seed runs complete. Compare with:"
echo "  python src/compare_matrix.py kyle_matrix_hpo_s0 --workers 4 16"
echo "  python src/compare_matrix.py kyle_matrix_hpo_s1 --workers 4 16"
echo "  python src/compare_matrix.py kyle_matrix_hpo_s2 --workers 4 16"
