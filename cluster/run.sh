#!/usr/bin/env bash
#
# Nautilus scaling experiment runner.
#
# Usage:
#   ./cluster/run.sh --name matrix_hpo --profile hpo --workers 4,16 --iterations 200
#   ./cluster/run.sh --skip-deploy --name matrix_scaled --profile scaled
#   ./cluster/run.sh --tune
#   ./cluster/run.sh --cleanup
#

set -e

NS="cal-poly-mpanto01"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$SCRIPT_DIR/.."
VALUES_FILE="$SCRIPT_DIR/values.yaml"
HPO_CONFIG_LOCAL="$ROOT_DIR/configs/hpo_params.json"
RESULTS_DIR="$ROOT_DIR/results"

export PATH="$HOME/.krew/bin:$PATH"
export MSYS_NO_PATHCONV=1

# Defaults (override with flags)
NAME="matrix_run"
ITERATIONS=30
PROFILE="hpo"
SEED=""
WORKERS=(1 2 4 8 16)
SKIP_DEPLOY=false
CLEANUP=false
TUNE=false

usage() {
    cat <<'EOF'
Usage: ./cluster/run.sh [options]

Options:
  --name NAME           experiment folder under results/runs/ (default: matrix_run)
  --iterations N        training iterations per worker count (default: 30)
  --profile PROFILE     baseline | scaled | hpo (default: hpo)
  --workers LIST        comma-separated worker counts (default: 1,2,4,8,16)
  --seed N              random seed passed to train.py
  --skip-deploy         reuse existing cluster
  --tune                run Optuna HPO, write configs/hpo_params.json, exit
  --cleanup             tear down cluster and exit
  -h, --help            show this help

Examples:
  ./cluster/run.sh --name matrix_hpo --profile hpo --workers 4,16 --iterations 200
  ./cluster/run.sh --name matrix_baseline --profile baseline --workers 1,4,8,16 --iterations 30
  ./cluster/run.sh --tune --workers 1,2,4,8,16
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name)        NAME="$2"; shift 2 ;;
        --iterations)  ITERATIONS="$2"; shift 2 ;;
        --profile)     PROFILE="$2"; shift 2 ;;
        --seed)        SEED="$2"; shift 2 ;;
        --workers)
            IFS=',' read -ra WORKERS <<< "$2"
            shift 2
            ;;
        --skip-deploy) SKIP_DEPLOY=true; shift ;;
        --cleanup)     CLEANUP=true; shift ;;
        --tune)        TUNE=true; shift ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

log() { echo "==> $*"; }

if $CLEANUP; then
    log "Tearing down cluster..."
    helm uninstall raycluster -n "$NS" 2>/dev/null || true
    log "Done. Cluster removed."
    exit 0
fi

# --- Step 1: Deploy the Ray cluster ---

if $SKIP_DEPLOY; then
    log "Skipping deploy (--skip-deploy)"
else
    log "Deploying Ray cluster to namespace $NS..."
    helm uninstall raycluster -n "$NS" 2>/dev/null || true
    sleep 5
    helm install raycluster kuberay/ray-cluster -n "$NS" -f "$(cygpath -w "$VALUES_FILE" 2>/dev/null || echo "$VALUES_FILE")"
fi

# --- Step 2: Wait for all pods to be Running ---

EXPECTED_WORKERS=16
EXPECTED_TOTAL=$((EXPECTED_WORKERS + 1))
TIMEOUT=600
ELAPSED=0
POLL_INTERVAL=20

log "Waiting for $EXPECTED_TOTAL pods to be Running (timeout: ${TIMEOUT}s)..."

while true; do
    PODS=$(kubectl get pods --selector=ray.io/cluster=raycluster-kuberay \
        -n "$NS" --no-headers 2>/dev/null)

    RUNNING=$(echo "$PODS" | grep -c "Running" || true)
    echo "    $RUNNING / $EXPECTED_TOTAL pods running (${ELAPSED}s elapsed)"

    BAD_PODS=$(echo "$PODS" | awk '$3 ~ /ImagePullBackOff|ErrImagePull|Init:ImagePullBackOff|Init:ErrImagePull/ {print $1}')
    if [ -n "$BAD_PODS" ]; then
        echo "Image pull failure detected. Deleting stuck pods for immediate retry:"
        echo "$BAD_PODS"
        echo "$BAD_PODS" | xargs -r kubectl delete pod -n "$NS"
    fi

    if [ "$RUNNING" -ge "$EXPECTED_TOTAL" ]; then
        log "All pods are up."
        break
    fi

    if [ "$ELAPSED" -ge "$TIMEOUT" ]; then
        echo "ERROR: Timed out waiting for pods. Check with:"
        echo "  kubectl get pods --selector=ray.io/cluster=raycluster-kuberay -n $NS"
        exit 1
    fi

    sleep "$POLL_INTERVAL"
    ELAPSED=$((ELAPSED + POLL_INTERVAL))
done

# --- Step 3: Find head pod ---

HEAD=$(kubectl get pods --selector=ray.io/node-type=head \
    -o custom-columns=POD:.metadata.name --no-headers -n "$NS")

if [ -z "$HEAD" ]; then
    echo "ERROR: Could not find head pod."
    exit 1
fi

log "Head pod: $HEAD"

# --- Step 4: Verify cluster resources ---

log "Verifying Ray cluster resources..."
kubectl exec "$HEAD" -n "$NS" -- python -c "import ray; ray.init(); print(ray.cluster_resources())"

if $TUNE; then
    log "Running Optuna HPO (--tune)..."
    mkdir -p "$(dirname "$HPO_CONFIG_LOCAL")"
    (cd "$ROOT_DIR" && kubectl cp "src/tune_hpo.py" "$HEAD":/tmp/tune_hpo.py -n "$NS")
    kubectl exec "$HEAD" -n "$NS" -- python -m pip install --no-cache-dir -q "optuna>=3.5.0"
    kubectl exec "$HEAD" -n "$NS" -- \
        env PYTHONUNBUFFERED=1 python /tmp/tune_hpo.py --cluster --no-cuda \
        --workers "${WORKERS[@]}" --n-trials 30 --max-iters 30 --config-path /tmp/hpo_params.json
    (cd "$ROOT_DIR" && MSYS_NO_PATHCONV=1 kubectl cp "$HEAD":/tmp/hpo_params.json "configs/hpo_params.json" -n "$NS")
    log "HPO finished. Config saved to configs/hpo_params.json"
    exit 0
fi

# --- Step 5: Copy training code ---

log "Experiment: name=$NAME profile=$PROFILE iterations=$ITERATIONS workers=${WORKERS[*]} seed=${SEED:-none}"
log "Copying train.py to head pod..."
(cd "$ROOT_DIR" && kubectl cp "src/train.py" "$HEAD":/tmp/train.py -n "$NS")

TRAIN_CONFIG_ARGS=()
if [ "$PROFILE" = "hpo" ] && [ -f "$HPO_CONFIG_LOCAL" ]; then
    log "Copying HPO config to head pod..."
    (cd "$ROOT_DIR" && kubectl cp "configs/hpo_params.json" "$HEAD":/tmp/hpo_params.json -n "$NS")
    TRAIN_CONFIG_ARGS=(--config /tmp/hpo_params.json)
elif [ "$PROFILE" = "hpo" ]; then
    log "WARNING: profile=hpo but configs/hpo_params.json missing — run ./cluster/run.sh --tune first"
fi

kubectl exec "$HEAD" -n "$NS" -- mkdir -p "/tmp/results/runs/${NAME}"

# --- Step 6: Run experiments ---

for w in "${WORKERS[@]}"; do
    log "Running: $w workers, $ITERATIONS iterations, profile=$PROFILE..."
    TRAIN_ARGS=(
        --workers "$w"
        --name "$NAME"
        --cluster
        --iterations "$ITERATIONS"
        --profile "$PROFILE"
        "${TRAIN_CONFIG_ARGS[@]}"
    )
    if [ -n "$SEED" ]; then
        TRAIN_ARGS+=(--seed "$SEED")
    fi
    kubectl exec "$HEAD" -n "$NS" -- \
        env RESULTS_DIR=/tmp/results python /tmp/train.py "${TRAIN_ARGS[@]}"
    echo ""
done

# --- Step 7: Copy results back ---

log "Copying results from head pod..."
mkdir -p "$RESULTS_DIR/runs/$NAME"
for w in "${WORKERS[@]}"; do
    REMOTE="/tmp/results/runs/${NAME}/${w}w_cpu_${NAME}.json"
    if [ -n "$SEED" ]; then
        REMOTE="/tmp/results/runs/${NAME}/${w}w_cpu_${NAME}_seed${SEED}.json"
    fi
    LOCAL_REL="results/runs/${NAME}/$(basename "$REMOTE")"
    (cd "$ROOT_DIR" && MSYS_NO_PATHCONV=1 kubectl cp "$HEAD":"$REMOTE" "$LOCAL_REL" -n "$NS") 2>/dev/null || \
        echo "  warning: could not copy $REMOTE"
done

# --- Step 8: Show comparison ---

log "Matrix summary:"
echo ""
(cd "$ROOT_DIR" && python src/compare_matrix.py "$NAME" --workers "${WORKERS[@]}")

echo ""
log "All done. Results saved to $RESULTS_DIR/runs/$NAME/"
log "To tear down the cluster: ./cluster/run.sh --cleanup"
