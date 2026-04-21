#!/usr/bin/env bash
#
# Nautilus scaling experiment runner.
# Deploys a Ray cluster, runs PPO training at different worker counts,
# and pulls results back to your laptop.
#
# Usage:
#   ./cluster/run.sh                  full pipeline (deploy + run + pull results)
#   ./cluster/run.sh --skip-deploy    skip helm deploy, reuse running cluster
#   ./cluster/run.sh --cleanup        tear down the cluster when done
#

set -e

NS="cal-poly-mpanto01"
WORKERS=(1 2 4 8 16)
NAME="nautilus"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$SCRIPT_DIR/.."
VALUES_FILE="$SCRIPT_DIR/values.yaml"
TRAIN_SCRIPT="$ROOT_DIR/src/train.py"
RESULTS_DIR="$ROOT_DIR/results"

export PATH="$HOME/.krew/bin:$PATH"
export MSYS_NO_PATHCONV=1

SKIP_DEPLOY=false
CLEANUP=false

for arg in "$@"; do
    case $arg in
        --skip-deploy) SKIP_DEPLOY=true ;;
        --cleanup)     CLEANUP=true ;;
    esac
done

log() { echo "==> $*"; }

# Install all deps on a single pod.
#
# Box2d strategy:
#   1. conda install box2d-py  → pre-built binary, no compiler needed
#   2. pip install gymnasium   → plain, NO [box2d] extra, so pip never
#                                tries to recompile box2d from source
#
# Do NOT pip install numpy/pandas — conda's ABI-matched versions must stay intact.
install_deps() {
    local POD=$1
    kubectl exec "$POD" -n "$NS" -- bash -c "
        set -e

        echo '[deps] Installing box2d via conda (pre-built binary)...'
        conda install -y -q -c conda-forge box2d-py

        echo '[deps] Installing gymnasium (plain, no box2d extra)...'
        pip install -q gymnasium pygame psutil

        echo '[deps] Installing torch (CPU)...'
        pip install -q torch --index-url https://download.pytorch.org/whl/cpu

        echo '[deps] Verifying box2d import...'
        python -c 'import Box2D; import gymnasium; print(\"OK\")'

        echo '[deps] Done on pod.'
    "
}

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
    helm install raycluster kuberay/ray-cluster -n "$NS" -f "$VALUES_FILE"
fi

# --- Step 2: Wait for all pods to be Running ---

EXPECTED_WORKERS=16
EXPECTED_TOTAL=$((EXPECTED_WORKERS + 1))
TIMEOUT=600
ELAPSED=0
POLL_INTERVAL=15

log "Waiting for $EXPECTED_TOTAL pods to be Running (timeout: ${TIMEOUT}s)..."

while true; do
    RUNNING=$(kubectl get pods --selector=ray.io/cluster=raycluster-kuberay \
        -n "$NS" --no-headers 2>/dev/null \
        | grep -c "Running" || true)

    echo "    $RUNNING / $EXPECTED_TOTAL pods running (${ELAPSED}s elapsed)"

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
kubectl exec "$HEAD" -n "$NS" -- python -c "
import ray
ray.init(address='auto')
print('Cluster resources:', ray.cluster_resources())
ray.shutdown()
"

# --- Step 5: Copy train.py ---

log "Copying train.py to head pod..."
kubectl cp "$TRAIN_SCRIPT" "$HEAD":/tmp/train.py -n "$NS"

# --- Step 6: Install deps on head + all workers in parallel ---

log "Installing deps on head + all workers in parallel (this takes ~2-3 min)..."

WORKER_PODS=$(kubectl get pods --selector=ray.io/node-type=worker \
    -o custom-columns=POD:.metadata.name --no-headers -n "$NS")

install_deps "$HEAD" &

for wp in $WORKER_PODS; do
    install_deps "$wp" &
done

wait
log "All deps installed."

kubectl exec "$HEAD" -n "$NS" -- mkdir -p /tmp/results

# --- Step 7: Run experiments ---

for w in "${WORKERS[@]}"; do
    log "Running experiment: $w workers, 30 iterations..."
    kubectl exec "$HEAD" -n "$NS" -- \
        env RESULTS_DIR=/tmp/results python /tmp/train.py --workers "$w" --name "$NAME" --cluster
    echo ""
done

# --- Step 8: Copy results back ---

log "Copying results from head pod..."
mkdir -p "$RESULTS_DIR"
for w in "${WORKERS[@]}"; do
    REMOTE="/tmp/results/${w}w_cpu_${NAME}.json"
    LOCAL="$RESULTS_DIR/${w}w_cpu_${NAME}.json"
    kubectl cp "$HEAD":"$REMOTE" "$LOCAL" -n "$NS" 2>/dev/null || \
        echo "  warning: could not copy $REMOTE"
done

# --- Step 9: Show comparison ---

log "Results summary:"
echo ""
python "$ROOT_DIR/src/compare.py"

echo ""
log "All done. Results saved to $RESULTS_DIR/"
log "To tear down the cluster: ./cluster/run.sh --cleanup"