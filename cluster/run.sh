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
#   ./cluster/run.sh --tune           run Optuna HPO once, write configs/hpo_params.json, exit
#   ./cluster/run.sh --compare        matched baseline vs tuned runs (see COMPARE_* vars below)
#

#added iterations line on the execution here of train.py. Goal is to
#get one of the workers to spend 10 min training. B/c 16 worjers spet 10
#min to train. If another worker spends 10 minutes and gets 

#JUST RUN THIS WITH WORKERS 4 AND 16. IT WILL POP UP AS TEMP. THEN COMAPRE TIME INTERVALS TO SEE
#IF 16 IS GETTING BETTER RESULTS AT EARLIER TIME INTERVLAS 

set -e

NS="cal-poly-mpanto01"
WORKERS=(1 2 4 8 16)
# WORKERS=(16)
# WORKERS=(4 16)
# NAME="hyper_parameter_tuning_after"
NAME="long_test(5)"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$SCRIPT_DIR/.."
VALUES_FILE="$SCRIPT_DIR/values.yaml"
TRAIN_SCRIPT="$ROOT_DIR/src/train.py"
HPO_SCRIPT="$ROOT_DIR/src/tune_hpo.py"
HPO_CONFIG_LOCAL="$ROOT_DIR/configs/hpo_params.json"
RESULTS_DIR="$ROOT_DIR/results"

export PATH="$HOME/.krew/bin:$PATH"
export MSYS_NO_PATHCONV=1

SKIP_DEPLOY=false
CLEANUP=false
TUNE=false
COMPARE=false

# --compare settings (override via env if needed)
COMPARE_ITERATIONS="${COMPARE_ITERATIONS:-30}"
COMPARE_REPEATS="${COMPARE_REPEATS:-1}"

for arg in "$@"; do
    case $arg in
        --skip-deploy) SKIP_DEPLOY=true ;;
        --cleanup)     CLEANUP=true ;;
        --tune)        TUNE=true ;;
        --compare)     COMPARE=true ;;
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

# while true; do
#     RUNNING=$(kubectl get pods --selector=ray.io/cluster=raycluster-kuberay \
#         -n "$NS" --no-headers 2>/dev/null \
#         | grep -c "Running" || true)

#     echo "    $RUNNING / $EXPECTED_TOTAL pods running (${ELAPSED}s elapsed)"

#     if [ "$RUNNING" -ge "$EXPECTED_TOTAL" ]; then
#         log "All pods are up."
#         break
#     fi

#     if [ "$ELAPSED" -ge "$TIMEOUT" ]; then
#         echo "ERROR: Timed out waiting for pods. Check with:"
#         echo "  kubectl get pods --selector=ray.io/cluster=raycluster-kuberay -n $NS"
#         exit 1
#     fi

#     sleep "$POLL_INTERVAL"
#     ELAPSED=$((ELAPSED + POLL_INTERVAL))
# done
while true; do
    PODS=$(kubectl get pods --selector=ray.io/cluster=raycluster-kuberay \
        -n "$NS" --no-headers 2>/dev/null)

    RUNNING=$(echo "$PODS" | grep -c "Running" || true)

    echo "    $RUNNING / $EXPECTED_TOTAL pods running (${ELAPSED}s elapsed)"

    # Fast retry image pull failures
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
    log "Running Optuna TPE + MedianPruner HPO (--tune)…"
    mkdir -p "$(dirname "$HPO_CONFIG_LOCAL")"
    log "Copying tune_hpo.py to head pod..."
    (cd "$ROOT_DIR" && kubectl cp "src/tune_hpo.py" "$HEAD":/tmp/tune_hpo.py -n "$NS")
    log "Installing HPO dependency on head pod..."
    kubectl exec "$HEAD" -n "$NS" -- python -m pip install --no-cache-dir -q "optuna>=3.5.0"
    log "Starting HPO (writes /tmp/hpo_params.json on head)…"
    kubectl exec "$HEAD" -n "$NS" -- \
        env PYTHONUNBUFFERED=1 python /tmp/tune_hpo.py --cluster --no-cuda \
        --workers "${WORKERS[@]}" --n-trials 30 --max-iters 30 --config-path /tmp/hpo_params.json
    log "Copying hpo_params.json from head to $HPO_CONFIG_LOCAL..."
    (cd "$ROOT_DIR" && MSYS_NO_PATHCONV=1 kubectl cp "$HEAD":/tmp/hpo_params.json "configs/hpo_params.json" -n "$NS")
    log "HPO finished. Config saved to configs/hpo_params.json"
    exit 0
fi

#-n-trials 30 --max-iters 30

# --- Step 5: Copy code and install deps ---

log "Copying train.py to head pod..."
(cd "$ROOT_DIR" && kubectl cp "src/train.py" "$HEAD":/tmp/train.py -n "$NS")

TRAIN_CONFIG_ARGS=()
if [ -f "$HPO_CONFIG_LOCAL" ]; then
    log "Copying HPO config to head pod ($HPO_CONFIG_LOCAL)..."
    (cd "$ROOT_DIR" && kubectl cp "configs/hpo_params.json" "$HEAD":/tmp/hpo_params.json -n "$NS")
    TRAIN_CONFIG_ARGS=(--config /tmp/hpo_params.json)
else
    log "No local configs/hpo_params.json — training with built-in defaults (run with --tune to generate)."
fi

# Pip-only installs avoid conda’s heavy solver (RAM) on small pods. Workers run
# one-at-a-time so the cluster is not hit with N concurrent conda/pip (OOM → 137).
log "Installing dependencies on head pod..."
# kubectl exec "$HEAD" -n "$NS" -- bash -c '
#     set -e
#     export PIP_DISABLE_PIP_VERSION_CHECK=1
#     # box2d-py has no wheel for cp39 and needs gcc+swig, which are not in the
#     # rayproject/ray image. Install the prebuilt binary from conda-forge and
#     # then let pip handle the rest (no [box2d] extra -> no sdist rebuild).
#     conda install -y -q -c conda-forge --solver=libmamba box2d-py
#     pip install --no-cache-dir -q torch --index-url https://download.pytorch.org/whl/cpu
#     pip install --no-cache-dir -q gymnasium pygame
# '

log "Installing dependencies on worker pods (sequential, one pod at a time)..."
# WORKER_PODS=$(kubectl get pods --selector=ray.io/node-type=worker \
#     -o custom-columns=POD:.metadata.name --no-headers -n "$NS")

# WORKER_INDEX=0
# WORKER_TOTAL=$(echo "$WORKER_PODS" | wc -w | tr -d " ")
# for wp in $WORKER_PODS; do
#     WORKER_INDEX=$((WORKER_INDEX + 1))
#     log "  [$WORKER_INDEX/$WORKER_TOTAL] $wp"
#     kubectl exec "$wp" -n "$NS" -- bash -c '
#         set -e
#         export PIP_DISABLE_PIP_VERSION_CHECK=1
#         conda install -y -q -c conda-forge box2d-py
#         pip install --no-cache-dir -q torch --index-url https://download.pytorch.org/whl/cpu
#         pip install --no-cache-dir -q gymnasium pygame
#     '
#     # Brief pause so kube/node memory can settle before the next pod.
#     sleep 3
# done
log "All worker pods have torch + gymnasium[box2d]."

kubectl exec "$HEAD" -n "$NS" -- mkdir -p /tmp/results

# --- Step 6: Run experiments ---

if $COMPARE; then
    if [ ! -f "$HPO_CONFIG_LOCAL" ]; then
        echo "ERROR: --compare requires configs/hpo_params.json (run with --tune first)."
        exit 1
    fi

    log "Compare mode: ${COMPARE_ITERATIONS} iterations, ${COMPARE_REPEATS} repeat(s) per arm"
    log "Copying HPO config to head pod ($HPO_CONFIG_LOCAL)..."
    (cd "$ROOT_DIR" && kubectl cp "configs/hpo_params.json" "$HEAD":/tmp/hpo_params.json -n "$NS")

    COMPARE_RUN_NAMES=()
    for r in $(seq 1 "$COMPARE_REPEATS"); do
        BASELINE_NAME="hpo_cmp_baseline_r${r}"
        TUNED_NAME="hpo_cmp_tuned_r${r}"
        COMPARE_RUN_NAMES+=("$BASELINE_NAME" "$TUNED_NAME")

        for w in "${WORKERS[@]}"; do
            log "Compare [repeat $r]: $w workers, baseline (default params)..."
            kubectl exec "$HEAD" -n "$NS" -- \
                env RESULTS_DIR=/tmp/results python /tmp/train.py --workers "$w" --name "$BASELINE_NAME" --cluster \
                --iterations "$COMPARE_ITERATIONS"
            echo ""

            log "Compare [repeat $r]: $w workers, tuned (HPO config)..."
            kubectl exec "$HEAD" -n "$NS" -- \
                env RESULTS_DIR=/tmp/results python /tmp/train.py --workers "$w" --name "$TUNED_NAME" --cluster \
                --iterations "$COMPARE_ITERATIONS" --config /tmp/hpo_params.json
            echo ""
        done
    done

    log "Copying compare results from head pod..."
    for run_name in "${COMPARE_RUN_NAMES[@]}"; do
        mkdir -p "$RESULTS_DIR/runs/$run_name"
        for w in "${WORKERS[@]}"; do
            REMOTE="/tmp/results/runs/${run_name}/${w}w_cpu_${run_name}.json"
            LOCAL_REL="results/runs/${run_name}/${w}w_cpu_${run_name}.json"
            (cd "$ROOT_DIR" && MSYS_NO_PATHCONV=1 kubectl cp "$HEAD":"$REMOTE" "$LOCAL_REL" -n "$NS") 2>/dev/null || \
                echo "  warning: could not copy $REMOTE"
        done
    done

    log "HPO comparison summary:"
    echo ""
    (cd "$ROOT_DIR" && python src/analysis/compare_hpo.py)
else
    for w in "${WORKERS[@]}"; do
        log "Running experiment: $w workers, 30 iterations..."
        kubectl exec "$HEAD" -n "$NS" -- \
            env RESULTS_DIR=/tmp/results python /tmp/train.py --workers "$w" --name "$NAME" --cluster --iterations 200 \
            "${TRAIN_CONFIG_ARGS[@]}"
        echo ""
    done

    # --- Step 7: Copy results back ---

    log "Copying results from head pod..."
    mkdir -p "$RESULTS_DIR/runs/$NAME"
    for w in "${WORKERS[@]}"; do
        REMOTE="/tmp/results/runs/${NAME}/${w}w_cpu_${NAME}.json"
        LOCAL_REL="results/runs/${NAME}/${w}w_cpu_${NAME}.json"
        (cd "$ROOT_DIR" && MSYS_NO_PATHCONV=1 kubectl cp "$HEAD":"$REMOTE" "$LOCAL_REL" -n "$NS") 2>/dev/null || \
            echo "  warning: could not copy $REMOTE"
    done

    # --- Step 8: Show comparison ---

    log "Results summary:"
    echo ""
    (cd "$ROOT_DIR" && python src/analysis/compare_results.py)
fi

echo ""
log "All done. Results saved to $RESULTS_DIR/"
log "To tear down the cluster: ./cluster/run.sh --cleanup"

