#!/bin/bash
# run-benchmark.sh - Run AIPerf load tests against the Dynamo frontend (NodePort 30100)
#
# Run this from a JupyterLab terminal (File -> New -> Terminal), not from a notebook cell:
# AIPerf draws a live dashboard in the terminal and keeps running for a few minutes.
#
# Usage:
#   resources/run-benchmark.sh baseline   # 1 request at a time, 100 requests        (Lab 1)
#   resources/run-benchmark.sh high       # 8 requests at a time, 200 requests       (Labs 1 and 2)
#   resources/run-benchmark.sh rate       # 4 new requests per second, 200 requests  (optional)
#   resources/run-benchmark.sh sustained  # 8 requests at a time for 2 minutes        (Lab 2: watch it in Grafana)
#   resources/run-benchmark.sh prefix     # document Q&A: many requests share long prefixes (Lab 3)
#
# Each run is saved in ~/dynamo-brev-workshop/artifacts/benchmarks/<mode>-<timestamp>/ together with
# run-info.json, which records the deployment and router mode that were measured.

set -euo pipefail

MODE="${1:-baseline}"
NAMESPACE="${NAMESPACE:-dynamo}"
MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$REPO_DIR/artifacts/benchmarks/${MODE}-$(date +%Y%m%d-%H%M%S)"

# The frontend is exposed on NodePort 30100 of this node (see Lab 1, Section 3).
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
if [ -z "$NODE_IP" ]; then
    echo "❌ Could not get the node IP. Is kubectl configured? Try: kubectl get nodes"
    exit 1
fi
FRONTEND_URL="http://$NODE_IP:30100"

# Lab 1 installs AIPerf with `uv tool install`, which puts the aiperf command in ~/.local/bin.
export PATH="$HOME/.local/bin:$PATH"
if ! command -v aiperf &> /dev/null; then
    echo "❌ aiperf is not installed. Run the 'Install AIPerf' cell in Lab 1 (Section 6, Step 1), or: uv tool install aiperf==0.14.0"
    exit 1
fi

if ! curl -sf -m 5 "$FRONTEND_URL/v1/models" > /dev/null; then
    echo "❌ No Dynamo frontend answering at $FRONTEND_URL"
    echo "   Check: kubectl get pods,svc -n $NAMESPACE"
    exit 1
fi

# Which DynamoGraphDeployment is behind port 30100, and which router mode its frontend uses.
DEPLOYMENT=$(kubectl get svc vllm-frontend-nodeport -n "$NAMESPACE" \
    -o jsonpath='{.spec.selector.nvidia\.com/dynamo-graph-deployment-name}' 2>/dev/null || true)
ROUTER_MODE=$(kubectl get dgd "${DEPLOYMENT:-none}" -n "$NAMESPACE" \
    -o jsonpath='{.spec.components[?(@.type=="frontend")].podTemplate.spec.containers[0].env[?(@.name=="DYN_ROUTER_MODE")].value}' 2>/dev/null || true)
DEPLOYMENT="${DEPLOYMENT:-unknown}"
ROUTER_MODE="${ROUTER_MODE:-round-robin}"   # round-robin is the frontend's default

# AIPerf generates random synthetic prompts from a seed. Every run gets a new seed, so new prompts:
# the workers keep the KV cache of earlier prompts (prefix caching), and re-sending the same prompts
# would make a later run look faster than it really is. The seed is saved in run-info.json; to repeat
# a run exactly, pass it back: SEED=<seed> resources/run-benchmark.sh <mode>
SEED="${SEED:-$(date +%s)}"

case "$MODE" in
    baseline)
        DESC="1 concurrent request, 100 requests: best-case latency for a single user"
        ARGS=(--concurrency 1 --request-count 100 --isl 550 --osl 150)
        ;;
    high)
        DESC="8 concurrent requests, 200 requests: how latency changes as users pile up"
        ARGS=(--concurrency 8 --request-count 200 --isl 550 --osl 150)
        ;;
    rate)
        DESC="4 new requests per second, 200 requests: a steady arrival rate, like real traffic"
        ARGS=(--request-rate 4 --request-count 200 --isl 550 --osl 150)
        ;;
    sustained)
        DESC="8 concurrent requests for 2 minutes: steady load to watch live in Grafana"
        # 2,000 different prompts: more than the ~1,000 requests sent in 2 minutes, so none repeats.
        ARGS=(--concurrency 8 --benchmark-duration 120 --benchmark-grace-period 30
              --num-dataset-entries 2000 --isl 550 --osl 150)
        ;;
    prefix)
        DESC="document Q&A: 199 documents of 2000 tokens, each request = one document + a 100-token question, 8 concurrent"
        ARGS=(--concurrency 8 --request-count 800 --num-prefix-prompts 199 --prefix-prompt-length 2000
              --isl 100 --osl 100)
        ;;
    *)
        echo "Usage: $0 {baseline|high|rate|sustained|prefix}"
        echo ""
        echo "  baseline  - 1 concurrent request, 100 requests"
        echo "  high      - 8 concurrent requests, 200 requests"
        echo "  rate      - 4 requests/second, 200 requests"
        echo "  sustained - 8 concurrent requests for 2 minutes"
        echo "  prefix    - shared-prefix (document Q&A) workload for KV-aware routing"
        exit 1
        ;;
esac

# Options shared by every mode:
#   --endpoint-type chat --streaming : OpenAI chat API with token streaming (needed to measure TTFT/ITL)
#   --isl / --osl                    : synthetic prompt length / response length, in tokens. The model can end
#                                      an answer before --osl tokens (here a few percent of them do); AIPerf then
#                                      logs an "OSL mismatch" warning. That's expected: the summary reports the
#                                      real lengths. (Forcing exact lengths with ignore_eos would make all 8
#                                      requests of a run finish together and start their KV-cache transfers at
#                                      the same moment, which is not what real traffic looks like.)
#   --random-seed                    : which synthetic prompts are generated (see SEED above)
COMMON=(--model "$MODEL" --url "$FRONTEND_URL" --endpoint-type chat --streaming
        --random-seed "$SEED" --artifact-dir "$OUT_DIR" --log-level warning)

mkdir -p "$OUT_DIR"
cat > "$OUT_DIR/run-info.json" <<EOF
{"mode": "$MODE", "deployment": "$DEPLOYMENT", "router_mode": "$ROUTER_MODE", "seed": $SEED, "started": "$(date -Iseconds)"}
EOF

echo "=========================================="
echo "Benchmark: $MODE"
echo "  $DESC"
echo "  Target:  $FRONTEND_URL  ($MODEL)"
echo "  Deployment: $DEPLOYMENT  (router mode: $ROUTER_MODE)"
echo "  Results: $OUT_DIR"
echo "=========================================="
echo ""

aiperf profile "${COMMON[@]}" "${ARGS[@]}"

echo ""
echo "✓ Benchmark complete. Summary CSV/JSON files are in:"
echo "  $OUT_DIR"
