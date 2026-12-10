---
jupyter:
  jupytext:
    cell_metadata_filter: -all
    formats: ipynb,md
    main_language: python
    notebook_metadata_filter: kernelspec,jupytext,-widgets,-language_info
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

# Lab 3: KV-Aware Routing

## Overview

In Lab 1 you split one request's work across two GPUs (disaggregation). In this lab you'll use the two GPUs differently: as two **identical workers**, each doing the full job for the requests it gets. That is the most common way to scale out LLM serving, and it raises a question: *which worker should get each request?*

LLMs can skip work for any part of a prompt they have seen recently (the **prefix cache**), but each worker only remembers what *it* has processed. Dynamo's **KV-aware router** keeps track of what every worker has cached and sends each request where it will be cheapest to serve. You'll watch it make those decisions, measure the difference against simple round-robin, and see it under load in Grafana.

```
                             requests (port 30100)
                                     │
                                     ▼
                   ┌───────────────────────────────────┐
                   │  Frontend + KV router              │  keeps an index of which worker
                   │  (DYN_ROUTER_MODE=kv)              │  has cached which prompt prefixes
                   └──────┬─────────────────────▲──────┘
            "send this    │                     │  KV events: "I stored these blocks",
             request to   │                     │             "I removed those blocks"
             worker 2"    ▼                     │
              ┌──────────────────┐   ┌──────────────────┐
              │ Worker 1 (GPU 0) │   │ Worker 2 (GPU 1) │   identical vLLM workers,
              │ prefill + decode │   │ prefill + decode │   each with its own KV cache
              └──────────────────┘   └──────────────────┘
```

**What you'll learn**
- 🎓 How **prefix caching** lets an engine skip recomputing a prompt's beginning, and how to see it in the API response
- 🎓 Why several workers behind a simple load balancer waste their caches
- 🎓 How Dynamo's router learns each worker's cache contents (**KV events**) and scores workers (**cost = prefill work + decode load**)
- 🎓 How to compare routing strategies with a controlled experiment, and why results under load can differ
- 🎓 When to choose aggregated workers, KV-aware routing or disaggregation

**Duration**: ~60 minutes

**Prerequisites**: Labs 1 and 2. This lab **replaces** the Lab 1 deployment, because it needs both GPUs.

---

## Background: Four Ideas You Need for This Lab

**1. Blocks and prefix caching.** vLLM stores the KV cache in **blocks** of 16 tokens. Each block is identified by a hash of its own tokens *and of all the tokens before it*. So two prompts share cached blocks only for an identical **prefix** (beginning): the same system prompt, the same document, the same earlier turns of a conversation. When a new prompt starts with blocks that are still in GPU memory, vLLM reuses them instead of recomputing them. This is **prefix caching**, and it is on by default. The API reports it in `usage.prompt_tokens_details.cached_tokens`.

```
prompt 1:   [ document A .................................... ][ question 1 ]
prompt 2:   [ document A .................................... ][ question 2 ]
             └───── same tokens → same block hashes → reused ──┘└─ computed ─┘
```

**2. Several workers, several separate caches.** To serve more users, you run several identical workers. This is **data parallelism**: each worker has a full copy of the model on its own GPU, and its own KV cache. A simple load balancer such as round-robin doesn't know what each cache holds. With 2 workers, a follow-up question about document A lands on a worker that has never seen A about half of the time. With 8 workers that happens 7 times out of 8. Every such **miss** recomputes the whole document, and the same document ends up cached on several workers, which wastes GPU memory.

**3. The KV-aware router.** Dynamo's router keeps track of what each worker has cached:
- Whenever a worker's vLLM engine stores or removes a KV block, the worker publishes a **KV event** ("worker 2 stored blocks with hashes h1, h2, h3...").
- The router, which runs inside the frontend, applies these events to a **global index**: a prefix tree of block hashes that answers "how many leading blocks of this prompt does each worker already have?"
- For every request it computes a **cost** for each worker and picks the cheapest:

```
cost  =  prefill blocks                                 +  decode blocks
         prompt blocks this worker would still have         KV blocks this worker would be holding
         to compute (prompt minus its cached prefix),       for running requests, including this
         plus prefill work already queued on it             one (a measure of how busy it is)
```

A cache hit makes the prefill part small; a busy worker makes the decode part large. So the router is a **cost optimizer**, not a "sticky" rule: it balances cache reuse against load.

**4. No NATS in Dynamo 1.x.** Earlier Dynamo releases carried KV events over a NATS message bus, which you had to install. In Dynamo 1.7 each worker forwards its engine's events over Dynamo's **event plane** (direct ZMQ connections to the routers), and the router finds the workers through Kubernetes. There is nothing extra to install.

---

## Section 1: Free the GPUs

### Objectives
- See which pods hold the GPUs
- Remove the Lab 1 deployment so this lab can use both GPUs

### Step 1: Lab Variables and GPU Usage

A GPU assigned to a pod is reserved for it until the pod stops, even when it's idle. Kubernetes keeps reporting the node's *allocatable* GPUs as 2 either way, so to see what's free you have to look at which pods have claimed one.

```bash
export RELEASE_VERSION=${RELEASE_VERSION:-1.7.1}
export NAMESPACE=${NAMESPACE:-dynamo}
export MODEL=${MODEL:-nvidia/Llama-3.1-Nemotron-Nano-8B-v1}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔀 Lab 3: KV-Aware Routing"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Dynamo version:   $RELEASE_VERSION"
echo "  Namespace:        $NAMESPACE"
echo "  Model:            $MODEL"
echo "  Model API:        http://$NODE_IP:30100"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
TOTAL=$(kubectl get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}')
echo "=== Pods holding a GPU (of $TOTAL on this node) ==="
kubectl get pods -A --field-selector=status.phase=Running \
    -o jsonpath='{range .items[*]}{.metadata.namespace}/{.metadata.name}{"\t"}{.spec.containers[*].resources.limits.nvidia\.com/gpu}{"\n"}{end}' \
    | awk -F'\t' '$2 != "" {print "  " $1 "  (" $2 " GPU)"; used += $2} END {print ""; print "GPUs in use: " used + 0}'
```

### Step 2: Remove the Lab 1 Deployment

Deleting the `DynamoGraphDeployment` is enough: the operator deletes everything it created for it (pods, services, discovery records). The Dynamo platform and the `vllm-frontend-nodeport` service stay; you'll point that service at the new deployment.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}

if kubectl get dgd vllm-disagg -n $NAMESPACE &>/dev/null; then
    kubectl delete dgd vllm-disagg -n $NAMESPACE
    echo "Waiting for its pods to stop (this releases the GPUs)..."
    kubectl wait --for=delete pod -l nvidia.com/dynamo-graph-deployment-name=vllm-disagg -n $NAMESPACE --timeout=180s 2>/dev/null || true
else
    echo "vllm-disagg is not running (already deleted)"
fi

echo ""
kubectl get pods -n $NAMESPACE
echo ""
if kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-graph-deployment-name=vllm-disagg --no-headers 2>/dev/null | grep -q .; then
    echo "⚠️  Some vllm-disagg pods are still stopping. Run this cell again in 30 seconds."
else
    echo "✅ Both GPUs are free"
fi
```

---

## Section 2: Deploy Two Workers Behind the KV Router

### Objectives
- Write a `DynamoGraphDeployment` with two aggregated workers and a KV-aware frontend
- Point port 30100 at it, and check that the router receives the workers' KV events

### Step 1: Write the Manifest

Compare this manifest with Lab 1's `vllm-disagg.yaml`:

| Field | Meaning |
|-------|---------|
| `type: worker` | An **aggregated** worker: it handles both prefill and decode for its requests (in Lab 1 the types were `prefill` and `decode`) |
| `replicas: 2` | Two identical workers, one GPU each. The operator creates one Kubernetes Deployment with 2 pods |
| `DYN_ROUTER_MODE: kv` | Makes the frontend's router KV-aware. Other modes include `round-robin` (the default), `random` and `least-loaded` |
| `--kv-events-config` | Tells vLLM to publish an event for every KV block it stores or removes (`enable_kv_cache_events`). The events go to a ZMQ socket inside the pod (`publisher: zmq`, port 20080), where the Dynamo worker process picks them up and forwards them to the router |

The workers keep vLLM's default 16-bit KV cache (no `--kv-cache-dtype fp8`). Aggregated workers never send their KV cache to another pod, and that transfer was the main reason for FP8 in Lab 1.

The router mode comes from the variable `ROUTER_MODE` (default `kv`), so you can generate the same manifest with a different mode later.

```bash
export RELEASE_VERSION=${RELEASE_VERSION:-1.7.1}
export CACHE_PATH=${CACHE_PATH:-/data/huggingface-cache}
export MODEL=${MODEL:-nvidia/Llama-3.1-Nemotron-Nano-8B-v1}
export ROUTER_MODE=${ROUTER_MODE:-kv}
mkdir -p artifacts

cat > artifacts/vllm-agg-router.yaml <<EOF
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: vllm-agg-router
spec:
  components:
  # ── Frontend: HTTP API + router. DYN_ROUTER_MODE selects how workers are chosen ──
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:${RELEASE_VERSION}
          env:
          - name: DYN_ROUTER_MODE
            value: ${ROUTER_MODE}

  # ── Two identical workers, each doing prefill AND decode on its own GPU ─────────
  - name: worker
    type: worker
    replicas: 2
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:${RELEASE_VERSION}
          workingDir: /workspace/examples/backends/vllm
          command: ["python3", "-m", "dynamo.vllm"]
          args:
          - --model
          - ${MODEL}
          - --kv-events-config
          - '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:20080","enable_kv_cache_events":true}'
          env:
          - name: HF_HOME
            value: ${CACHE_PATH}
          resources:
            limits:
              nvidia.com/gpu: "1"
          volumeMounts:
          - name: hf-cache
            mountPath: ${CACHE_PATH}
        volumes:
        - name: hf-cache
          hostPath:
            path: ${CACHE_PATH}
            type: DirectoryOrCreate
EOF

echo "✅ Wrote artifacts/vllm-agg-router.yaml (router mode: ${ROUTER_MODE})"
```

### Step 2: Deploy and Wait

The workers load the model from the shared cache you filled in Lab 1, so this takes 1-2 minutes.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}

kubectl apply -f artifacts/vllm-agg-router.yaml -n $NAMESPACE
echo ""

START=$(date +%s)
for i in $(seq 1 60); do
    READY=$(kubectl get dgd vllm-agg-router -n $NAMESPACE -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}' 2>/dev/null)
    ELAPSED=$(( $(date +%s) - START ))
    if [ "$READY" = "True" ]; then
        echo "✅ vllm-agg-router is Ready after ${ELAPSED}s"
        break
    fi
    echo "[${ELAPSED}s] waiting... (READY 0/1 means the model is still loading)"
    kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router --no-headers 2>/dev/null | awk '{printf "    %-58s %-6s %s\n", $1, $2, $3}'
    sleep 15
done

echo ""
kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router -L nvidia.com/dynamo-component-type
if [ "$READY" != "True" ]; then
    echo ""
    echo "⚠️  Not ready after 15 minutes. If pods are Pending, check that Section 1 freed both GPUs."
fi
```

### Step 3: Point Port 30100 at the New Deployment

The NodePort service from Lab 1 still selects pods of `vllm-disagg`, which no longer exist. Applying the same service with a new selector moves port 30100 to the new frontend, so the AIPerf script keeps working unchanged.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

cat > artifacts/frontend-nodeport-lab3.yaml <<EOF
apiVersion: v1
kind: Service
metadata:
  name: vllm-frontend-nodeport
spec:
  type: NodePort
  selector:
    nvidia.com/dynamo-component-type: frontend
    nvidia.com/dynamo-graph-deployment-name: vllm-agg-router    # was vllm-disagg in Lab 1
  ports:
  - name: http
    port: 8000
    targetPort: 8000
    nodePort: 30100
EOF
kubectl apply -f artifacts/frontend-nodeport-lab3.yaml -n $NAMESPACE

for i in $(seq 1 30); do
    curl -sf -m 5 http://$NODE_IP:30100/v1/models | grep -q Nemotron && break
    sleep 2
done
echo ""
curl -s http://$NODE_IP:30100/v1/models | python3 -m json.tool
```

### Step 4: Check That the Router Is Connected to the Workers

Two sets of log lines show the event pipeline being set up:
- **Worker**: vLLM is configured to publish KV events over ZMQ (`kv_events_config`), and the worker starts its publisher.
- **Frontend**: the router discovers the workers through Kubernetes (EndpointSlices and `DynamoWorkerMetadata` objects) and sets up the ZMQ event plane. There is no NATS anywhere.

You may also see two warnings in the frontend log that are safe to ignore here: one about CPU affinity spanning NUMA nodes (it matters for very high request rates), and one announcing that Dynamo 1.8 will change the default KV cost function.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
WORKER=$(kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router,nvidia.com/dynamo-component-type=worker -o jsonpath='{.items[0].metadata.name}')
FRONTEND=$(kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router,nvidia.com/dynamo-component-type=frontend -o jsonpath='{.items[0].metadata.name}')

clean() { sed 's/\x1b\[[0-9;]*m//g' | sed -E 's/^[0-9-]+T([0-9:]+)\.[0-9]+Z +[A-Z]+ +/\1  /' | cut -c1-160; }

echo "━━ Worker: $WORKER ━━"
kubectl logs $WORKER -n $NAMESPACE -c main | clean | grep -E 'update_engine_config_with_dynamo: Using kv_events_config|Starting ZMQ publisher|ZMQ PUB bound'
echo ""
echo "━━ Frontend: $FRONTEND ━━"
kubectl logs $FRONTEND -n $NAMESPACE -c main | clean | grep -E 'Initializing Kubernetes discovery|Daemon watching|initial sync|event-plane ZMQ|HTTP server listening'
```

---

## Section 3: Prefix Caching on One Worker

### Objectives
- Set up the Python helpers used in the rest of the lab
- See prefix caching save work on a single worker

### Step 1: Helper Functions

This cell defines the tools for the experiments:
- `make_document(name, run_id)` builds a "handbook" of about 2,400 tokens. Each run gets a new `run_id`, written at the very start of the document, so documents are new every run (the workers' caches remember earlier runs for a long time).
- `ask(document, question)` sends the document as the system message and a question as the user message, with `max_tokens: 1`. A one-token answer means the time measured is essentially the time to process the prompt (the TTFT), which is what caching speeds up.
- `which_worker(...)` tells which worker served a request by reading each worker's request counter (`dynamo_component_requests_total`, from Lab 2) before and after.
- `run_experiment()` asks 4 questions about each of 3 documents and prints one line per request.

> 💡 If you restart the kernel, run this cell again before the other Python cells.

```python
import json
import re
import subprocess
import time
import urllib.request
import uuid

NAMESPACE = "dynamo"
DEPLOYMENT = "vllm-agg-router"
MODEL = "nvidia/Llama-3.1-Nemotron-Nano-8B-v1"


def kubectl_json(*args):
    out = subprocess.run(["kubectl", *args, "-o", "json"], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


node = kubectl_json("get", "nodes")["items"][0]
NODE_IP = next(a["address"] for a in node["status"]["addresses"] if a["type"] == "InternalIP")
API = f"http://{NODE_IP}:30100/v1/chat/completions"


def pods(component_type):
    """(name, IP) of the running pods of one component type, sorted by name."""
    items = kubectl_json("get", "pods", "-n", NAMESPACE, "-l",
                         f"nvidia.com/dynamo-graph-deployment-name={DEPLOYMENT},nvidia.com/dynamo-component-type={component_type}")["items"]
    return sorted((p["metadata"]["name"], p["status"]["podIP"]) for p in items
                  if p["status"].get("phase") == "Running" and p["status"].get("podIP")
                  and not p["metadata"].get("deletionTimestamp"))


def metrics_text(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.read().decode()


def metric_sum(text, name, *must_contain):
    """Sum of all series of a metric whose line contains every string in must_contain."""
    total = 0.0
    for line in text.splitlines():
        if line.startswith(name + "{") and all(s in line for s in must_contain):
            total += float(line.rsplit(" ", 1)[1])
    return total


def requests_served(pod_ip):
    return metric_sum(metrics_text(f"http://{pod_ip}:9090/metrics"), "dynamo_component_requests_total", 'dynamo_endpoint="generate"')


def which_worker(workers, before):
    """Compare the workers' request counters with `before` to find who served the last request."""
    for _ in range(10):
        for i, (name, ip) in enumerate(workers):
            if requests_served(ip) > before[name]:
                return f"worker-{i + 1}"
        time.sleep(0.1)
    return "?"


def ask(document, question):
    """Send one request; return (prompt tokens, cached tokens, milliseconds)."""
    body = {"model": MODEL, "max_tokens": 1, "temperature": 0,
            "messages": [{"role": "system", "content": document}, {"role": "user", "content": question}]}
    request = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        answer = json.load(response)
    elapsed_ms = (time.perf_counter() - start) * 1000
    usage = answer.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return usage.get("prompt_tokens", 0), cached, elapsed_ms


TOPICS = {"A": "warehouse robots", "B": "solar farm maintenance", "C": "hospital night shifts"}
QUESTIONS = ["Which team signs off rule 3?", "What check does rule 10 need?",
             "Summarize rule 42.", "How many rules are there?"]


def make_document(name, run_id):
    topic = TOPICS[name]
    lines = [f"Handbook {name}-{run_id}: operating rules for {topic}."]
    lines += [f"Rule {i}: for {topic}, procedure {i} needs check {i * 7 % 13} and sign-off by team {i % 5}."
              for i in range(1, 101)]
    return "\n".join(lines)


def run_experiment():
    run_id = uuid.uuid4().hex[:8]                     # new documents every run
    documents = {name: make_document(name, run_id) for name in TOPICS}
    workers = pods("worker")
    print("Workers: " + ", ".join(f"worker-{i + 1} = {name}" for i, (name, _) in enumerate(workers)))
    print()
    print(f"{'#':>2}  {'doc':<4}{'question':<32}{'served by':<11}{'prompt':>7}{'cached':>8}{'time':>9}")
    results = []
    for question in QUESTIONS:
        for name in TOPICS:                           # interleave the documents: A, B, C, A, B, C, ...
            before = {w: requests_served(ip) for w, ip in workers}
            prompt, cached, ms = ask(documents[name], question)
            served = which_worker(workers, before)
            hit = cached >= prompt / 2
            results.append((served, ms, hit))
            print(f"{len(results):>2}  {name:<4}{question:<32}{served:<11}{prompt:>7}{cached:>8}{ms:>7.0f}ms  "
                  + ("✅ cache hit" if hit else "❌ miss"))
    misses = [ms for _, ms, hit in results if not hit]
    hits = [ms for _, ms, hit in results if hit]
    print()
    print(f"Misses: {len(misses)} of {len(results)} requests had to process their whole document")
    if hits and misses:
        print(f"Average time: miss {sum(misses) / len(misses):.0f} ms, hit {sum(hits) / len(hits):.0f} ms")


print(f"✅ Helpers ready. Workers: {[name for name, _ in pods('worker')]}")
```

### Step 2: The Same Document Twice

Ask two different questions about the same new document. The first request computes the whole prompt. The second one starts with the same ~2,400 tokens, so the worker that served the first request can reuse almost all of them: look at `cached` and at the time.

`cached` is always a multiple of 16 (whole blocks), and stops at the last full block before the prompt differs (the question).

```python
document = make_document("A", uuid.uuid4().hex[:8])
workers = pods("worker")
for question in ["What check does rule 5 need?", "Which team signs off rule 8?"]:
    before = {w: requests_served(ip) for w, ip in workers}
    prompt, cached, ms = ask(document, question)
    print(f"{question:<32} served by {which_worker(workers, before)}:  prompt {prompt} tokens, "
          f"cached {cached} ({100 * cached / prompt:.0f}%), {ms:.0f} ms")
```

---

## Section 4: KV-Aware Routing in Action

### Objectives
- Run a controlled experiment: 3 documents × 4 questions, interleaved
- Read the router's decisions and costs from its logs
- See the KV events that keep the router's index up to date

### Step 1: The Experiment (KV Mode)

The experiment sends 12 requests in this order: question 1 about documents A, B and C, then question 2 about A, B and C, and so on. All documents are new, so the first question about each one has to be a miss. What matters is what happens to the **follow-up questions**.

**What to expect**
- **3 misses out of 12**: only the first question about each document. Every follow-up goes to the worker that already has the document cached.
- The first question about a new document can go to either worker: no worker has it cached and both are idle, so their costs are equal. Several documents may well end up on the same worker; that's fine.
- Hits take a fraction of the time of misses.

```python
run_experiment()
```

### Step 2: The Router's View

For each request, the frontend logs the worker it selected and the cost (`logit`), and when the request completes, how many of the prompt's blocks that worker already had (`overlap_blocks`). This cell pairs those two log lines per request and shows the last 12.

The router logs worker IDs as decimal numbers, while each worker labels its metrics with the same ID in hexadecimal; the cell uses that to show pod names.

**How to read the costs** (one block = 16 tokens; a document prompt is about 150 blocks):
- **Miss**: nothing cached, so the prefill part is the whole prompt (~150 blocks) and the decode part is the blocks this request will hold (~150). Cost ≈ 300.
- **Hit**: all but the last few blocks are cached (`cached blocks` ≈ 145-151), so the prefill part drops to a few blocks. Cost ≈ 150 + 2 ≈ 152. The cheaper worker wins.

```python
def router_decisions(last=12):
    frontend = pods("frontend")[0][0]
    logs = subprocess.run(["kubectl", "logs", frontend, "-n", NAMESPACE, "-c", "main", "--since=10m"],
                          capture_output=True, text=True).stdout
    logs = re.sub(r"\x1b\[[0-9;]*m", "", logs)

    pod_by_id = {}                                    # worker ID (decimal) -> pod name
    for name, ip in pods("worker"):
        match = re.search(r'worker_id="([0-9a-f]+)"', metrics_text(f"http://{ip}:9090/metrics"))
        if match:
            pod_by_id[int(match.group(1), 16)] = name

    uuid_pattern = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    selected, rows = {}, []
    for line in logs.splitlines():
        request_ids = set(re.findall(uuid_pattern, line))
        if "Selected worker" in line:
            worker_id = int(re.search(r"worker_id=(\d+)", line).group(1))
            cost = float(re.search(r"logit=([\d.]+)", line).group(1))
            for request_id in request_ids:
                selected[request_id] = (line[11:23], worker_id, cost)
        elif "route request completed" in line and "overlap_blocks=" in line:
            overlap = int(re.search(r"overlap_blocks=(\d+)", line).group(1))
            decision = next((selected[r] for r in request_ids if r in selected), None)
            if decision:
                clock, worker_id, cost = decision
                rows.append((clock, pod_by_id.get(worker_id, str(worker_id)), cost, overlap))

    if not rows:
        print("No routing decisions found. Is the frontend in KV mode? (round-robin doesn't log costs)")
    print(f"{'time (UTC)':<14}{'chosen worker pod':<52}{'cost':>8}{'cached blocks':>15}")
    for clock, pod, cost, overlap in rows[-last:]:
        print(f"{clock:<14}{pod:<52}{cost:>8.1f}{overlap:>15}")


router_decisions()
```

### Step 3: Under the Hood: KV Events

The router's index is only as good as the events it receives. Both ends publish counters:
- On each **worker**: `dynamo_component_kv_publisher_zmq_events_total`, the KV events its publisher accepted from vLLM (`stored` when blocks are added to the cache, `removed` when they are evicted).
- On the **frontend**: `dynamo_component_kv_cache_events_applied`, the events the router applied to its index (`status="ok"` if they were valid), and `dynamo_component_router_kv_hit_rate`, a histogram of the predicted cache hit rate of each routing decision.

Removed events stay at zero here: each worker's cache holds about 200,000 tokens, and these experiments have used only a few thousand, so nothing needs to be evicted yet.

```python
for i, (name, ip) in enumerate(pods("worker")):
    text = metrics_text(f"http://{ip}:9090/metrics")
    stored = metric_sum(text, "dynamo_component_kv_publisher_zmq_events_total", 'event_type="stored"', 'stage="accepted"')
    removed = metric_sum(text, "dynamo_component_kv_publisher_zmq_events_total", 'event_type="removed"', 'stage="accepted"')
    print(f"worker-{i + 1} ({name}): published {stored:.0f} 'stored' and {removed:.0f} 'removed' events")

frontend_text = metrics_text(f"http://{NODE_IP}:30100/metrics")
applied = metric_sum(frontend_text, "dynamo_component_kv_cache_events_applied", 'status="ok"')
hit_rate_sum = metric_sum(frontend_text, "dynamo_component_router_kv_hit_rate_sum")
hit_rate_count = metric_sum(frontend_text, "dynamo_component_router_kv_hit_rate_count")
print(f"\nrouter: applied {applied:.0f} events to its index")
if hit_rate_count:
    print(f"router: {hit_rate_count:.0f} routing decisions, average predicted cache hit rate "
          f"{100 * hit_rate_sum / hit_rate_count:.0f}%")
```

---

## Section 5: Compare with Round-Robin

### Objectives
- Switch the same deployment to round-robin routing
- Repeat the experiment and compare
- Switch back to KV routing

### Step 1: Switch the Frontend to Round-Robin

The only change is the frontend's `DYN_ROUTER_MODE`. Generating a copy of the manifest with `sed` and showing the `diff` makes the change explicit, which is how you would review it in Git.

When you apply it, the operator replaces **only the frontend pod** (about 15 seconds). The workers keep running, and so do their caches: notice that the workers' `AGE` doesn't change.

The cell waits until the old frontend pod is completely gone, not just until the new one is ready. A pod that is shutting down stops accepting connections, but for a few seconds Kubernetes can still route a new request to it, and that request fails with `Connection refused`. (Production frontends avoid this with a short delay before shutdown, a *preStop hook*.)

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

sed 's/value: kv$/value: round-robin/' artifacts/vllm-agg-router.yaml > artifacts/vllm-agg-router-roundrobin.yaml
echo "=== The only difference between the two manifests ==="
diff artifacts/vllm-agg-router.yaml artifacts/vllm-agg-router-roundrobin.yaml
echo ""

OLD_FRONTEND=$(kubectl get pods -n $NAMESPACE -o name \
    -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router,nvidia.com/dynamo-component-type=frontend)
kubectl apply -f artifacts/vllm-agg-router-roundrobin.yaml -n $NAMESPACE
sleep 5                                    # give the operator a moment to update the frontend's Deployment
kubectl rollout status deployment/vllm-agg-router-frontend -n $NAMESPACE --timeout=180s
kubectl wait --for=delete $OLD_FRONTEND -n $NAMESPACE --timeout=120s   # until the old frontend is gone
for i in $(seq 1 30); do                   # wait until the new frontend has found the workers
    curl -sf -m 5 http://$NODE_IP:30100/v1/models | grep -q Nemotron && break
    sleep 2
done

echo ""
kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router -L nvidia.com/dynamo-component-type
MODE=$(kubectl get deployment vllm-agg-router-frontend -n $NAMESPACE -o jsonpath='{.spec.template.spec.containers[?(@.name=="main")].env[?(@.name=="DYN_ROUTER_MODE")].value}')
echo ""
echo "✅ Frontend router mode: $MODE"
```

### Step 2: Run the Same Experiment

Before you run it, predict how many misses you'll get. Round-robin alternates between the workers: request 1 to one worker, request 2 to the other, and so on. Follow documents A, B and C through the table.

```python
run_experiment()
```

**What happened?** With round-robin, the second question about each document went to the *other* worker, which had never seen it: 6 misses instead of 3. After that, both workers had every document, so questions 3 and 4 hit by luck. In this tiny experiment that's 3 extra recomputations. With more workers and more documents it gets worse: with 8 workers, a document could be recomputed up to 8 times, and every worker's memory would fill up with the same copies.

### Step 3: Switch Back to KV Routing

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

OLD_FRONTEND=$(kubectl get pods -n $NAMESPACE -o name \
    -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router,nvidia.com/dynamo-component-type=frontend)
kubectl apply -f artifacts/vllm-agg-router.yaml -n $NAMESPACE
sleep 5
kubectl rollout status deployment/vllm-agg-router-frontend -n $NAMESPACE --timeout=180s
kubectl wait --for=delete $OLD_FRONTEND -n $NAMESPACE --timeout=120s
for i in $(seq 1 30); do
    curl -sf -m 5 http://$NODE_IP:30100/v1/models | grep -q Nemotron && break
    sleep 2
done
MODE=$(kubectl get deployment vllm-agg-router-frontend -n $NAMESPACE -o jsonpath='{.spec.template.spec.containers[?(@.name=="main")].env[?(@.name=="DYN_ROUTER_MODE")].value}')
echo "✅ Frontend router mode: $MODE"
```

---

## Section 6: KV Routing Under Load

### Objectives
- Watch the router in Grafana during a document Q&A load test
- Understand why the benefit under load depends on the workload

### Step 1: Run the Shared-Prefix Benchmark

AIPerf's `prefix` mode simulates document Q&A: it creates 199 different "documents" of 2,000 tokens, and every request is one randomly chosen document plus a new 100-token question. 800 requests, 8 at a time, take about 5 minutes.

In a JupyterLab terminal:

```
cd ~/dynamo-grove-brev && resources/run-benchmark.sh prefix
```

While it runs, open the **Dynamo Dashboard** in Grafana (Lab 2) and look at:
- **Frontend → Cached Tokens**: tokens per request that came from the cache. With 2,000-token documents, a hit shows up as roughly 2,000.
- **KV Routing → KV Hit Rate Distribution**: the router's predicted hit rate for each decision.
- **KV Routing → Per-Worker Active Requests (Total)** and **Per-Worker Active Decode Blocks**: how evenly the router spreads the load over the two workers.
- **Workers → Worker Request Breakdown Per Worker**: both workers should handle a similar number of requests.

### Step 2 (Optional): Repeat the Benchmark with Round-Robin

1. Run Section 5, Step 1 (switch to round-robin).
2. In the terminal: `resources/run-benchmark.sh prefix` (every run uses new documents, so the first run's cache doesn't help the second).
3. Run Section 5, Step 3 (switch back to KV routing).

### Step 3: Compare the Benchmark Runs

This is the comparison cell from Lab 1. It now also shows your Lab 3 runs, labeled with their deployment and router mode. If you'd like an aggregated-versus-disaggregated comparison too, run `resources/run-benchmark.sh baseline` and `high` against this deployment first.

```python
import glob
import os

latest = {}
pattern = os.path.expanduser("~/dynamo-grove-brev/artifacts/benchmarks/*/profile_export_aiperf.json")
for summary_file in sorted(glob.glob(pattern)):
    run_dir = os.path.dirname(summary_file)
    info_file = os.path.join(run_dir, "run-info.json")
    info = json.load(open(info_file)) if os.path.exists(info_file) else {}
    mode = info.get("mode", os.path.basename(run_dir).split("-")[0])
    key = (info.get("deployment", "?"), info.get("router_mode", "?"), mode)
    latest[key] = (info.get("started", ""), json.load(open(summary_file)))

if not latest:
    print("No benchmark results yet: run resources/run-benchmark.sh in a terminal first.")
else:
    print(f"{'deployment':<17}{'router':<13}{'run':<10}{'TTFT avg':>10}{'TTFT p90':>10}{'ITL avg':>9}"
          f"{'latency avg':>13}{'output tok/s':>14}{'req/s':>7}")
    for (deployment, router, mode), (started, r) in sorted(latest.items(), key=lambda item: item[1][0]):
        print(f"{deployment:<17}{router:<13}{mode:<10}"
              f"{r['time_to_first_token']['avg']:>8.1f}ms{r['time_to_first_token']['p90']:>8.1f}ms"
              f"{r['inter_token_latency']['avg']:>7.2f}ms{r['request_latency']['avg']:>11.0f}ms"
              f"{r['output_token_throughput']['avg']:>14.0f}{r['request_throughput']['avg']:>7.2f}")
```

### Why the Difference Is Small Under Load Here

When we tested this lab, the `prefix` benchmark gave almost the same average TTFT with both routers: 177-188 ms with KV routing and 179-189 ms with round-robin, over two runs each. KV routing served 37-40% of all prompt tokens from cache, and round-robin 35%. Why so close, when the experiment in Section 4 showed twice as many misses with round-robin, and a miss took about 6 times as long as a hit?

1. **The router balances load on purpose.** With 8 requests in flight, the workers are rarely equally busy. One extra running request on the cache-hot worker adds about 130 blocks to its decode cost (a 2,100-token request), which outweighs the ~125-block saving of the cache hit. The router then picks the colder worker. That is the cost formula working as designed: it trades some cache hits for balanced load and steadier inter-token latency. In our test, the two workers served 2,012 and 2,014 requests.
2. **Only two workers.** Round-robin picks the worker that has the document cached half of the time just by chance. With 8 workers it would be 1 time in 8.
3. **The documents don't fit in the cache.** Each worker can cache about 200,000 tokens. The benchmark's 199 documents add up to about 400,000 tokens, plus every request's question and answer. Even if the router kept each document on only one worker, both caches would overflow, so with either router the workers keep evicting documents before their next question arrives. And with 800 requests, each document is asked about only 4 times on average: about a quarter of all requests are first questions, which always miss.
4. **What's left is smaller than the noise.** Under load, a hit took about 60 ms and a miss about 230 ms (the benchmark's minimum and median TTFT). A few extra percent of cached tokens therefore saves less than 10 ms on average, less than the difference between two runs with the same router (177 and 188 ms).

KV-aware routing pays off most with many workers, long shared prefixes (system prompts, documents, multi-turn chat, agents) and large models, whose misses are expensive: a 70-billion-parameter model needs about 9 times as much computation as this 8-billion-parameter one for the same miss. It also helps most when the shared prefixes fit in the workers' combined cache but not in each worker's own: then KV routing can keep each prefix on one worker, while round-robin makes every worker cache every prefix. **Always A/B-test with your own traffic**, as you did here. The balance between cache reuse and load is tunable with the router's policy parameters (`overlap_score_credit`, `prefill_load_scale`, `router_temperature`); see Dynamo's [router configuration and tuning guide](https://github.com/ai-dynamo/dynamo/blob/v1.7.1/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md).

---

## Summary

### What You Learned
- ✅ Prefix caching reuses the KV cache of an identical prompt beginning, in whole 16-token blocks, and the API reports it as `cached_tokens`
- ✅ With several workers, the routing decision determines whether the cache gets used
- ✅ Workers publish KV events; the router keeps a global prefix index and picks the worker with the lowest cost (prefill blocks still to compute + decode blocks held)
- ✅ In Dynamo 1.7 this needs no NATS: events travel over the event plane, and discovery uses Kubernetes
- ✅ Changing the router mode restarts only the frontend; the workers and their caches keep running
- ✅ Controlled experiments show the mechanism; load tests show the trade-offs. Measure both

### Choosing a Serving Setup

| Setup | Good fit when | In this workshop |
|-------|---------------|------------------|
| Aggregated workers + round-robin | Prompts rarely share a prefix | Lab 3, Section 5 |
| Aggregated workers + **KV-aware router** | Many requests share long prefixes: system prompts, documents, multi-turn chats, agents | Lab 3 |
| **Disaggregated** prefill and decode workers | Long prompts, strict latency targets at scale; size the prefill and decode pools separately | Lab 1 |
| Disaggregated + KV-aware router | Both of the above: the router places prefill work where the cache is | Not covered |
| + **Planner** (autoscaling) | Traffic changes over the day; scale prefill and decode workers to meet latency targets | Not covered |

---

## Troubleshooting

| Symptom | Likely cause | What to do |
|---------|--------------|------------|
| Worker pods stuck in `Pending` | The Lab 1 pods still hold the GPUs | Run Section 1 again; `kubectl describe pod <pod> -n dynamo` shows the reason |
| `/v1/models` is empty | Workers are still loading, or the NodePort service still points at `vllm-disagg` | Wait for Ready (Section 2, Step 2); re-run Section 2, Step 3 |
| The experiment shows `?` as the worker | The request counters were not updated yet | Run the cell again |
| More misses than expected in KV mode | Other traffic was running at the same time (for example a benchmark), so the router balanced load | Run the experiment while no benchmark is running |
| `router_decisions()` finds nothing | The frontend is in round-robin mode (it doesn't log costs) or restarted more than 10 minutes ago | Switch back to KV mode (Section 5, Step 3) and run the experiment again |
| `rollout status` times out | The new frontend pod can't start | `kubectl describe pod -n dynamo -l nvidia.com/dynamo-component-type=frontend` |

---

## Appendix: Cleanup

When you're done with **all** labs:

```
# Remove the Lab 3 deployment and the NodePort service (frees both GPUs)
kubectl delete dgd vllm-agg-router -n dynamo
kubectl delete svc vllm-frontend-nodeport -n dynamo

# Remove the Dynamo platform and the namespace
helm uninstall dynamo-platform -n dynamo
kubectl delete namespace dynamo
```

**Congratulations, you've completed the workshop!** 🎉 You deployed disaggregated serving, monitored it with Prometheus and Grafana, and compared routing strategies with KV-aware routing.
