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
- 🎓 Why a model with sliding-window attention needs one extra vLLM setting to make prefix caching reliable
- 🎓 Why several workers behind a simple load balancer waste their caches
- 🎓 How Dynamo's router learns each worker's cache contents (**KV events**) and scores workers (**cost = prefill work + decode load**)
- 🎓 How to compare routing strategies with a controlled experiment, and why results under load can differ
- 🎓 What the router can't see in a request with a picture, and how **session affinity** keeps follow-up questions about one picture on one worker
- 🎓 When to choose aggregated workers, KV-aware routing or disaggregation

**Duration**: ~75 minutes

**Prerequisites**: Labs 1 and 2. This lab **replaces** the Lab 1 deployment, because it needs both GPUs.

---

## Background: Five Ideas You Need for This Lab

**1. Blocks and prefix caching.** vLLM stores the KV cache in **blocks** of consecutive tokens (for Bolt, 16 tokens in the full-attention layers and 32 in the sliding-window layers, as you saw in Lab 1, Section 5). Each block is identified by a hash of its own tokens *and of all the tokens before it*. So two prompts share cached blocks only for an identical **prefix** (beginning): the same system prompt, the same document, the same earlier turns of a conversation. When a new prompt starts with blocks that are still in GPU memory, vLLM reuses them instead of recomputing them. This is **prefix caching**, and it is on by default. The API reports it in `usage.prompt_tokens_details.cached_tokens`. With Bolt, a hit always covers whole 32-token blocks, because it has to cover whole blocks in both kinds of layers.

```
prompt 1:   [ document A .................................... ][ question 1 ]
prompt 2:   [ document A .................................... ][ question 2 ]
             └───── same tokens → same block hashes → reused ──┘└─ computed ─┘
```

**2. Prefix caching with a sliding window.** 28 of Bolt's 35 layers use **sliding-window attention**: they only look at the most recent 512 tokens, so vLLM frees their older KV blocks while a request runs. That saves a lot of memory, but it complicates prefix caching. Take a 2,000-token document followed by question 1. To answer question 2 about the same document without recomputing it, the full-attention layers need all of the document's KV blocks (they are still there), and the sliding-window layers need the KV of the **512 tokens just before question 2**. Those blocks were freed while question 1 was processed, unless vLLM kept them.

vLLM does keep some of them, as **checkpoints**: the sliding-window blocks needed to resume a prompt at one particular position. The vLLM setting `--prefix-cache-retention-interval` decides how many checkpoints it keeps:
- `0` (the default) keeps only a few, at positions vLLM already knows matter, for example where two earlier prompts started to differ. When we tested Bolt with the default, the *first* follow-up question about a long document often missed the cache, and only the later ones hit.
- `512` also keeps a checkpoint every 512 tokens. Because the window is exactly 512 tokens long, that keeps all of the sliding-window blocks, and the first follow-up question hits too.

This lab uses `512`. The price is memory: cached prompts now keep their sliding-window blocks as well, until the cache needs the space for something else.

**3. Several workers, several separate caches.** To serve more users, you run several identical workers. This is **data parallelism**: each worker has a full copy of the model on its own GPU, and its own KV cache. A simple load balancer such as round-robin doesn't know what each cache holds. With 2 workers, a follow-up question about document A lands on a worker that has never seen A about half of the time. With 8 workers that happens 7 times out of 8. Every such **miss** recomputes the whole document, and the same document ends up cached on several workers, which wastes GPU memory.

**4. The KV-aware router.** Dynamo's router keeps track of what each worker has cached:
- Whenever a worker's vLLM engine stores or removes a KV block, the worker publishes a **KV event** ("worker 2 stored blocks with hashes h1, h2, h3...").
- The router, which runs inside the frontend, applies these events to a **global index**: a prefix tree of block hashes that answers "how many leading blocks of this prompt does each worker already have?"
- For every request it computes a **cost** for each worker and picks the cheapest:

```
cost  =  prefill blocks                                 +  decode blocks
         prompt blocks this worker would still have         KV blocks this worker would be holding
         to compute (prompt minus its cached prefix),       for running requests, including this
         plus prefill work already queued on it             one (a measure of how busy it is)
```

A cache hit makes the prefill part small; a busy worker makes the decode part large. So the router is a **cost optimizer**, not a "sticky" rule: it balances cache reuse against load. The router counts everything in blocks of 16 tokens, the block size of Bolt's full-attention layers.

The router can only be as right as its picture of the caches. If a worker claims blocks that it can't actually reuse (without the retention setting from idea 2, for example), the router sends a follow-up question to that worker and the worker recomputes the document anyway.

**5. No NATS in Dynamo 1.x.** Earlier Dynamo releases carried KV events over a NATS message bus, which you had to install. In Dynamo 1.7 each worker forwards its engine's events over Dynamo's **event plane** (direct ZMQ connections to the routers), and the router finds the workers through Kubernetes. There is nothing extra to install.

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
export MODEL=${MODEL:-nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16}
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
| `--prefix-cache-retention-interval 512` | Keeps the sliding-window blocks of cached prompts, so the first follow-up question about a document hits the cache (Background, idea 2) |
| `--enable-multimodal`, `--dyn-reasoning-parser gemma4` | The same as in Lab 1: accept pictures, and separate the model's "thinking" from its answer |

The router mode comes from the variable `ROUTER_MODE` (default `kv`), so you can generate the same manifest with a different mode later.

```bash
export RELEASE_VERSION=${RELEASE_VERSION:-1.7.1}
export CACHE_PATH=${CACHE_PATH:-/data/huggingface-cache}
export MODEL=${MODEL:-nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16}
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
          - --prefix-cache-retention-interval   # keep sliding-window blocks for prefix caching
          - "512"
          - --enable-multimodal                 # accept pictures in requests
          - --dyn-reasoning-parser              # separate "thinking" from the answer
          - gemma4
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

for i in $(seq 1 30); do                   # wait until the new frontend answers on port 30100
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
- `make_document(name, run_id)` builds a "handbook" of about 2,800 tokens. Each run gets a new `run_id`, written at the very start of the document, so documents are new every run (the workers' caches remember earlier runs for a long time).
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
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"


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
        median = lambda times: sorted(times)[len(times) // 2]
        print(f"Typical time (median): miss {median(misses):.0f} ms, hit {median(hits):.0f} ms")


print(f"✅ Helpers ready. Workers: {[name for name, _ in pods('worker')]}")
```

### Step 2: The Same Document Twice

Ask two different questions about the same new document. The first request computes the whole prompt. The second one starts with the same ~2,700 tokens (everything but the question), so the worker that served the first request can reuse almost all of them: look at `cached` and at the time.

`cached` is always a multiple of 32 (whole blocks, see Background, idea 1), and stops at the last full block before the prompt differs (the question).

> 🎓 **Without the retention setting**: when we tested Bolt with vLLM's default (`--prefix-cache-retention-interval 0`), the second question about a 5,000-token document came back with `cached 0`, even though the same worker had just processed the same document: the sliding-window blocks it needed had already been freed. The third and later questions hit, because by then vLLM had kept a checkpoint where the prompts diverge. The router, meanwhile, predicted a hit every time.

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
- Hits take a fraction of the time of misses: in our runs about 22 ms instead of about 95 ms.
- The very first long request on a worker can take a second or more: vLLM compiles some GPU kernels the first time it sees a new prompt size (Lab 1, Troubleshooting). That's why the cell reports the **median** time, which one slow request can't distort.

```python
run_experiment()
```

### Step 2: The Router's View

For each request, the frontend logs the worker it selected and the cost (`logit`), and when the request completes, how many of the prompt's blocks that worker already had (`overlap_blocks`). This cell pairs those two log lines per request and shows the last 12.

The router logs worker IDs as decimal numbers, while each worker labels its metrics with the same ID in hexadecimal; the cell uses that to show pod names.

**How to read the costs** (one router block = 16 tokens; a document prompt of ~2,800 tokens is about 175 blocks):
- **Miss**: nothing cached, so the prefill part is the whole prompt (~175 blocks) and the decode part is the blocks this request will hold (~175). Cost ≈ 350.
- **Hit**: all but the last block or two are cached (`cached blocks` ≈ 170-177), so the prefill part drops to a block or two. Cost ≈ 175 + 2 ≈ 177. The cheaper worker wins.

Notice that the router's `cached blocks` (16-token blocks) can be one or two blocks more than the worker's `cached` tokens divided by 16. The worker's hits come in 32-token steps (Background, idea 1), so it may recompute up to 31 tokens that the router counted as cached. In our run, for example, the router counted 177 cached blocks (2,832 tokens) for document B, and the worker reported `cached` 2,816 (88 blocks of 32 tokens).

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

Removed events stay at zero here: each worker's cache holds almost 5 million tokens, so nothing needs to be evicted. Notice also how few events there are compared with blocks: one event can carry many blocks.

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

When you apply it, the operator replaces **only the frontend pod** (about 15-20 seconds). The workers keep running, and so do their caches: notice that the workers' `AGE` doesn't change.

The cell waits until the **old** frontend pod has exited, not just until the new one is ready: while the old pod shuts down it refuses new connections, and for a moment Kubernetes can still send requests to it. (Production frontends avoid this with a short delay before shutdown, a *preStop hook*.)

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

sed 's/value: kv$/value: round-robin/' artifacts/vllm-agg-router.yaml > artifacts/vllm-agg-router-roundrobin.yaml
echo "=== The only difference between the two manifests ==="
diff artifacts/vllm-agg-router.yaml artifacts/vllm-agg-router-roundrobin.yaml
echo ""

kubectl apply -f artifacts/vllm-agg-router-roundrobin.yaml -n $NAMESPACE
sleep 5                                    # give the operator a moment to update the frontend's Deployment
kubectl rollout status deployment/vllm-agg-router-frontend -n $NAMESPACE --timeout=180s
for i in $(seq 1 60); do                   # wait until the old frontend pod is gone and the new one answers
    FRONTENDS=$(kubectl get pods -n $NAMESPACE --no-headers \
        -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router,nvidia.com/dynamo-component-type=frontend | wc -l)
    [ "$FRONTENDS" -eq 1 ] && curl -sf -m 5 http://$NODE_IP:30100/v1/models | grep -q Nemotron && break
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

kubectl apply -f artifacts/vllm-agg-router.yaml -n $NAMESPACE
sleep 5
kubectl rollout status deployment/vllm-agg-router-frontend -n $NAMESPACE --timeout=180s
for i in $(seq 1 60); do                   # wait until the old frontend pod is gone and the new one answers
    FRONTENDS=$(kubectl get pods -n $NAMESPACE --no-headers \
        -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router,nvidia.com/dynamo-component-type=frontend | wc -l)
    [ "$FRONTENDS" -eq 1 ] && curl -sf -m 5 http://$NODE_IP:30100/v1/models | grep -q Nemotron && break
    sleep 2
done
MODE=$(kubectl get deployment vllm-agg-router-frontend -n $NAMESPACE -o jsonpath='{.spec.template.spec.containers[?(@.name=="main")].env[?(@.name=="DYN_ROUTER_MODE")].value}')
echo "✅ Frontend router mode: $MODE"
```

---

## Section 6: Questions About Pictures

### Objectives
- Find out what the KV-aware router can see of a request with a picture
- Keep follow-up questions about the same picture on one worker with **session affinity**

### Why Pictures Are Different

In Lab 2 you measured that a picture is expensive the first time a worker sees it (the vision encoder alone took about 20 ms) and cheap when the worker has seen it recently. Prefix caching works for pictures too: a picture's KV cache is stored in blocks like any other tokens, so a follow-up question whose prompt starts with the *same* picture reuses them. A different picture can never match by accident, because vLLM computes the hashes of the blocks that hold a picture's tokens together with a hash of the picture's pixels.

So follow-up questions about a picture should go to the worker that already has it. Can the KV router arrange that? Only if it can compute the same block hashes as the workers:
- For **text**, that's easy: the frontend tokenizes the prompt itself, so it knows every token.
- A **picture** is turned into tokens inside the worker, by vLLM, which decides how many tokens it becomes (up to 280 for Bolt) and hashes its pixels. For some models, Dynamo's frontend can do the same work itself (Dynamo calls this **multimodal KV routing**), but Dynamo 1.7.1 doesn't support it for Bolt. The router sees each picture as a single placeholder token, and nothing tells one picture from another.

Let's see what that means in practice.

### Step 1: The Picture Experiment (KV Mode)

This experiment is like the one in Section 4, with pictures instead of documents: three of the sample pictures from Lab 1 (`resources/images`), three questions about each, interleaved. In each prompt the picture comes first and the question after it, so the picture is the shared prefix. As with the documents, each run starts its prompts with a new run ID, so the pictures' KV caches from earlier runs can't help.

The cell defines two more helpers, which use the ones from Section 3, Step 1:
- `ask_about_picture(run_id, picture, question, session)` sends one request with `max_tokens: 1` and returns the prompt tokens, the cached tokens and the time. If `session` is set, it adds the HTTP header `x-dynamo-session-id` (you'll need that in Step 3).
- `run_picture_experiment(use_sessions)` sends the 9 requests and prints one line per request, like `run_experiment()`.

**What to expect**
- The first question about each picture misses: no worker has seen it yet.
- The follow-up questions hit only if they happen to land on the same worker as the first question about their picture. The router sees no difference between the two workers, so it's a coin toss: expect around half of the 6 follow-ups to miss. Your count will differ from run to run.
- Misses take noticeably longer than hits: a miss runs the vision encoder and computes all ~290 prompt tokens.

```python
import base64
import os

IMAGES = os.path.expanduser("~/dynamo-brev-workshop/resources/images")
PICTURES = ["shapes", "sign", "chart"]
PICTURE_QUESTIONS = ["What colors do you see?", "How many objects are there?", "Describe the background."]


def picture_url(name):
    with open(os.path.join(IMAGES, name + ".png"), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def ask_about_picture(run_id, picture, question, session=None):
    """Send one request about a picture; return (prompt tokens, cached tokens, milliseconds)."""
    content = [{"type": "text", "text": f"Run {run_id}."},     # new every run, like the documents' run ID
               {"type": "image_url", "image_url": {"url": picture_url(picture)}},
               {"type": "text", "text": question}]
    headers = {"Content-Type": "application/json"}
    if session:
        headers["x-dynamo-session-id"] = session              # session affinity (Step 3)
    body = {"model": MODEL, "max_tokens": 1, "temperature": 0, "messages": [{"role": "user", "content": content}]}
    request = urllib.request.Request(API, data=json.dumps(body).encode(), headers=headers)
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        answer = json.load(response)
    elapsed_ms = (time.perf_counter() - start) * 1000
    usage = answer.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return usage.get("prompt_tokens", 0), cached, elapsed_ms


def run_picture_experiment(use_sessions):
    run_id = uuid.uuid4().hex[:8]
    workers = pods("worker")
    print("Workers: " + ", ".join(f"worker-{i + 1} = {name}" for i, (name, _) in enumerate(workers)))
    print()
    print(f"{'#':>2}  {'picture':<8}{'question':<30}{'session':<17}{'served by':<11}{'prompt':>7}{'cached':>8}{'time':>8}")
    first_worker, follow_up_misses, number = {}, 0, 0
    for question in PICTURE_QUESTIONS:
        for picture in PICTURES:                              # interleave the pictures, like the documents
            session = f"{picture}-{run_id}" if use_sessions else None
            before = {w: requests_served(ip) for w, ip in workers}
            prompt, cached, ms = ask_about_picture(run_id, picture, question, session)
            served = which_worker(workers, before)
            hit = cached >= prompt / 2
            number += 1
            if picture in first_worker:
                follow_up_misses += not hit
            else:
                first_worker[picture] = served
            print(f"{number:>2}  {picture:<8}{question:<30}{session or '-':<17}{served:<11}{prompt:>7}{cached:>8}{ms:>6.0f}ms  "
                  + ("✅ cache hit" if hit else "❌ miss"))
    print()
    print(f"Follow-up questions that missed the cache: {follow_up_misses} of 6")


run_picture_experiment(use_sessions=False)
```

### Step 2: What the Router Saw

The router's decisions from Section 4, Step 2 show the problem. Look at the last 9 decisions, the picture requests:
- **cached blocks** is 0 for every request, even when the worker had the picture: the router's index has no way to match a picture's blocks.
- The **cost** is tiny, a few blocks, although each prompt is about 290 tokens: to the router, each picture is a single token, so the prompt looks like 20 or 30 tokens.

The frontend also logs why it couldn't do better, and the second part of the cell counts those messages:
- When the frontend starts, it warns that Bolt *is not supported for MM-aware KV routing*. To count a picture's tokens the way the worker will, the frontend needs the model's image settings. It looks for them in a file named `preprocessor_config.json`, which Bolt doesn't have (Bolt keeps them in `processor_config.json`).
- For every picture request, it warns that the *exact MM routing info* could not be built, and routes the request without it.

```python
router_decisions(last=9)

print()
frontend = pods("frontend")[0][0]
logs = re.sub(r"\x1b\[[0-9;]*m", "", subprocess.run(["kubectl", "logs", frontend, "-n", NAMESPACE, "-c", "main"],
                                                     capture_output=True, text=True).stdout)
messages = {}
for line in logs.splitlines():
    if "mm_routing: " in line:
        text = line.split("mm_routing: ", 1)[1].replace("mm-routing: ", "")
        message = re.split(r" \(|;", text)[0]            # the message without its details in parentheses
        messages[message] = messages.get(message, 0) + 1
print("Frontend log messages about multimodal routing, since the frontend started:")
for message, count in messages.items():
    print(f"  {count:>3} × {message}")
```

### Step 3: Turn On Session Affinity

If the router can't recognize the picture, the client can help: it knows which requests belong together (the same conversation, the same picture). With **session affinity**:
1. The client adds an HTTP header with a **session ID** to every request of a conversation: `x-dynamo-session-id: <any string>`.
2. The router routes the first request of a session as usual, by cost, and remembers which worker it chose.
3. Every later request with the same session ID goes to the same worker, without a new cost calculation.
4. The router forgets the session after it has been idle for a while: the **TTL** (time to live), here 600 seconds.

It's off by default. The frontend setting `DYN_ROUTER_SESSION_AFFINITY_TTL_SECS` turns it on. As in Section 5, the change affects only the frontend: the operator replaces the frontend pod, and the workers and their caches keep running.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

# Copy the manifest, adding the setting right after DYN_ROUTER_MODE (the "a" command of sed appends lines)
sed '/value: kv$/a\          - name: DYN_ROUTER_SESSION_AFFINITY_TTL_SECS\n            value: "600"' \
    artifacts/vllm-agg-router.yaml > artifacts/vllm-agg-router-affinity.yaml
echo "=== The only difference between the two manifests ==="
diff artifacts/vllm-agg-router.yaml artifacts/vllm-agg-router-affinity.yaml
echo ""

kubectl apply -f artifacts/vllm-agg-router-affinity.yaml -n $NAMESPACE
sleep 5                                    # give the operator a moment to update the frontend's Deployment
kubectl rollout status deployment/vllm-agg-router-frontend -n $NAMESPACE --timeout=180s
for i in $(seq 1 60); do                   # wait until the old frontend pod is gone and the new one answers
    FRONTENDS=$(kubectl get pods -n $NAMESPACE --no-headers \
        -l nvidia.com/dynamo-graph-deployment-name=vllm-agg-router,nvidia.com/dynamo-component-type=frontend | wc -l)
    [ "$FRONTENDS" -eq 1 ] && curl -sf -m 5 http://$NODE_IP:30100/v1/models | grep -q Nemotron && break
    sleep 2
done

TTL=$(kubectl get deployment vllm-agg-router-frontend -n $NAMESPACE -o jsonpath='{.spec.template.spec.containers[?(@.name=="main")].env[?(@.name=="DYN_ROUTER_SESSION_AFFINITY_TTL_SECS")].value}')
echo ""
[ -n "$TTL" ] && echo "✅ Session affinity is on (TTL ${TTL}s)" || echo "❌ Session affinity is not set: check the diff above"
```

### Step 4: The Picture Experiment with Sessions

Now the same experiment, but each picture gets its own session ID (`shapes-<run>`, `sign-<run>`, `chart-<run>`), the way a chat application would give each conversation its own ID.

**What to expect**: the 3 first questions still miss, but every follow-up question goes to the same worker as the first question about its picture: **0 of 6** follow-ups miss.

```python
run_picture_experiment(use_sessions=True)
```

The three misses are probably much faster than the misses in Step 1. Each run starts its prompts with a new run ID, so the prefix cache can't help, but the pictures are the same as in Step 1. A worker that encoded a picture then still has the vision encoder's output in vLLM's cache (Lab 2, Section 3, Step 6), so it only computes the ~290 prompt tokens again.

**Session affinity versus KV-aware routing**
- **It's a rule, not a cost calculation.** In the default `hard` mode, a session stays on its worker even if that worker is much busier than the others. `DYN_ROUTER_SESSION_AFFINITY_MODE=soft` turns the binding into a preference that the router may override.
- **It needs the client's help.** The application has to send the header. Requests without it are routed exactly as before.
- **It doesn't need to understand the request.** That's why it works for pictures here. It's also useful for long conversations and agents, where the client knows that the next request continues the same conversation.

When Dynamo's multimodal KV routing supports a model, the router recognizes repeated pictures by itself and weighs them against load like any other cached blocks. Until then, session affinity is the practical way to keep a picture's follow-up questions together.

---

## Section 7: KV Routing Under Load

### Objectives
- Watch the router in Grafana during a document Q&A load test
- Understand why the benefit under load depends on the workload

### Step 1: Run the Shared-Prefix Benchmark

AIPerf's `prefix` mode simulates document Q&A: it creates 199 different "documents" of 2,000 tokens, and every request is one randomly chosen document plus a new 100-token question. 800 requests, 8 at a time, take a little over a minute.

In a JupyterLab terminal:

```
cd ~/dynamo-brev-workshop && resources/run-benchmark.sh prefix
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
pattern = os.path.expanduser("~/dynamo-brev-workshop/artifacts/benchmarks/*/profile_export_aiperf.json")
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

When we tested this lab, the `prefix` benchmark gave about the same average TTFT with KV routing and with round-robin (64-68 ms in our runs, with neither consistently ahead). KV routing served 54-55% of all prompt tokens from cache, and round-robin 53-54%. Why so close, when the experiment in Section 4 showed twice as many misses with round-robin?

1. **The router balances load on purpose.** With 8 requests in flight, the workers are rarely equally busy. One extra running request on the cache-hot worker adds about 130 blocks to its decode cost (a 2,100-token request), which outweighs the ~125-block saving of the cache hit. The router then picks the colder worker. That is the cost formula working as designed: it trades some cache hits for balanced load and steadier inter-token latency.
2. **Only two workers.** Round-robin picks the worker that has the document cached half of the time just by chance. With 8 workers it would be 1 time in 8.
3. **A small model.** Recomputing 2,000 tokens takes only about 50 ms on this GPU (in Section 4, a miss on a ~2,800-token document took about 95 ms and a hit about 22 ms), so a miss is cheap. Prefill work grows with the number of parameters the model computes with: Bolt computes with about 2 billion per token (its per-layer embeddings are table lookups, not matrix math), so for a 70-billion-parameter model the same miss needs about 35 times more computation.
4. **Plenty of memory.** Each worker can cache almost 5 million tokens, thanks to Bolt's small KV cache (Lab 1, Section 5), so duplicate copies of the documents cost nothing here. When memory is tight, duplicates push out other useful cache entries.

KV-aware routing pays off most with many workers, long shared prefixes (system prompts, documents, multi-turn chat, agents), large models, and caches that are under memory pressure. **Always A/B-test with your own traffic**, as you did here. The balance between cache reuse and load is tunable with the router's policy parameters (`overlap_score_credit`, `prefill_load_scale`, `router_temperature`); see Dynamo's [router configuration and tuning guide](https://github.com/ai-dynamo/dynamo/blob/v1.7.1/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md).

---

## Summary

### What You Learned
- ✅ Prefix caching reuses the KV cache of an identical prompt beginning, in whole blocks (32 tokens for Bolt), and the API reports it as `cached_tokens`
- ✅ With sliding-window layers, prefix caching also needs the right sliding-window blocks; `--prefix-cache-retention-interval 512` keeps them, so the first follow-up question hits
- ✅ With several workers, the routing decision determines whether the cache gets used
- ✅ Workers publish KV events; the router keeps a global prefix index and picks the worker with the lowest cost (prefill blocks still to compute + decode blocks held)
- ✅ In Dynamo 1.7 this needs no NATS: events travel over the event plane, and discovery uses Kubernetes
- ✅ Changing the router mode restarts only the frontend; the workers and their caches keep running
- ✅ The router can only use what it can see: for Bolt in Dynamo 1.7.1 a picture is one placeholder token to the router, so session affinity (`x-dynamo-session-id`) is what keeps a picture's follow-up questions on one worker
- ✅ Controlled experiments show the mechanism; load tests show the trade-offs. Measure both

### Choosing a Serving Setup

| Setup | Good fit when | In this workshop |
|-------|---------------|------------------|
| Aggregated workers + round-robin | Prompts rarely share a prefix | Lab 3, Section 5 |
| Aggregated workers + **KV-aware router** | Many requests share long prefixes: system prompts, documents, multi-turn chats, agents | Lab 3 |
| KV-aware router + **session affinity** | Requests belong together in ways the router can't see, such as follow-up questions about a picture | Lab 3, Section 6 |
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
| The picture experiment fails with HTTP 400 or 500 | The workers were deployed without `--enable-multimodal` | Check the worker args in `artifacts/vllm-agg-router.yaml` (Section 2, Step 1) and apply it again |
| Follow-up questions about a picture still miss with sessions | Session affinity isn't on, or the frontend restarted between the questions | Run Section 6, Step 3 again and check that it prints the TTL, then run Step 4 again |
| The second question about a document misses (`cached 0`) | The workers were deployed without `--prefix-cache-retention-interval 512` | Check the worker args in `artifacts/vllm-agg-router.yaml` (Section 2, Step 1) and apply it again |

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
