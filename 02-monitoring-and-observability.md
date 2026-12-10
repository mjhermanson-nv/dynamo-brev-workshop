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

# Lab 2: Monitoring and Observability

## Overview

In Lab 1 you deployed a disaggregated model and measured it once with AIPerf. A production service needs to be watched **all the time**: Is it healthy? How fast is it for users right now? Which part is the bottleneck? In this lab you connect the Lab 1 deployment to the **Prometheus** and **Grafana** that are already installed on this machine, query the numbers yourself, watch a load test live, follow a single request through the logs, and turn a metric into an alert.

```
                                 you, in the browser
                                         │
                                         ▼
          ┌──────────────── namespace: monitoring ─────────────────┐
          │   Grafana ─── PromQL queries ───▶ Prometheus            │
          │   (dashboards)                    (time-series database)│
          └─────────────────────────────────────────┬──────────────┘
                                                    │ every few seconds: HTTP GET /metrics
             ┌──────────────────┬───────────────────┼────────────────────┐
             ▼                  ▼                   ▼                    ▼
       frontend pod        prefill pod         decode pod         DCGM exporter
       :8000/metrics       :9090/metrics       :9090/metrics      :9400/metrics
       requests, TTFT,     worker + vLLM engine metrics           GPU utilization,
       ITL, tokens         (requests, KV cache, NIXL transfers)   memory, power
```

**What you'll learn**
- 🎓 The three signals of observability (metrics, logs, traces) and what each one is good for
- 🎓 How Prometheus finds and collects Dynamo's metrics (the `/metrics` format, PodMonitors and labels)
- 🎓 The difference between counters, gauges and histograms, and how to query them with PromQL
- 🎓 How to load Dynamo's official Grafana dashboards and read them during a load test
- 🎓 How to monitor the GPUs themselves with NVIDIA DCGM
- 🎓 How to follow one request through the logs, and how to turn a metric into an alert

**Duration**: ~45 minutes

**Prerequisites**: Lab 1 completed, with its deployment (`vllm-disagg`) still running.

---

## Background: Three Ways to Observe a System

| Signal | Answers the question... | Example in Dynamo | Tool in this lab |
|--------|-------------------------|-------------------|------------------|
| **Metrics** | *How much? How fast?* Numbers aggregated over time | requests per second, p90 time to first token, GPU utilization | Prometheus + Grafana |
| **Logs** | *What exactly happened?* One line per event | "request 7f3a... was routed to the decode worker" | `kubectl logs` |
| **Traces** | *Where did the time go for this one request?* A timeline across services | frontend → prefill → decode, with durations | OpenTelemetry (explained in Section 5) |

Metrics are cheap to collect and keep, so they are what you watch and alert on. When a metric looks wrong, logs and traces tell you why.

For an LLM service, the metrics that matter most are often summarized as four **golden signals**:
- **Latency**: time to first token (TTFT) and inter-token latency (ITL)
- **Traffic**: requests per second and tokens per second
- **Errors**: requests that did not succeed
- **Saturation**: how full the system is (queued requests, KV cache usage, GPU utilization)

---

## Section 1: Check the Starting Point

### Objectives
- Find the addresses of the model API, Prometheus and Grafana
- Confirm that the Lab 1 deployment and the monitoring stack are running

### Step 1: Set the Lab Variables

Grafana runs inside the cluster. Brev publishes it to your browser through a **secure link** (port 30080 on this machine). This cell finds that link: it reads Brev's environment file if it can, and otherwise builds the address from the machine's name.

Prometheus is not published to the browser, but this notebook runs on the Kubernetes node itself, so it can reach Prometheus at its **ClusterIP** (an address that only exists inside the cluster).

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
PROM_IP=$(kubectl get svc kube-prometheus-stack-prometheus -n monitoring -o jsonpath='{.spec.clusterIP}')

GRAFANA_URL=$(sudo -n python3 -c 'import json; d = json.load(open("/etc/brev/environment-context.json")); print(next("https://" + p["fqdn"] + "/" for p in d["ports"] if p["destination_port"] == 30080))' 2>/dev/null)
GRAFANA_URL=${GRAFANA_URL:-https://grafana-$(hostname | sed 's/^brev-//').gobrev.dev/}

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 Lab 2: Monitoring Configuration"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Namespace:    $NAMESPACE"
echo "  Model API:    http://$NODE_IP:30100"
echo "  Prometheus:   http://$PROM_IP:9090   (inside the cluster; this notebook can reach it)"
echo "  Grafana:      $GRAFANA_URL"
echo ""
echo "  Open Grafana in a new browser tab now. No Grafana login is needed: you are"
echo "  signed in automatically as a read-only viewer."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
```

> 💡 You can also find the Grafana link in the Brev console: open your instance, then **Access → Using Secure Links**, and look for the link to port 30080.

### Step 2: Verify the Lab 1 Deployment Is Running

Everything in this lab observes the `vllm-disagg` deployment from Lab 1, so it must be Ready and reachable on port 30100.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

kubectl get dgd -n $NAMESPACE
echo ""
kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-graph-deployment-name=vllm-disagg -L nvidia.com/dynamo-component-type

READY=$(kubectl get dgd vllm-disagg -n $NAMESPACE -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}' 2>/dev/null)
echo ""
if [ "$READY" = "True" ] && curl -sf -m 5 http://$NODE_IP:30100/health > /dev/null; then
    echo "✅ vllm-disagg is Ready and answering on port 30100"
else
    echo "❌ The Lab 1 deployment is not ready."
    echo "   Go back to Lab 1, Section 3 (deploy in Step 3, NodePort service in Step 6), then run this cell again."
fi
```

### Step 3: Meet the Monitoring Stack

The machine setup installed **kube-prometheus-stack**, the standard Helm chart for monitoring Kubernetes. Here is what each pod does:

| Pod | Role |
|-----|------|
| `prometheus-kube-prometheus-stack-prometheus-0` | **Prometheus**: collects metrics and stores them as time series |
| `kube-prometheus-stack-grafana-...` | **Grafana**: dashboards. Its *sidecar* containers load dashboards and data sources from ConfigMaps |
| `kube-prometheus-stack-operator-...` | **Prometheus Operator**: turns `PodMonitor`, `ServiceMonitor` and `PrometheusRule` objects into Prometheus configuration |
| `alertmanager-kube-prometheus-stack-alertmanager-0` | **Alertmanager**: groups firing alerts and sends notifications (Slack, email, PagerDuty...) |
| `kube-prometheus-stack-kube-state-metrics-...` | Metrics *about* Kubernetes objects (pod restarts, deployment replicas...) |
| `kube-prometheus-stack-prometheus-node-exporter-...` | Metrics about the machine (CPU, memory, disk, network) |
| `nvidia-dcgm-exporter-...` (namespace `gpu-operator-resources`) | **DCGM exporter**: GPU metrics, installed by the NVIDIA GPU Operator |

```bash
echo "=== Monitoring stack (namespace monitoring) ==="
kubectl get pods -n monitoring
echo ""
echo "=== GPU metrics exporter (namespace gpu-operator-resources) ==="
kubectl get pods -n gpu-operator-resources -l app=nvidia-dcgm-exporter

NOT_RUNNING=$(kubectl get pods -n monitoring --no-headers | grep -v -c Running)
echo ""
if [ "$NOT_RUNNING" -eq 0 ]; then
    echo "✅ All monitoring pods are running"
else
    echo "⚠️  $NOT_RUNNING monitoring pod(s) are not Running. Check: kubectl describe pods -n monitoring"
fi
```

---

## Section 2: How Metrics Get from a Pod into Prometheus

### Objectives
- Read the raw metrics that Dynamo components publish
- Understand counters, gauges and histograms
- Follow the chain of labels that tells Prometheus which pods to scrape

### The Pull Model and the `/metrics` Format

Prometheus **pulls** metrics: every few seconds it sends an HTTP request to each component's `/metrics` page (this is called **scraping**) and stores every number it finds together with a timestamp. A sequence of timestamped values is a **time series**.

The `/metrics` page is plain text, one value per line:

```
# HELP dynamo_frontend_requests_total Total number of LLM requests processed
# TYPE dynamo_frontend_requests_total counter
dynamo_frontend_requests_total{endpoint="chat_completions",error_type="",model="nvidia/Llama-3.1-Nemotron-Nano-8B-v1",request_type="unary",status="success"} 42
└─────── metric name ────────┘└───────────────────────────────────────────────────── labels ─────────────────────────────────────────────────────┘ └ value
```

The **labels** identify one particular series: the same metric has one line per combination of label values (for example, one for successful and one for failed requests). There are three main types of metrics:

| Type | Behavior | Examples | How you usually use it |
|------|----------|----------|------------------------|
| **Counter** | Only goes up (resets to 0 when the process restarts) | total requests, total output tokens | Look at its **rate**: how fast it grows per second |
| **Gauge** | Goes up and down | requests in flight, KV cache usage | Look at its current value, or its maximum over a time window |
| **Histogram** | Counts observations into **buckets** (≤ 10 ms, ≤ 25 ms, ≤ 50 ms...), plus a `_sum` and a `_count` | TTFT, ITL, request duration | Compute **percentiles** and **averages** |

### Step 1: Read the Frontend's Metrics

This cell sends five requests (so that there is something to count) and then shows one metric of each type from the frontend's `/metrics` page on port 8000.

How to read the histogram: each `_bucket` line counts the requests whose TTFT was **less than or equal to** (`le`) the bucket's limit, in seconds. Buckets are cumulative, so the counts only grow as `le` grows, and the `le="+Inf"` bucket equals `_count`. `_sum` is the total of all observed TTFTs, so `_sum / _count` is the average.

```bash
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

for i in 1 2 3 4 5; do
  curl -s -o /dev/null http://$NODE_IP:30100/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "nvidia/Llama-3.1-Nemotron-Nano-8B-v1", "messages": [{"role": "user", "content": "Count to five."}], "max_tokens": 20}'
done

M=$(curl -s http://$NODE_IP:30100/metrics)

echo "=== A counter: requests processed, one line per label combination ==="
echo "$M" | grep -E '^(# (HELP|TYPE) )?dynamo_frontend_requests_total'
echo ""
echo "=== A gauge: requests being processed right now (0 when idle) ==="
echo "$M" | grep -E '^(# (HELP|TYPE) )?dynamo_frontend_inflight_requests' | grep -v unknown_model
echo ""
echo "=== A histogram: time to first token, in seconds ==="
echo "$M" | grep -E '^(# (HELP|TYPE) )?dynamo_frontend_time_to_first_token_seconds' | head -24
echo ""
echo "The frontend publishes $(echo "$M" | grep -c '^# TYPE') metric families in total."
```

### Step 2: Read a Worker's Metrics

Workers publish their metrics on the **system port 9090**, the same port that Kubernetes uses for their health checks. A worker's page mixes two families:
- `dynamo_component_*`: Dynamo's own metrics for every component (requests handled, request duration, KV cache size and usage)
- `vllm:*`: metrics from the vLLM engine inside the worker (requests running or waiting in the engine, tokens processed, prefix cache hits, NIXL transfers)

The first line printed below is one complete series. Notice how many labels it has: `dynamo_component` (the worker's role), `dynamo_endpoint` (`generate` is the inference endpoint; the others are internal), `model`, and `worker_id`. After that, the cell prints a few useful values with the labels hidden, and finally compares the token counters of both workers.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
POD=$(kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-component-type=decode,nvidia.com/dynamo-graph-deployment-name=vllm-disagg -o jsonpath='{.items[0].metadata.name}')
POD_IP=$(kubectl get pod $POD -n $NAMESPACE -o jsonpath='{.status.podIP}')
M=$(curl -s http://$POD_IP:9090/metrics)

echo "Decode worker: $POD ($POD_IP:9090)"
echo ""
echo "=== One complete series ==="
echo "$M" | grep -E '^dynamo_component_requests_total\{.*dynamo_endpoint="generate"'
echo ""
value() {  # $1 = metric name, $2 = optional extra filter; prints the sum over all matching series
  echo "$M" | grep -E "^$1\{" | grep -E "${2:-.}" | awk '{s += $NF} END {printf "%.15g", s}'
}
printf "%-48s %s\n" "METRIC" "VALUE"
printf "%-48s %s\n" "dynamo_component_requests_total (generate)" "$(value dynamo_component_requests_total 'dynamo_endpoint="generate"')"
printf "%-48s %s\n" "dynamo_component_total_blocks"              "$(value dynamo_component_total_blocks)"
printf "%-48s %s\n" "dynamo_component_gpu_cache_usage_percent"   "$(value dynamo_component_gpu_cache_usage_percent)"
printf "%-48s %s\n" "vllm:num_requests_running"                  "$(value vllm:num_requests_running)"
printf "%-48s %s\n" "vllm:num_requests_waiting"                  "$(value vllm:num_requests_waiting)"
echo ""
echo "The worker publishes $(echo "$M" | grep -c '^# TYPE') metric families in total."

echo ""
echo "=== Where did each worker's prompt tokens come from? (vllm:prompt_tokens_by_source_total) ==="
printf "%-8s %14s %16s %21s %18s\n" "WORKER" "local_compute" "local_cache_hit" "external_kv_transfer" "generated tokens"
for ROLE in prefill decode; do
    IP=$(kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-component-type=$ROLE,nvidia.com/dynamo-graph-deployment-name=vllm-disagg -o jsonpath='{.items[0].status.podIP}')
    M=$(curl -s http://$IP:9090/metrics)
    printf "%-8s %14s %16s %21s %18s\n" "$ROLE" \
        "$(value vllm:prompt_tokens_by_source_total 'source="local_compute"')" \
        "$(value vllm:prompt_tokens_by_source_total 'source="local_cache_hit"')" \
        "$(value vllm:prompt_tokens_by_source_total 'source="external_kv_transfer"')" \
        "$(value vllm:generation_tokens_total)"
done
```

**How to read these values**
- `dynamo_component_total_blocks` is the size of this worker's KV cache, in **blocks** of 16 tokens. Multiply by 16 to get the number of tokens the GPU can hold for all running requests together (about 390,000 here, thanks to the FP8 KV cache from Lab 1).
- `dynamo_component_gpu_cache_usage_percent` is the fraction of those blocks in use right now (`0.0` to `1.0`). When it approaches 1.0, new requests have to wait for memory. This is the main **saturation** signal of an LLM worker.
- `vllm:num_requests_running` / `vllm:num_requests_waiting` show the engine's batch and its queue.
- `vllm:prompt_tokens_by_source_total` splits each worker's prompt tokens by where their KV cache came from: `local_compute` (computed on this GPU), `local_cache_hit` (reused from this GPU's prefix cache, for example a repeated prompt) or `external_kv_transfer` (received from another worker through NIXL). The prefill worker computes the prompts; the decode worker receives almost all of its prompt tokens from the prefill worker. The last column shows the opposite split for output: the prefill worker generates only about one token per request (the first one), and the decode worker generates the rest.

### Step 3: Follow the Labels from Prometheus to the Pods

In a classic Prometheus setup you list every target in a configuration file. On Kubernetes pods come and go, so the **Prometheus Operator** lets you declare *what* to scrape with Kubernetes objects instead:
- a **ServiceMonitor** says "scrape the pods behind this Service"
- a **PodMonitor** says "scrape every pod with these labels"

The Dynamo operator creates PodMonitors for frontends and workers. The whole chain is matched by labels:

```
Prometheus      "use every PodMonitor labeled release=kube-prometheus-stack"      (its podMonitorSelector)
    │
    └──▶ PodMonitor dynamo-worker         label release=kube-prometheus-stack  ◀── added by your Lab 1 values file
             │   "scrape pods labeled nvidia.com/dynamo-component-type in (worker, prefill, decode)
             │    and nvidia.com/metrics-enabled=true, on the port named 'system', path /metrics, every 5s"
             ▼
         prefill pod, decode pod          labels set by the Dynamo operator
```

If any link in this chain is missing (for example, a PodMonitor without the `release` label), Prometheus silently ignores the pods. That is the most common reason for "my metrics are missing", and it's why Lab 1 added the label in `artifacts/dynamo-values.yaml`.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}

echo "=== 1. Which PodMonitors does Prometheus use? (its podMonitorSelector) ==="
kubectl get prometheus -n monitoring -o jsonpath='{.items[0].spec.podMonitorSelector}'; echo
echo ""
echo "=== 2. PodMonitors created by the Dynamo operator (RELEASE column = the label) ==="
kubectl get podmonitors -n $NAMESPACE -L release
echo ""
echo "=== 3. Which pods the worker PodMonitor selects, and how it scrapes them ==="
kubectl get podmonitor dynamo-worker -n $NAMESPACE -o jsonpath='{.spec.selector.matchExpressions}'; echo
kubectl get podmonitor dynamo-worker -n $NAMESPACE -o jsonpath='port={.spec.podMetricsEndpoints[0].port}  path={.spec.podMetricsEndpoints[0].path}  every {.spec.podMetricsEndpoints[0].interval}'; echo
echo ""
echo "=== 4. The matching labels on the decode pod ==="
kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-component-type=decode -o jsonpath='{.items[0].metadata.labels}' \
    | python3 -m json.tool | grep -E 'component-type|metrics-enabled'
```

> 💡 The worker PodMonitor lists a few more port names (`system-0`, `system-1`, `http`) for other worker layouts. Prometheus skips port names that a pod doesn't have.

### Step 4: Check Prometheus's Targets

A **target** is one `/metrics` page that Prometheus scrapes. Prometheus reports the health of every target: `up` means the last scrape worked. The `JOB` column shows which monitor found the target (`namespace/monitor-name` for PodMonitors).

You should see the frontend, the prefill and decode workers, the Dynamo operator, and the DCGM exporter, all `up`.

```bash
PROM_IP=$(kubectl get svc kube-prometheus-stack-prometheus -n monitoring -o jsonpath='{.spec.clusterIP}')

curl -s "http://$PROM_IP:9090/api/v1/targets?state=active" | python3 -c '
import json, sys
targets = json.load(sys.stdin)["data"]["activeTargets"]
print("%-8s %-44s %s" % ("HEALTH", "JOB (the monitor that found it)", "POD"))
down = 0
for t in sorted(targets, key=lambda t: t["labels"].get("job", "")):
    labels = t["labels"]
    if labels.get("namespace") == "dynamo" or labels.get("job") == "nvidia-dcgm-exporter":
        print("%-8s %-44s %s" % (t["health"], labels.get("job", ""), labels.get("pod", "")))
        down += t["health"] != "up"
print("")
print("✅ All Dynamo and GPU targets are up" if down == 0 else "⚠️  %d target(s) not up yet: wait 30 seconds and run again" % down)
'
```

---

## Section 3: Query Metrics with PromQL

### Objectives
- Learn the handful of PromQL patterns you'll use every day
- Measure traffic, latency, saturation and GPU usage of your deployment yourself

### PromQL in Five Patterns

**PromQL** is Prometheus's query language. Every Grafana panel is a PromQL query, and so is every alert. These five patterns cover most needs:

| You write | It means |
|-----------|----------|
| `dynamo_frontend_requests_total` | All series of this metric, with their current values |
| `dynamo_frontend_requests_total{status="success"}` | Only the series whose label matches |
| `rate(dynamo_frontend_requests_total[2m])` | How fast a **counter** grows, in units per second, averaged over the last 2 minutes |
| `sum(...)` / `sum by (pod) (...)` | Add series together (optionally keeping one group per `pod`) |
| `histogram_quantile(0.9, sum by (le) (rate(x_bucket[2m])))` | The **90th percentile** of a histogram over the last 2 minutes |

Two more facts:
- When Prometheus scrapes a target it adds labels that say where the data came from: `namespace`, `pod`, `container`, `job`, `instance`.
- `histogram_quantile` **estimates** a percentile from the bucket counts. It's precise only to the resolution of the buckets.

### Step 1: A Small PromQL Helper

This Python cell defines `promql()`, which sends a query to Prometheus's HTTP API (`/api/v1/query`) and prints one line per result. Grafana does exactly the same thing behind each panel.

> 💡 Python cells share their variables, but **if you restart the kernel, run this cell again** before the other Python cells in this lab.

```python
import json
import subprocess
import urllib.parse
import urllib.request

prom_ip = subprocess.run(
    ["kubectl", "get", "svc", "kube-prometheus-stack-prometheus", "-n", "monitoring", "-o", "jsonpath={.spec.clusterIP}"],
    capture_output=True, text=True, check=True,
).stdout.strip()
PROM = f"http://{prom_ip}:9090"


def promql(query, labels=(), unit="", scale=1.0):
    """Run an instant PromQL query and print one line per result series.

    labels: the label names to show for each series
    scale:  multiply values by this (for example 1000 to show seconds as milliseconds)
    """
    url = f"{PROM}/api/v1/query?" + urllib.parse.urlencode({"query": query})
    with urllib.request.urlopen(url, timeout=10) as response:
        result = json.load(response)["data"]["result"]
    print(f"PromQL> {query}")
    if not result:
        print("   (no data: send some traffic with the next cell, then try again)")
    for series in result:
        name = ", ".join(f"{k}={series['metric'].get(k, '')}" for k in labels) or "value"
        value = float(series["value"][1]) * scale
        shown = "NaN (no requests in this time window)" if value != value else f"{value:,.2f} {unit}"
        print(f"   {name:<72} {shown}")
    print()


promql("up", labels=["job", "pod"])
```

### Step 2: Generate Some Traffic

Rates and percentiles describe *recent* activity, so we need traffic first. This cell sends requests from 4 parallel "users" for 45 seconds, with prompts and answers of different lengths, so the numbers have some variety.

> 💡 The queries below look at the **last 2 minutes**. If you come back later and see `NaN`, run this cell again.

```python
import concurrent.futures
import random
import time

node_ip = subprocess.run(
    ["kubectl", "get", "nodes", "-o", "jsonpath={.items[0].status.addresses[?(@.type=='InternalIP')].address}"],
    capture_output=True, text=True, check=True,
).stdout.strip()
API = f"http://{node_ip}:30100/v1/chat/completions"
TOPICS = ["GPUs", "Kubernetes", "the KV cache", "coffee", "volcanoes", "the moon", "jazz", "databases"]


def one_request(i):
    filler = "Some background before my question. " * random.choice([5, 40, 150])   # short, medium, long prompts
    body = {
        "model": "nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
        "messages": [{"role": "user", "content": f"Request {i}. {filler}Explain {random.choice(TOPICS)} briefly."}],
        "max_tokens": random.choice([32, 64, 128]),
        "stream": True,
    }
    request = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()   # read the whole token stream


start, sent = time.time(), 0
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    while time.time() - start < 45:
        list(pool.map(one_request, range(sent, sent + 8)))
        sent += 8
        print(f"\r  {sent} requests sent ({time.time() - start:.0f}s)", end="")
print(f"\n✅ Sent {sent} requests in {time.time() - start:.0f} seconds")
```

### Step 3: Traffic and Errors

- The first query reads a **counter** directly: the total number of requests by `status` since the frontend started.
- The second and third use `rate()`: requests per second and output tokens per second over the last 2 minutes. Because the traffic lasted only 45 of those 120 seconds, these averages are lower than the rate during the burst.

```python
promql("sum by (status) (dynamo_frontend_requests_total)", labels=["status"], unit="requests since start")
promql("sum(rate(dynamo_frontend_requests_total[2m]))", unit="requests/s (2-minute average)")
promql("sum(rate(dynamo_frontend_output_tokens_total[2m]))", unit="output tokens/s (2-minute average)")
```

### Step 4: Latency

Two ways to summarize a histogram:
- **Average** = rate of `_sum` ÷ rate of `_count`. Easy to compute, but a few very slow requests can hide behind a good average.
- **Percentiles** with `histogram_quantile`: p50 is the typical request, p90 and p99 describe the slow tail. Service-level objectives (SLOs) are written with percentiles, for example "p90 TTFT under 500 ms".

```python
promql("1000 * sum(rate(dynamo_frontend_time_to_first_token_seconds_sum[2m])) / sum(rate(dynamo_frontend_time_to_first_token_seconds_count[2m]))",
       unit="ms   ← average TTFT")
promql("1000 * histogram_quantile(0.5, sum by (le) (rate(dynamo_frontend_time_to_first_token_seconds_bucket[2m])))", unit="ms   ← p50 TTFT")
promql("1000 * histogram_quantile(0.9, sum by (le) (rate(dynamo_frontend_time_to_first_token_seconds_bucket[2m])))", unit="ms   ← p90 TTFT")
promql("1000 * histogram_quantile(0.5, sum by (le) (rate(dynamo_frontend_inter_token_latency_seconds_bucket[2m])))", unit="ms   ← p50 ITL")
promql("histogram_quantile(0.9, sum by (le) (rate(dynamo_frontend_request_duration_seconds_bucket[2m])))", unit="s    ← p90 total request time")
```

### Step 5: Inside the Workers (Prefill vs Decode)

Now look at each worker separately. The `dynamo_component` label tells them apart: the prefill worker reports `prefill`; the decode worker reports `backend` (the default name of a vLLM worker's component).

1. **Requests per second per worker**: equal, because every request visits both workers.
2. **Average time each worker spends per request**: the prefill worker only computes the prompt and the first token (milliseconds); the decode worker generates the whole answer (much longer).
3. **KV cache usage**: a gauge (a fraction from 0 to 1, shown here as a percentage). It is tiny because a few short requests use a small part of a cache that holds about 390,000 tokens.
4. **NIXL traffic**: bytes of KV cache moved between the GPUs per second.
5. **Where the time to first token goes**: each vLLM engine also measures its own TTFT, from the moment a request reaches it. On the prefill pod, that is just the prompt computation. On the decode pod, it is mostly the wait for the KV cache to arrive from the prefill pod; the last query shows how long one NIXL transfer takes on average. Compare these numbers with the frontend's average TTFT from Step 4: together they account for most of it, and on this machine the biggest part by far is the decode pod waiting for the KV cache.

```python
promql('sum by (dynamo_component, pod) (rate(dynamo_component_requests_total{dynamo_endpoint="generate"}[2m]))',
       labels=["dynamo_component", "pod"], unit="requests/s")
promql('1000 * sum by (dynamo_component) (rate(dynamo_component_request_duration_seconds_sum{dynamo_endpoint="generate"}[2m]))'
       ' / sum by (dynamo_component) (rate(dynamo_component_request_duration_seconds_count{dynamo_endpoint="generate"}[2m]))',
       labels=["dynamo_component"], unit="ms per request (average)")
promql("100 * max by (pod) (max_over_time(dynamo_component_gpu_cache_usage_percent[2m]))", labels=["pod"], unit="% of the KV cache in use (peak)")
promql("sum by (pod) (rate(vllm:nixl_bytes_transferred_sum[2m]))", labels=["pod"], unit="bytes/s moved by NIXL")
promql("1000 * sum by (pod) (rate(vllm:time_to_first_token_seconds_sum[2m])) / sum by (pod) (rate(vllm:time_to_first_token_seconds_count[2m]))",
       labels=["pod"], unit="ms from reaching the engine to its first token (average)")
promql("1000 * sum(rate(vllm:nixl_xfer_time_seconds_sum[2m])) / sum(rate(vllm:nixl_xfer_time_seconds_count[2m]))",
       unit="ms per KV-cache transfer (average)")
```

### Step 6: The GPUs (DCGM)

The DCGM exporter reads each GPU's counters and labels each GPU with the pod that uses it (`exported_pod`). That lets you connect a GPU number to a Dynamo component.

GPU metrics are **gauges** (current values), and the traffic has stopped by now, so the cell uses `max_over_time(...[2m])`: the highest value seen in the last 2 minutes.

- `DCGM_FI_DEV_GPU_UTIL`: percentage of time the GPU was running *any* work
- `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`: fraction of time the **Tensor Cores** (the units that do the matrix math) were busy
- `DCGM_FI_DEV_FB_USED`: GPU memory in use (MiB). vLLM reserves most of the memory for its KV cache at startup, so this stays high even when idle.
- `DCGM_FI_DEV_POWER_USAGE`: power draw (watts)

> 🎓 **"Busy" is not "efficient".** A GPU can show high `GPU_UTIL` while its Tensor Cores are mostly idle, for example when small batches spend most of their time reading memory. Comparing the two metrics is a quick way to see how much headroom is left.

```python
promql("max_over_time(DCGM_FI_DEV_GPU_UTIL[2m])", labels=["gpu", "modelName", "exported_pod"], unit="% (peak)")
promql("100 * max_over_time(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE[2m])", labels=["gpu", "exported_pod"], unit="% Tensor Core activity (peak)")
promql("DCGM_FI_DEV_FB_USED", labels=["gpu", "exported_pod"], unit="MiB used")
promql("max_over_time(DCGM_FI_DEV_POWER_USAGE[2m])", labels=["gpu"], unit="W (peak)")
```

---

## Section 4: Dashboards in Grafana

### Objectives
- Load Dynamo's official dashboards into Grafana
- Read the dashboards while a load test is running

### How Grafana Finds Dashboards

A Grafana dashboard is a JSON document: a list of panels, each with a PromQL query and display settings. The Grafana in this cluster runs a **sidecar** container that watches for ConfigMaps labeled `grafana_dashboard: "1"` in every namespace and loads the JSON they contain. So "installing" a dashboard is just creating a labeled ConfigMap, which you can keep in Git and deploy like any other Kubernetes object.

The two dashboards in `resources/dashboards/` come from the Dynamo repository ([`deploy/observability`](https://github.com/ai-dynamo/dynamo/tree/v1.7.1/deploy/observability)):

| Dashboard | Shows |
|-----------|-------|
| **Dynamo Dashboard** | Request rate, latency percentiles (TTFT, ITL, end-to-end), queued requests, input/output lengths, cached tokens, KV routing (Lab 3), and per-worker activity |
| **Dynamo Disaggregated Analysis** | Prefill vs decode side by side: processing time, throughput, KV cache usage, plus GPU and CPU usage of the workers |

### Step 1: Load the Dashboards

`kubectl create configmap --from-file` puts a file into a ConfigMap; `kubectl label` adds the label the sidecar looks for. The cell then asks Grafana's API whether it has loaded them (it usually takes 10-30 seconds).

```bash
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

for DASH in dynamo-dashboard dynamo-disagg-dashboard; do
    kubectl create configmap grafana-$DASH -n monitoring \
        --from-file=$DASH.json=resources/dashboards/$DASH.json \
        --dry-run=client -o yaml | kubectl apply -f -
    kubectl label configmap grafana-$DASH -n monitoring grafana_dashboard=1 --overwrite
done

echo ""
echo "Waiting for Grafana to load them..."
for i in $(seq 1 12); do
    TITLES=$(curl -s "http://$NODE_IP:31080/api/search?query=Dynamo" | python3 -c 'import json, sys; print("\n".join(d["title"] for d in json.load(sys.stdin)))')
    if echo "$TITLES" | grep -q "Dynamo Dashboard" && echo "$TITLES" | grep -q "Dynamo Disaggregated Analysis"; then
        break
    fi
    sleep 5
done
echo "$TITLES" | sed 's/^/  📊 /'
echo ""
echo "$TITLES" | grep -q "Dynamo Disaggregated Analysis" && echo "✅ Dashboards loaded" || echo "⚠️  Not loaded yet: run this cell again in 30 seconds"
```

### Step 2: Open the Dashboards

1. Open Grafana (the link from Section 1, Step 1).
2. Open the menu (☰, top left) → **Dashboards** → **Dynamo Dashboard**.
3. At the top of the dashboard, check the variables: **model** should be `nvidia/Llama-3.1-Nemotron-Nano-8B-v1`. Set the time range (top right) to **Last 15 minutes** and the refresh interval (↻ menu) to **10s**.
4. In a second browser tab, open **Dynamo Disaggregated Analysis** with **namespace** = `dynamo`.

You are a read-only viewer: you can change the time range and variables, hover over graphs and open a panel's menu (**⋮ → View**) to enlarge it, but you can't save changes.

The **Dynamo Dashboard** is organized in rows:
- **Overview**: totals over the selected time range (requests, tokens, success rate, average TTFT, ITL and end-to-end latency)
- **Frontend**: what users experience: request rate, latency percentiles, active vs queued requests, input and output lengths
- **KV Routing**: what the KV-aware router sees. It stays empty (or flat at zero) until Lab 3, because the Lab 1 frontend uses simple round-robin routing.
- **Workers**: request rate and duration per worker pod

> 💡 Some panels show **No data** on this machine, and that is expected: **NVLink Bandwidth** (these GPUs are connected through PCIe, not NVLink), **Worker CPU Usage** (it looks for pods with `worker` in their name; yours are called `prefill` and `decode`), error panels (no errors so far), and panels for features this deployment doesn't use.

### Step 3: Watch a Load Test Live

Now give the dashboards something to show. In a JupyterLab terminal (**File → New → Terminal**), run the `sustained` benchmark:

```
cd ~/dynamo-grove-brev && resources/run-benchmark.sh sustained
```

It sends the same kind of load as Lab 1's `high` run (8 requests in flight, ~550-token prompts, 150-token answers), but keeps it up for **2 minutes**, which gives you time to watch. While it runs, look at these panels (data appears within 10-20 seconds):

| Dashboard → panel | What you should see | Why |
|-------------------|---------------------|-----|
| Dynamo Dashboard → **Frontend RPS** | Jumps from 0 to a steady rate, then drops back | The benchmark keeps 8 requests in flight |
| Dynamo Dashboard → **Active vs Queued Requests** | About 8 active, few or none queued | Dynamo admits all 8; the engines batch them |
| Dynamo Dashboard → **TTFT (p50 / p90 / p99)** | p90 and p99 well above p50 | A request whose KV-cache transfer overlaps with several others waits longer for its first token |
| Dynamo Dashboard → **ITL (p50 / p90 / p99)** | Only slightly higher than for a single user | Decode handles 8 requests per step almost as fast as 1 |
| Disaggregated Analysis → **Component Latency - Prefill vs Decode** | Prefill takes under 0.1 s per request, decode several seconds | Decode generates all 150 output tokens |
| Disaggregated Analysis → **KV Cache Utilization** | A few percent at most | 8 requests × ~700 tokens is small compared to the cache |
| Disaggregated Analysis → **GPU Compute Utilization** | Both GPUs busy, with different levels | Each GPU does a different kind of work |

When the benchmark finishes, the graphs drop back to zero. Move the mouse over a graph to read exact values at any point in time.

> 🎓 **Try it**: while the benchmark is still running, go back to Section 3, Step 5 and run its cell again. The time to first token breaks down the same way under this load: the prefill pod's own TTFT stays below 100 ms, and most of the TTFT is the decode pod waiting for its KV cache. With 8 requests in flight, several transfers overlap and slow each other down.

> 🎓 **Exercise**: Compare the p90 TTFT on the dashboard with the `TTFT p90` that AIPerf printed at the end of the run. They can differ noticeably, for two reasons. AIPerf measures from the client (including the network and HTTP handling), while the frontend measures inside the server. And the dashboard *estimates* percentiles from histogram buckets: the frontend's TTFT buckets end at 100 ms, 220 ms, 470 ms, 1 s, 2.2 s and so on, and `histogram_quantile` assumes the values are spread evenly inside a bucket. A p90 between 470 ms and 1 s is therefore only a rough estimate. Exact percentiles need the raw measurements (like AIPerf's) or finer buckets.

---

## Section 5: Logs and Traces: Follow One Request

### Objectives
- Reconstruct the timeline of one request from the logs of three pods
- Understand what distributed tracing adds, and how to enable it in Dynamo

### Why Metrics Are Not Enough

Metrics are aggregates: they can tell you that p99 TTFT went up, but not *what happened to request 7f3a...*. For that you need per-request data. Dynamo writes the **request ID** into every log line about a request, in every component, so you can line up the frontend, prefill and decode logs.

### Step 1: Build a Request Timeline from the Logs

This cell sends one request, finds every log line that mentions its ID in the three pods, sorts them by timestamp, and prints each line's time **relative to the first one**. All three pods run on the same machine, so their clocks agree.

Each line shows the event and the fields worth reading (the same ones you met in Lab 1, Section 5). What to look for:
- The frontend receives the request; within a millisecond or two the **prefill** worker receives it too.
- The prefill worker completes after some milliseconds, and the frontend's first `route request completed` follows immediately.
- The **decode** worker receives the request right after that, and completes when the whole answer has been generated. Most of the request's time is spent here.
- The frontend's last line, `request completed`, summarizes the request, including the TTFT it measured (`ttft_ms`).

The gaps between the lines show where the time went. This is what a trace shows you automatically, as the next step explains.

```python
import datetime
import json
import re
import subprocess
import time
import urllib.request

NAMESPACE = "dynamo"


def kubectl(*args):
    return subprocess.run(["kubectl", *args], capture_output=True, text=True, check=True).stdout


node_ip = kubectl("get", "nodes", "-o", "jsonpath={.items[0].status.addresses[?(@.type=='InternalIP')].address}").strip()
API = f"http://{node_ip}:30100/v1/chat/completions"


def pod_for(role):
    return kubectl("get", "pods", "-n", NAMESPACE, "-o", "jsonpath={.items[0].metadata.name}", "-l",
                   f"nvidia.com/dynamo-component-type={role},nvidia.com/dynamo-graph-deployment-name=vllm-disagg")


body = {"model": "nvidia/Llama-3.1-Nemotron-Nano-8B-v1", "max_tokens": 40, "temperature": 0,   # temperature 0: a predictable answer
        "messages": [{"role": "user", "content": "Write two sentences about the ocean."}]}
request = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=60) as response:
    answer = json.load(response)
request_id = answer["id"].split("-", 1)[1]          # "chatcmpl-<request id>"
print(f"Request ID: {request_id}")
print(f"Answer:     {answer['choices'][0]['message']['content']}\n")
time.sleep(2)                                         # give the log lines a moment to be written

TIMESTAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+)Z")
EVENT = re.compile(r"route request completed|request received|request completed")
FIELDS = re.compile(r"\b(?:worker_id|instance_id|elapsed_ms|output_tokens|ttft_ms)=\S+")

events = []
for role in ["frontend", "prefill", "decode"]:
    logs = re.sub(r"\x1b\[[0-9;]*m", "", kubectl("logs", pod_for(role), "-n", NAMESPACE, "-c", "main", "--since=2m"))
    for line in logs.splitlines():
        timestamp, event = TIMESTAMP.match(line), EVENT.search(line)
        if timestamp and event and request_id in line:
            fields = " ".join(FIELDS.findall(line))
            events.append((datetime.datetime.fromisoformat(timestamp.group(1)), role, event.group(0), fields))

events.sort()
if not events:
    print("No log lines found for this request. Run the cell again in a few seconds.")
for timestamp, role, event, fields in events:
    offset_ms = (timestamp - events[0][0]).total_seconds() * 1000
    print(f"+{offset_ms:7.1f} ms  {role:<9} {event:<24} {fields}")
```

### Step 2: Distributed Tracing with OpenTelemetry

What you just did by hand is what **distributed tracing** does automatically. With tracing on, each component records **spans** (named, timed steps such as "route request", "prefill", "decode") linked by a shared trace ID, and sends them to a **tracing backend** such as Grafana Tempo or Jaeger, which draws them as one timeline per request.

Dynamo implements the **OpenTelemetry** standard. Enabling it is a matter of environment variables in the `DynamoGraphDeployment`. This excerpt is from Dynamo's own example ([`examples/backends/vllm/deploy/disagg_tracing.yaml`](https://github.com/ai-dynamo/dynamo/blob/v1.7.1/examples/backends/vllm/deploy/disagg_tracing.yaml)):

```
spec:
  env:                                    # applies to every component of the graph
  - name: DYN_LOGGING_JSONL               # structured JSON logs (also useful for log systems like Loki)
    value: "true"
  - name: OTEL_EXPORT_ENABLED             # turn on OpenTelemetry export
    value: "true"
  - name: OTEL_EXPORTER_OTLP_TRACES_ENDPOINT
    value: http://tempo.observability.svc.cluster.local:4317    # where spans are sent (OTLP gRPC)
  components:
  - name: Frontend
    podTemplate:
      spec:
        containers:
        - name: main
          env:
          - name: OTEL_SERVICE_NAME       # the name this component has in the traces
            value: dynamo-frontend
  ...
```

This workshop doesn't deploy a tracing backend. In your own environment, install one (Grafana Tempo is the natural choice next to Prometheus and Grafana), add these variables, and you'll get a waterfall view of each request instead of grepping logs.

---

## Section 6: Turn a Metric into an Alert

### Objectives
- Write a Prometheus alerting rule as a Kubernetes object
- Watch the rule go from `inactive` to `pending` to `firing`

### How Alerting Works

Prometheus evaluates **alerting rules** on a schedule. A rule is a PromQL condition plus a duration (`for`):
- **inactive**: the condition is false
- **pending**: the condition is true, but not yet for the whole `for` duration (this avoids alerting on a single spike)
- **firing**: the condition has been true for the whole `for` duration. Prometheus sends the alert to **Alertmanager**, which groups alerts and routes them to Slack, email or a pager. In this cluster Alertmanager has no receivers configured, so the alert is only visible, not sent.

With the Prometheus Operator, rules are Kubernetes objects of kind **PrometheusRule**, selected by labels just like PodMonitors (this Prometheus loads rules labeled `release: kube-prometheus-stack`).

### Step 1: Create the Rule

The rule fires when the **p90 time to first token over the last minute** stays above **500 ms** for 30 seconds. 500 ms is a common target for interactive chat. One user at a time stays well under it (your `baseline` run in Lab 1), but 8 requests in flight push it over, so the `sustained` benchmark will trigger it.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
mkdir -p artifacts

cat > artifacts/dynamo-alerts.yaml <<'EOF'
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: dynamo-workshop-alerts
  labels:
    release: kube-prometheus-stack     # this Prometheus only loads rules with this label
spec:
  groups:
  - name: dynamo-latency
    interval: 15s                      # evaluate the rules in this group every 15 seconds
    rules:
    - alert: DynamoHighTimeToFirstToken
      # p90 TTFT over the last minute, in seconds
      expr: histogram_quantile(0.9, sum by (le) (rate(dynamo_frontend_time_to_first_token_seconds_bucket[1m]))) > 0.5
      for: 30s                         # must stay true for 30 seconds before it fires
      labels:
        severity: warning
      annotations:
        summary: p90 time to first token is above 500 ms
        description: 'p90 TTFT over the last minute is {{ $value | humanizeDuration }}.'
EOF

kubectl apply -f artifacts/dynamo-alerts.yaml -n $NAMESPACE
kubectl get prometheusrules -n $NAMESPACE
```

### Step 2: Trigger It

1. Run this cell: the rule should be `inactive` (or not loaded yet: Prometheus picks up new rules within about a minute).
2. In your terminal, run `cd ~/dynamo-grove-brev && resources/run-benchmark.sh sustained` again.
3. While the benchmark runs, run this cell every 15-20 seconds and watch the state change to `pending`, then `firing`. When the benchmark stops, it returns to `inactive` after a minute or so.

```python
with urllib.request.urlopen(f"{PROM}/api/v1/rules?type=alert", timeout=10) as response:
    groups = json.load(response)["data"]["groups"]

rules = [rule for group in groups if group["name"] == "dynamo-latency" for rule in group["rules"]]
if not rules:
    print("⏳ The rule is not loaded yet. Wait 30-60 seconds and run this cell again.")
for rule in rules:
    icon = {"inactive": "🟢", "pending": "🟡", "firing": "🔴"}.get(rule["state"], "❔")
    print(f"{icon} {rule['name']}: {rule['state'].upper()}")
    for alert in rule.get("alerts", []):
        print(f"   active since {alert['activeAt'][:19]}Z, p90 TTFT = {float(alert['value']) * 1000:.0f} ms")
promql("1000 * histogram_quantile(0.9, sum by (le) (rate(dynamo_frontend_time_to_first_token_seconds_bucket[1m])))",
       unit="ms   ← the rule's expression right now (NaN = no recent traffic)")
```

> 🎓 **Choosing thresholds in real life**: start from your service-level objective (for example "p90 TTFT under 500 ms for interactive chat", as here), alert on a sustained breach (`for: 5m`), and alert on **saturation** signals too (queued requests, KV cache usage near 100%), because they often warn you before latency degrades.

---

## Exercises (Optional)

1. **Which GPU works harder?** Run `resources/run-benchmark.sh sustained` and, while it runs, re-run the GPU cell from Section 3, Step 6. Is the prefill or the decode GPU busier? Explain why, using what you know about the two phases.
2. **Average prompt length**: write a PromQL query for the average number of input tokens per request over the last 2 minutes. Hint: `dynamo_frontend_input_sequence_tokens` is a histogram, so use its `_sum` and `_count`.
3. **Saturation alert**: add a second rule to `artifacts/dynamo-alerts.yaml` that fires when any worker's `dynamo_component_gpu_cache_usage_percent` stays above 0.9 for 2 minutes. Apply it and check that it is loaded.

---

## Troubleshooting

| Symptom | Likely cause | What to do |
|---------|--------------|------------|
| Dynamo targets missing in Section 2, Step 4 | The PodMonitors lack the `release: kube-prometheus-stack` label | Check `kubectl get podmonitors -n dynamo -L release`. Re-run Lab 1, Section 2 (Steps 2 and 3) to apply the values file |
| Target is `down` | The pod restarted or its port changed | `kubectl get pods -n dynamo`; wait 30 seconds and check again |
| A query returns `NaN` | No requests in the query's time window | Run the traffic cell (Section 3, Step 2) again |
| Dashboards don't appear in Grafana | ConfigMap missing or not labeled | `kubectl get configmaps -n monitoring -l grafana_dashboard=1`, then `kubectl logs -n monitoring deploy/kube-prometheus-stack-grafana -c grafana-sc-dashboard --tail=20` |
| A panel shows "No data" | Wrong variable or time range, or no traffic yet | Check the **model** / **namespace** variables and the time range; generate traffic |
| The Grafana link doesn't open | The port-forward service on port 30080 stopped | In a terminal: `sudo systemctl restart grafana-portforward` |
| The alert never leaves `inactive` | Not enough load, or the rule isn't loaded | Run the benchmark and re-check; `kubectl get prometheusrules -n dynamo` |

---

## Summary

### What You Learned
- ✅ Metrics, logs and traces answer different questions; metrics are what you watch and alert on
- ✅ Dynamo frontends (port 8000) and workers (port 9090) publish Prometheus metrics; workers include vLLM's engine metrics
- ✅ The chain Prometheus → PodMonitor → pod is matched entirely by labels
- ✅ Counters are read with `rate()`, gauges directly or with `max_over_time()`, histograms with `histogram_quantile()` or `_sum / _count`
- ✅ Grafana dashboards are JSON in labeled ConfigMaps; Dynamo ships official dashboards
- ✅ DCGM connects GPU metrics to the pods that use each GPU
- ✅ Request IDs let you rebuild a request's timeline from the logs; OpenTelemetry tracing automates it
- ✅ Alerts are PromQL conditions with a duration, managed as `PrometheusRule` objects

### Next Steps
- **Lab 3: KV-Aware Routing.** You'll replace the Lab 1 deployment with two identical workers behind Dynamo's KV-aware router, and the **KV Routing** row of the Dynamo Dashboard will come to life.

---

## Appendix: Cleanup

The dashboards and Prometheus are shared and can stay. To remove the alert rule created in this lab:

```
kubectl delete prometheusrule dynamo-workshop-alerts -n dynamo
```
