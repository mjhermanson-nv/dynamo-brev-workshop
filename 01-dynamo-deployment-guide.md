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

# Lab 1: Deploy Disaggregated LLM Serving with NVIDIA Dynamo on Kubernetes

## Overview

In this lab you will take an empty Kubernetes cluster with two GPUs and turn it into an OpenAI-compatible LLM endpoint powered by **NVIDIA Dynamo 1.7.1**. The deployment uses **disaggregated serving**: one GPU only reads prompts (the *prefill* phase), the other GPU only writes answers (the *decode* phase), and Dynamo moves the model's working memory (the *KV cache*) between them.

```
                       your curl / Python / AIPerf requests
                                      │
                                      ▼  http://<node-ip>:30100  (OpenAI-compatible API)
                        ┌───────────────────────────┐
                        │  Frontend (no GPU)        │  HTTP server, tokenizer, router
                        └─────┬───────────────┬─────┘
                  1. "prefill │               │ 3. "now generate
                   this prompt"               │     the answer"
                              ▼               ▼
                 ┌──────────────────┐   ┌──────────────────┐
                 │  Prefill worker  │   │  Decode worker   │
                 │  vLLM on GPU 0   │──▶│  vLLM on GPU 1   │
                 └──────────────────┘   └──────────────────┘
                     2. KV cache is transferred GPU → GPU with NIXL
```

**What you'll learn**
- 🎓 The two phases of LLM inference (prefill and decode) and why Dynamo can split them across GPUs
- 🎓 How a Kubernetes *operator* turns one high-level resource (a `DynamoGraphDeployment`) into pods and services
- 🎓 How to install Dynamo with Helm, deploy a model, and expose it with a Kubernetes Service
- 🎓 How to call the model with curl and with the OpenAI Python SDK
- 🎓 How to prove that prefill and decode really ran on different GPUs
- 🎓 How to load-test an LLM endpoint with AIPerf and read the results (TTFT, ITL, throughput)

**Duration**: ~75 minutes

### How to use this notebook

- Run the cells **in order**, top to bottom (select a cell and press **Shift+Enter**).
- Cells that start with `%%bash` run as shell scripts. **Every bash cell is a brand-new shell**, so each cell sets the variables it needs (you will see `export NAMESPACE=${NAMESPACE:-dynamo}` a lot: it means "use `$NAMESPACE` if it is already set, otherwise `dynamo`").
- Look for ✅ (success), ⚠️ (warning) and ❌ (something needs attention) in the output. A ❌ message always tells you what to check next, and the **Troubleshooting** section at the end has more help.
- Some steps take a few minutes. A cell is still running while it shows `[*]` to its left.

---

## Background: Five Ideas You Need for This Lab

**1. Prefill and decode.** When you send a prompt to an LLM, two different kinds of work happen:
- **Prefill**: the model reads the whole prompt at once. All prompt tokens are processed in parallel, so this phase is limited by the GPU's raw compute. It produces the first output token. Its duration is what you feel as **time to first token (TTFT)**.
- **Decode**: the model writes the answer one token at a time. Each step is small, but it has to read the model weights and the KV cache from GPU memory every time, so this phase is limited by memory bandwidth. The time between tokens is the **inter-token latency (ITL)**.

**2. The KV cache.** While reading the prompt, every layer of the model computes a *key* and a *value* vector for every token. These are stored in GPU memory as the **KV cache** and reused for every token the model generates, so the prompt never has to be re-read. The KV cache is the "working memory" of a request, and it can be large: for the model in this lab it is 128 KB per token (a key and a value × 32 layers × 8 key/value heads × 128 numbers × 2 bytes each), so a 4,000-token prompt needs about 500 MB. (This lab stores the KV cache with 8-bit numbers instead, which halves that; Section 3 explains why.)

**3. Disaggregated serving.** On a normal ("aggregated") server, the same GPU interleaves prefill and decode work for many users, and a big prefill can stall everyone else's token stream. Dynamo can run them on **separate workers**: prefill workers process prompts, then hand the KV cache to decode workers, which stream out the answer. Each pool can then be sized and tuned for its own job. The KV cache handoff uses **NIXL** (the NVIDIA Inference Xfer Library), which picks the fastest path available (NVLink, RDMA networking, or plain TCP).

**4. Kubernetes in one paragraph.** A **Pod** is one or more containers scheduled together on a machine. A **Deployment** keeps a desired number of identical pods running. A **Service** gives pods a stable network address (a `ClusterIP` service is reachable only inside the cluster; a `NodePort` service also opens a port on the machine itself). A **Secret** stores credentials, a **Job** runs a task to completion, and a **Namespace** is a folder that groups all of these. **Helm** installs packaged applications ("charts"). Kubernetes can be extended with **Custom Resource Definitions (CRDs)**, new object types, plus an **operator**: a controller that watches those objects and creates the real pods and services for you.

**5. Dynamo's building blocks.**

| Component | What it does | In this lab |
|-----------|--------------|-------------|
| **Frontend** | OpenAI-compatible HTTP server: tokenizes prompts, picks workers (routing), streams responses | 1 pod, no GPU |
| **Worker** | Runs an inference engine (vLLM here; SGLang and TensorRT-LLM are also supported) | 1 prefill pod + 1 decode pod, 1 GPU each |
| **Operator** | Watches `DynamoGraphDeployment` objects and creates the pods, services and configuration | Installed with Helm in Section 2 |
| **Discovery** | How the frontend finds workers. In Dynamo 1.x this uses the Kubernetes API itself, so no etcd or NATS servers are needed | Automatic |

---

## Section 1: Check Your Environment

### Objectives
- Confirm that `kubectl` can talk to the cluster and that Kubernetes can schedule both GPUs
- Create the namespace that will hold everything you deploy in this workshop

### Step 1: Set the Lab Variables

This cell prints the settings used throughout the lab. The defaults are correct for the workshop environment, so you normally don't need to change anything.

```bash
export RELEASE_VERSION=${RELEASE_VERSION:-1.7.1}             # Dynamo version (Helm chart and container images)
export NAMESPACE=${NAMESPACE:-dynamo}                        # Kubernetes namespace for everything we create
export CACHE_PATH=${CACHE_PATH:-/data/huggingface-cache}     # folder on this machine that caches model weights
export MODEL=${MODEL:-nvidia/Llama-3.1-Nemotron-Nano-8B-v1}  # Hugging Face model we will serve

# The node's internal IP address; services exposed with NodePort are reachable here.
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🎓 Lab 1: Environment Configuration"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Dynamo version:   $RELEASE_VERSION"
echo "  Namespace:        $NAMESPACE"
echo "  Model:            $MODEL"
echo "  Model cache:      $CACHE_PATH"
echo "  Node IP:          $NODE_IP"
echo ""
echo "  The model API will be at http://$NODE_IP:30100 after Section 3."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
```

### Step 2: Verify Cluster Access and GPUs

Kubernetes doesn't use a GPU just because the machine has one. The **NVIDIA GPU Operator** (installed when this machine was set up) runs a *device plugin* that advertises each GPU to Kubernetes as an `nvidia.com/gpu` resource. A pod that asks for `nvidia.com/gpu: 1` is placed on a free GPU, and that GPU is reserved for it.

This cell checks both views: what the hardware has (`nvidia-smi`) and what Kubernetes can hand out (*allocatable*).

```bash
echo "=== Kubernetes node ==="
kubectl get nodes -o wide

echo ""
echo "=== GPUs on this machine (nvidia-smi) ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv

GPUS=$(kubectl get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}')
echo ""
echo "=== GPUs Kubernetes can schedule (allocatable nvidia.com/gpu) ==="
echo "  ${GPUS:-0}"
echo ""
if [ "${GPUS:-0}" -ge 2 ]; then
    echo "✅ Ready: Kubernetes can schedule ${GPUS} GPUs. This lab uses 2 (one prefill, one decode)."
else
    echo "❌ This lab needs 2 schedulable GPUs but Kubernetes reports ${GPUS:-0}."
    echo "   The GPU operator may still be starting. Check: kubectl get pods -n gpu-operator-resources"
    echo "   Wait a minute and run this cell again."
fi
```

### Step 3: Create the Namespace

A **namespace** keeps everything from this workshop in one place, so it is easy to list and clean up.

The command uses the pattern `kubectl create ... --dry-run=client -o yaml | kubectl apply -f -`: `create --dry-run` only *generates* the object, and `apply` creates it or updates it. That makes the cell safe to run more than once.

> 💡 **No NGC API key needed.** Dynamo's container images (`nvcr.io/nvidia/ai-dynamo/...`) and Helm charts are public. With a private registry you would also create an image pull secret here.
>
> 💡 **No Hugging Face token needed either.** The model in this lab is public, so the workers can download it without logging in. A *gated* model (one whose Hugging Face page asks you to accept a license first, such as Meta's Llama models) needs an access token. You would store the token in a Kubernetes **Secret** and give it to the worker pods as the `HF_TOKEN` environment variable, by adding `envFrom` with a `secretRef` to their container spec.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}

kubectl create namespace $NAMESPACE --dry-run=client -o yaml | kubectl apply -f -

echo ""
kubectl get namespace $NAMESPACE
```

---

## Section 2: Install the Dynamo Platform

### Objectives
- Understand what the Dynamo operator does
- Install the Dynamo platform Helm chart and verify it

### What Gets Installed

The `dynamo-platform` Helm chart installs the **Dynamo operator** into your namespace. When it starts, the operator:
1. Registers Dynamo's **custom resource types (CRDs)** with Kubernetes, most importantly `DynamoGraphDeployment` (short name `dgd`): one object that describes a whole inference graph (frontend + workers).
2. Registers **admission webhooks**, which check your manifests and reject mistakes the moment you run `kubectl apply`, instead of letting pods fail later.
3. **Watches** for `DynamoGraphDeployment` objects and creates the pods, services and configuration they describe (the *reconcile loop*).

```
you: kubectl apply -f vllm-disagg.yaml        (1 DynamoGraphDeployment)
                     │
                     ▼
            Dynamo operator   ── creates ──▶  Deployments, Pods, Services, ...
     (keeps reality == your spec,             (3 pods in this lab)
      forever: deleted pods come back)
```

> 💡 **What changed in Dynamo 1.x?** Earlier releases needed a separate CRD chart and ran **etcd** (service discovery) and **NATS** (messaging) servers. In Dynamo 1.7 the operator installs its own CRDs, workers find each other through the Kubernetes API, and requests travel over direct TCP connections. etcd, NATS, Grove (multi-node gang scheduling) and the KAI scheduler are still available as chart options, but are off by default and not needed here.

### Step 1: Download the Helm Chart

`helm fetch` downloads the chart archive (`.tgz`) from NVIDIA's Helm repository into the `artifacts/` folder next to this notebook. Everything this lab generates goes there, so you can open those files in the JupyterLab file browser.

```bash
export RELEASE_VERSION=${RELEASE_VERSION:-1.7.1}
mkdir -p artifacts

helm fetch https://helm.ngc.nvidia.com/nvidia/ai-dynamo/charts/dynamo-platform-${RELEASE_VERSION}.tgz -d artifacts/

echo ""
echo "Downloaded:"
ls -lh artifacts/dynamo-platform-${RELEASE_VERSION}.tgz
echo ""
helm show chart artifacts/dynamo-platform-${RELEASE_VERSION}.tgz | grep -E '^(name|version|appVersion|description):'
```

### Step 2: Choose the Chart Settings

Helm charts are configured with a **values file**. We only change one thing from the defaults: we add a label so this cluster's Prometheus collects Dynamo's metrics.

Why? The operator creates **PodMonitor** objects, which tell Prometheus *"scrape the `/metrics` endpoint of pods like these"*. The Prometheus installed on this machine only accepts monitors labeled `release: kube-prometheus-stack` (a common safety setting, so one Prometheus doesn't accidentally scrape another team's targets). You will use these metrics in Lab 2.

```bash
mkdir -p artifacts
cat > artifacts/dynamo-values.yaml <<'EOF'
# Values that differ from the dynamo-platform chart defaults.
dynamo-operator:
  dynamo:
    metrics:
      podMonitors:
        # Label the PodMonitors for Dynamo frontends and workers so the
        # kube-prometheus-stack Prometheus picks them up (see Lab 2).
        labels:
          release: kube-prometheus-stack
  metricsService:
    # Same label for the ServiceMonitor that scrapes the operator itself.
    labels:
      release: kube-prometheus-stack
EOF

echo "✅ Wrote artifacts/dynamo-values.yaml:"
echo ""
cat artifacts/dynamo-values.yaml
```

### Step 3: Install the Chart

`helm upgrade --install` installs the chart the first time and upgrades it on later runs, so you can safely re-run this cell. `--wait` makes Helm wait until the operator is running before the cell finishes (usually under a minute).

Before changing anything, the chart runs two short **preflight Jobs** (you may see them in `kubectl get pods` as `Completed`). They check that the upgrade path between versions is supported.

```bash
export RELEASE_VERSION=${RELEASE_VERSION:-1.7.1}
export NAMESPACE=${NAMESPACE:-dynamo}

helm upgrade --install dynamo-platform artifacts/dynamo-platform-${RELEASE_VERSION}.tgz \
    --namespace $NAMESPACE --create-namespace \
    --values artifacts/dynamo-values.yaml \
    --wait --timeout 10m

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Dynamo platform ${RELEASE_VERSION} installed in namespace '$NAMESPACE'"
else
    echo ""
    echo "❌ Helm install failed. Look at the error above, then: kubectl get pods -n $NAMESPACE"
fi
```

### Step 4: Verify the Platform

Three checks:
1. The **operator pod** is `Running`.
2. The operator registered Dynamo's **CRDs** (new object types under `nvidia.com`).
3. `kubectl explain` can describe the new `DynamoGraphDeployment` type, which means Kubernetes now understands it just like a built-in object.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}

echo "=== Operator pod ==="
kubectl get pods -n $NAMESPACE -l app.kubernetes.io/name=dynamo-operator

echo ""
echo "=== Dynamo custom resource types (CRDs) ==="
kubectl get crd | grep -E 'NAME|dynamo'

echo ""
echo "=== kubectl explain: the 'components' list of a DynamoGraphDeployment ==="
kubectl explain dynamographdeployment.spec.components --api-version=nvidia.com/v1beta1 | sed -n '1,25p'

if kubectl get pods -n $NAMESPACE -l app.kubernetes.io/name=dynamo-operator --no-headers | grep -q Running; then
    echo ""
    echo "✅ The operator is running and Kubernetes knows about DynamoGraphDeployment"
else
    echo ""
    echo "❌ Operator not running yet. Run this cell again in 30 seconds, or check: kubectl describe pods -n $NAMESPACE"
fi
```

---

## Section 3: Deploy Your First Model with Disaggregated Serving

### Objectives
- Pre-download the model with a Kubernetes Job
- Write and apply a `DynamoGraphDeployment` with one prefill worker and one decode worker
- See what the operator built, then expose the API on port 30100

### Step 1: Download the Model Once with a Kubernetes Job

The model is NVIDIA's [**Llama-3.1-Nemotron-Nano-8B-v1**](https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-8B-v1), an 8-billion-parameter model. NVIDIA built it from Meta's Llama 3.1 8B Instruct and trained it further for reasoning, chat, retrieval-augmented generation (RAG) and tool calling. It is public on Hugging Face, so no token is needed, and its license allows commercial use.

Both workers load the same model weights (about 16 GB) from a **shared cache folder on this machine** (`/data/huggingface-cache`), mounted into each pod with a `hostPath` volume. If both workers started with an empty cache, they would download the same files at the same time and fight over the cache's file locks; one of them would crash and restart. Downloading once, before the workers start, avoids that and makes their startup faster.

A **Job** is the Kubernetes way to run a task to completion (unlike a Deployment, which keeps pods running forever). This Job uses the same Dynamo runtime image as the workers, which also means the large image (several GB) is downloaded now rather than later.

> 💡 The machine setup script usually ran this same download already, in which case this step finishes in a few seconds. Otherwise allow 5-10 minutes.

```bash
export RELEASE_VERSION=${RELEASE_VERSION:-1.7.1}
export NAMESPACE=${NAMESPACE:-dynamo}
export CACHE_PATH=${CACHE_PATH:-/data/huggingface-cache}
export MODEL=${MODEL:-nvidia/Llama-3.1-Nemotron-Nano-8B-v1}
mkdir -p artifacts

cat > artifacts/model-cache-job.yaml <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: model-cache-warmup
spec:
  backoffLimit: 3                       # retry up to 3 times (for example after a network hiccup)
  template:
    spec:
      restartPolicy: OnFailure
      containers:
      - name: download
        image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:${RELEASE_VERSION}
        command: ["python3", "-c"]
        args:
        - |
          from huggingface_hub import snapshot_download
          path = snapshot_download("${MODEL}")
          print("Model files are in", path)
        env:
        - name: HF_HOME                 # where the Hugging Face libraries keep their cache
          value: ${CACHE_PATH}
        volumeMounts:
        - name: hf-cache
          mountPath: ${CACHE_PATH}
      volumes:
      - name: hf-cache
        hostPath:                       # a folder on this machine, shared by every pod that mounts it
          path: ${CACHE_PATH}
          type: DirectoryOrCreate
EOF

kubectl delete job model-cache-warmup -n $NAMESPACE --ignore-not-found --wait=true
kubectl apply -f artifacts/model-cache-job.yaml -n $NAMESPACE

echo ""
echo "Waiting for the download Job (checking every 10 seconds)..."
for i in $(seq 1 90); do
    SUCCEEDED=$(kubectl get job model-cache-warmup -n $NAMESPACE -o jsonpath='{.status.succeeded}')
    FAILED=$(kubectl get job model-cache-warmup -n $NAMESPACE -o jsonpath='{.status.failed}')
    if [ "${SUCCEEDED:-0}" -ge 1 ]; then
        echo ""
        kubectl logs job/model-cache-warmup -n $NAMESPACE --tail=1
        echo "✅ Model downloaded after ~$((i * 10))s"
        break
    fi
    if [ "${FAILED:-0}" -ge 3 ]; then
        echo "❌ The Job failed. Logs:"
        kubectl logs job/model-cache-warmup -n $NAMESPACE --tail=20
        break
    fi
    POD_STATUS=$(kubectl get pods -n $NAMESPACE -l job-name=model-cache-warmup --no-headers 2>/dev/null | awk '{print $3}' | tail -1)
    echo "  [$((i * 10))s] pod status: ${POD_STATUS:-Pending}   (ContainerCreating = pulling the image)"
    sleep 10
done

echo ""
echo "=== Model cache on this machine ==="
du -sh ${CACHE_PATH}/hub/models--* 2>/dev/null
```

### Step 2: Write the DynamoGraphDeployment

This manifest is the heart of the lab. Read it before running the cell. The important parts:

| Field | Meaning |
|-------|---------|
| `apiVersion: nvidia.com/v1beta1`, `kind: DynamoGraphDeployment` | The custom resource type the operator watches |
| `components:` | The pieces of the inference graph. Each one becomes a set of pods |
| `type: frontend / prefill / decode` | The component's role. The operator uses it for labels, ports, health checks and discovery |
| `replicas: 1` | How many pods of this component to run |
| `podTemplate:` | A normal Kubernetes pod spec. The operator adds what Dynamo needs (ports, probes, environment) |
| `image: .../vllm-runtime:1.7.1` | One image contains the frontend and the vLLM worker code |
| `python3 -m dynamo.vllm --model ...` | Starts a Dynamo worker that wraps the vLLM engine |
| `--kv-cache-dtype fp8` | Stores the KV cache as 8-bit floating-point numbers (**FP8**) instead of 16-bit ones: half the GPU memory per token, so twice as many tokens fit, and half the bytes NIXL has to move from the prefill worker to the decode worker. Both workers need the same setting, because the decode worker receives the prefill worker's KV cache byte for byte |
| `--disaggregation-mode prefill` / `decode` | The only real difference between the two workers: which phase each one handles |
| `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":...}'` | Tells vLLM to send (`kv_producer`) or receive (`kv_consumer`) KV caches through NIXL |
| `nvidia.com/gpu: "1"` | Each worker gets exactly one dedicated GPU |
| `HF_HOME` + `hostPath` volume | Both workers read the weights you just downloaded |

Notice how little the **frontend** needs: just an image. The operator knows how to start a frontend, which port it listens on, and how to health-check it.

```bash
export RELEASE_VERSION=${RELEASE_VERSION:-1.7.1}
export CACHE_PATH=${CACHE_PATH:-/data/huggingface-cache}
export MODEL=${MODEL:-nvidia/Llama-3.1-Nemotron-Nano-8B-v1}
mkdir -p artifacts

cat > artifacts/vllm-disagg.yaml <<EOF
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: vllm-disagg
spec:
  components:
  # ── Frontend: OpenAI-compatible HTTP API + router (no GPU) ─────────────────
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:${RELEASE_VERSION}

  # ── Prefill worker: reads prompts, builds the KV cache, sends it on ────────
  - name: prefill
    type: prefill
    replicas: 1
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
          - --kv-cache-dtype               # store the KV cache in FP8 (8 bits per number)
          - fp8
          - --disaggregation-mode
          - prefill
          - --kv-transfer-config
          - '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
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

  # ── Decode worker: receives the KV cache, generates the answer ─────────────
  - name: decode
    type: decode
    replicas: 1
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
          - --kv-cache-dtype               # store the KV cache in FP8 (8 bits per number)
          - fp8
          - --disaggregation-mode
          - decode
          - --kv-transfer-config
          - '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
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

echo "✅ Wrote artifacts/vllm-disagg.yaml"
echo "   Components: $(grep -E '^  - name:' artifacts/vllm-disagg.yaml | awk '{print $3}' | tr '\n' ' ')"
echo "   Image:      nvcr.io/nvidia/ai-dynamo/vllm-runtime:${RELEASE_VERSION}"
echo "   Model:      ${MODEL}"
```

### Step 3: Deploy and Watch It Start

`kubectl apply` sends the manifest to Kubernetes. Within a second the operator notices the new `DynamoGraphDeployment` and creates three pods. Each worker then:
1. starts the container (fast, because the image is already on this machine),
2. loads the model weights onto its GPU (a few seconds),
3. compiles and warms up the model with `torch.compile` and CUDA graphs (30-60 seconds),
4. registers itself so the frontend can find it.

The deployment is **Ready** when every pod passes its health check, usually 1-3 minutes after you apply it. The cell below prints progress every 15 seconds.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}

kubectl apply -f artifacts/vllm-disagg.yaml -n $NAMESPACE
echo ""

START=$(date +%s)
for i in $(seq 1 60); do
    READY=$(kubectl get dgd vllm-disagg -n $NAMESPACE -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}' 2>/dev/null)
    ELAPSED=$(( $(date +%s) - START ))
    if [ "$READY" = "True" ]; then
        echo "✅ vllm-disagg is Ready after ${ELAPSED}s"
        break
    fi
    echo "[${ELAPSED}s] waiting... (pods below; READY 0/1 means the model is still loading)"
    kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-graph-deployment-name=vllm-disagg --no-headers 2>/dev/null | awk '{printf "    %-55s %-6s %s\n", $1, $2, $3}'
    sleep 15
done

echo ""
kubectl get dgd vllm-disagg -n $NAMESPACE
if [ "$READY" != "True" ]; then
    echo ""
    echo "⚠️  Not ready after 15 minutes. See the Troubleshooting section at the end of this notebook."
fi
```

### Step 4: Explore What the Operator Created

You wrote **one** object. Let's see what the operator built from it. The `-L` flag adds a column for the label `nvidia.com/dynamo-component-type`, which the operator puts on every pod so you (and Services, and Prometheus) can select pods by role.

What to notice:
- **Pods**: one per component, with names derived from the deployment and component names.
- **Services**: the operator created one per component. The frontend's service listens on port 8000 (HTTP API). Worker services expose port 9090, the *system port* used for health checks and metrics.
- **DynamoWorkerMetadata**: one per worker. This is how workers announce themselves (their model and endpoints), and how the frontend discovers them through the Kubernetes API.
- **GPUs**: each worker sees exactly one GPU, and they are different physical GPUs (compare the UUIDs).

```bash
export NAMESPACE=${NAMESPACE:-dynamo}

echo "=== Pods (with their Dynamo role) ==="
kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-graph-deployment-name=vllm-disagg -L nvidia.com/dynamo-component-type

echo ""
echo "=== Services created by the operator ==="
kubectl get svc -n $NAMESPACE | grep -E 'NAME|vllm-disagg'

echo ""
echo "=== Worker registrations used for discovery ==="
kubectl get dynamoworkermetadatas -n $NAMESPACE

echo ""
echo "=== Which GPU does each worker have? ==="
for ROLE in prefill decode; do
    POD=$(kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-component-type=$ROLE,nvidia.com/dynamo-graph-deployment-name=vllm-disagg -o jsonpath='{.items[0].metadata.name}')
    GPU=$(kubectl exec -n $NAMESPACE $POD -c main -- nvidia-smi --query-gpu=name,uuid,memory.used --format=csv,noheader 2>/dev/null)
    echo "  $ROLE: $GPU"
done
```

### Step 5: Read the Worker Logs

Logs are the first place to look when something is wrong, and they also show what a worker does at startup. This cell prints the most informative startup lines of the prefill worker:
- `Model loading took X GiB`: GPU memory used by the weights (about 15 GiB for this 8-billion-parameter model: 2 bytes per parameter)
- `torch.compile took X s` / `Graph capturing finished`: one-time warm-up optimizations
- `GPU KV cache size: N tokens`: how many tokens of KV cache fit in the remaining GPU memory. This decides how many requests (and how long a context) the worker can handle at once.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
POD=$(kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-component-type=prefill,nvidia.com/dynamo-graph-deployment-name=vllm-disagg -o jsonpath='{.items[0].metadata.name}')

echo "=== Startup highlights from $POD ==="
kubectl logs $POD -n $NAMESPACE -c main | sed 's/\x1b\[[0-9;]*m//g' \
    | grep -E 'Initializing a V1 LLM engine|Model loading took|torch.compile took|Graph capturing finished|Available KV cache memory|GPU KV cache size' \
    | sed -E 's/^\(EngineCore[^)]*\) //' | cut -c1-170

echo ""
echo "💡 To follow a pod's logs live, run this in a terminal:  kubectl logs -f $POD -n $NAMESPACE"
```

### Step 6: Expose the API with a NodePort Service

The operator created a **ClusterIP** service for the frontend (`vllm-disagg-frontend`), which is reachable only from inside the cluster. To call the API from this machine we add a **NodePort** service, which opens port `30100` on the node and forwards it to the frontend pod's port `8000`.

A Service finds its pods with a **label selector**: any pod with *all* of the listed labels receives traffic. Here we select pods whose role is `frontend` and that belong to the `vllm-disagg` deployment.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
mkdir -p artifacts

cat > artifacts/frontend-nodeport.yaml <<EOF
apiVersion: v1
kind: Service
metadata:
  name: vllm-frontend-nodeport
spec:
  type: NodePort
  selector:                                   # send traffic to pods with BOTH labels
    nvidia.com/dynamo-component-type: frontend
    nvidia.com/dynamo-graph-deployment-name: vllm-disagg
  ports:
  - name: http
    port: 8000          # the service's own port inside the cluster
    targetPort: 8000    # the frontend container's port
    nodePort: 30100     # the port opened on this machine
EOF

kubectl apply -f artifacts/frontend-nodeport.yaml -n $NAMESPACE

echo ""
echo "=== The service and the pod it found (its 'endpoint') ==="
kubectl get svc vllm-frontend-nodeport -n $NAMESPACE
kubectl get endpointslices -n $NAMESPACE -l kubernetes.io/service-name=vllm-frontend-nodeport

sleep 2
if curl -sf -m 5 http://$NODE_IP:30100/health > /dev/null; then
    echo ""
    echo "✅ The model API is reachable at http://$NODE_IP:30100"
else
    echo ""
    echo "⚠️  Not answering yet. Wait until the deployment is Ready (Step 3), then re-run this cell."
fi
```

---

## Section 4: Talk to Your Model

### Objectives
- Call the OpenAI-compatible API with curl, with and without streaming
- See how sampling parameters change the output
- Use the official OpenAI Python SDK against Dynamo

Dynamo's frontend implements the same HTTP API as OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/completions`), so existing tools and SDKs work by changing only the base URL.

### Step 1: Health and Model List

- `/health` reports whether the frontend is up and has workers to send requests to.
- `/v1/models` lists the models the frontend currently serves. Workers register their model when they start, so a model appears here only when at least one worker for it is ready.

```bash
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

echo "=== GET /health ==="
curl -s http://$NODE_IP:30100/health
echo ""
echo ""
echo "=== GET /v1/models ==="
curl -s http://$NODE_IP:30100/v1/models | python3 -m json.tool
```

### Step 2: A Chat Completion

This is a normal OpenAI chat request: a list of `messages`, each with a `role` (`system`, `user` or `assistant`) and `content`. `max_tokens` caps the length of the answer.

In the response, look at:
- `choices[0].message.content`: the answer
- `finish_reason`: `stop` means the model ended its answer by itself; `length` means it hit `max_tokens`
- `usage`: how many tokens the prompt and the answer used. The prompt is longer than your message because the model's **chat template** wraps every message in special tokens (a role header such as `user`, and an end-of-message marker) and adds an empty system message.

```bash
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

curl -s http://$NODE_IP:30100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
    "messages": [{"role": "user", "content": "In two sentences, what does a GPU do?"}],
    "max_tokens": 100
  }' | python3 -m json.tool
```

### Step 3: Streaming

With `"stream": true` the server sends each token as soon as it is generated, using **Server-Sent Events**: every `data:` line is a small JSON chunk whose `delta.content` holds the next piece of text, and `data: [DONE]` ends the stream. Chat apps use streaming so users see the answer appear right after the **time to first token**, instead of waiting for the whole answer.

```bash
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

curl -s -N http://$NODE_IP:30100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
    "messages": [{"role": "user", "content": "Write a haiku about Kubernetes."}],
    "max_tokens": 40,
    "stream": true
  }'
```

### Step 4: Sampling Parameters

At each step the model produces a probability for every possible next token, and **sampling parameters** decide how one is picked:
- `temperature: 0`: always take the most likely token (deterministic; repeated runs give the same text)
- higher `temperature` (for example `1.0`): sample more freely (more varied, more "creative")
- `top_p: 0.9`: only sample from the most likely tokens that together make up 90% of the probability

The cell sends the same prompt twice at each temperature. Compare the answers.

```bash
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

ask() {  # $1 = temperature
  curl -s http://$NODE_IP:30100/v1/chat/completions -H 'Content-Type: application/json' -d "{
      \"model\": \"nvidia/Llama-3.1-Nemotron-Nano-8B-v1\",
      \"messages\": [{\"role\": \"user\", \"content\": \"Suggest a name for a GPU-powered coffee shop. Reply with the name only.\"}],
      \"temperature\": $1, \"top_p\": 0.9, \"max_tokens\": 15
    }" | python3 -c 'import json,sys; print("   ", json.load(sys.stdin)["choices"][0]["message"]["content"].strip())'
}

echo "temperature 0.0 (deterministic):"; ask 0.0; ask 0.0
echo ""
echo "temperature 1.2 (creative):";      ask 1.2; ask 1.2
```

### Step 5: Use the OpenAI Python SDK

Because Dynamo is OpenAI-compatible, the official `openai` Python package works by pointing `base_url` at your frontend. The API key can be any string: this lab's endpoint has no authentication. In production you would put an API gateway with authentication in front of the frontend.

This model also has a **reasoning switch**, set with the system message:
- `detailed thinking off`: answer directly. With no system message at all, as in the earlier requests, the model also answers directly, but its model card recommends always setting the switch.
- `detailed thinking on`: *reason* step by step first, between `<think>` and `</think>`, then answer. That helps with problems that need several steps, but the reasoning can add hundreds or thousands of tokens to an answer.

Any other instruction, such as "answer with the amount only", goes in the user message. The model card also recommends different sampling settings for the two modes: greedy decoding (`temperature=0`) with reasoning off, and `temperature=0.6` with `top_p=0.95` with reasoning on.

The cell asks a classic trick question twice, once with each setting, and prints how many tokens the model generated, how long it took, the start of its reasoning (if any) and its answer (just the beginning and the end, if the answer is long). The second request takes 10-30 seconds.

```python
import subprocess
import sys
import time

try:
    from openai import OpenAI
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai"], check=True)
    from openai import OpenAI

node_ip = subprocess.run(
    ["kubectl", "get", "nodes", "-o", "jsonpath={.items[0].status.addresses[?(@.type=='InternalIP')].address}"],
    capture_output=True, text=True, check=True,
).stdout.strip()

client = OpenAI(base_url=f"http://{node_ip}:30100/v1", api_key="not-needed")


def ask(question, thinking):
    """Ask one question with the reasoning switch set to "on" or "off", and print what came back."""
    if thinking == "on":
        sampling = {"temperature": 0.6, "top_p": 0.95}   # the model card's settings for reasoning
    else:
        sampling = {"temperature": 0}                    # greedy: always the most likely token
    start = time.time()
    response = client.chat.completions.create(
        model="nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
        messages=[
            {"role": "system", "content": f"detailed thinking {thinking}"},
            {"role": "user", "content": question},
        ],
        max_tokens=3000,
        **sampling,
    )
    seconds = time.time() - start
    reasoning, _, answer = response.choices[0].message.content.rpartition("</think>")
    reasoning = reasoning.replace("<think>", "").strip()   # empty when the model answered directly
    print(f"detailed thinking {thinking}: {response.usage.completion_tokens} tokens in {seconds:.1f} s")
    if reasoning:
        print(f"   reasoning: {' '.join(reasoning.split())[:200]} ...")
    answer = " ".join(answer.split())
    if len(answer) > 400:   # a long answer: show its start and its end, where the final result usually is
        answer = answer[:150] + " ... " + answer[-250:]
    print(f"   answer:    {answer}")


QUESTION = ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
            "How much does the ball cost? Answer with the amount only.")
print(f"Question: {QUESTION}\n")
ask(QUESTION, "off")
print("")
ask(QUESTION, "on")
```

The correct answer is **\$0.05**: the bat then costs \$1.05, and \$1.05 + \$0.05 = \$1.10. Without reasoning, the model most likely answered **\$0.10**, the intuitive but wrong answer, in a fraction of a second. With reasoning, it worked through the arithmetic first and got it right (`\boxed{...}` is notation that math-trained models use to mark a final answer). Sometimes it also writes out its calculation after the reasoning, despite "amount only"; the final amount is then at the end. But it generated hundreds of tokens to get there, so that one request took far longer and used far more GPU time than a direct answer. That trade-off is why reasoning is a switch: applications turn it on only for questions that need it.

> 🎓 **Try it**: run the cell again. With reasoning on, the model samples (`temperature=0.6`), so its reasoning, its length and sometimes its answer change from run to run. Then try another classic: `QUESTION = "Sally has 3 brothers. Each of her brothers has 2 sisters. How many sisters does Sally have? Answer with the number only."` (the answer is 1).

---

## Section 5: See Disaggregation Happen

### Objectives
- Follow a single request through the frontend, prefill and decode logs
- Use worker metrics to confirm that both GPUs worked on every request and that KV cache moved between them

So far you have only seen the frontend answer. Let's prove that two GPUs shared the work.

### Step 1: Follow One Request Through the System

Every request gets an ID. The frontend returns it in the response (`"id": "chatcmpl-<request-id>"`) and every component writes it in its logs. The cell sends one request, searches each pod's logs for that ID, and prints each matching line as *time (with milliseconds), event, and the most useful fields*:
- **frontend**: `request received`, then two `route request completed` lines: the first when the **prefill** worker finished, the second when the **decode** worker finished. Each names the worker it used (`worker_id`). The final `request completed` line is a summary of the whole request: total time (`elapsed_ms`), token counts, time to first token (`ttft_ms`), average inter-token latency (`avg_itl_ms`), and which prefill and decode workers served it.
- **prefill**: received the request and completed it after only about 30 milliseconds: it only computes the KV cache of the prompt and the first token.
- **decode**: received the request right after prefill finished, pulled the KV cache from the prefill GPU with NIXL (not logged per request; Step 2 shows it in the metrics), generated the rest of the answer, and completed.

The workers' `instance_id` is the same number as the frontend's `worker_id`: that's how you match the lines up. `router_mode=RoundRobin` is the frontend's default way to pick a worker; with one worker of each kind there is nothing to choose yet. Lab 3 switches on the KV-aware router.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

RESPONSE=$(curl -s http://$NODE_IP:30100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "nvidia/Llama-3.1-Nemotron-Nano-8B-v1", "messages": [{"role": "user", "content": "Name three primary colors."}], "max_tokens": 30}')
REQUEST_ID=$(echo "$RESPONSE" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"].split("-", 1)[1])')
echo "Answer:     $(echo "$RESPONSE" | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])')"
echo "Request ID: $REQUEST_ID"
sleep 2

# Print each log line as: time (HH:MM:SS.milliseconds), event, and the fields worth reading
summarize() {
    while read -r line; do
        TIME=$(echo "$line" | cut -c12-23)
        EVENT=$(echo "$line" | grep -o -E 'route request completed|request received|request completed' | head -1)
        FIELDS=$(echo "$line" | grep -o -E '\b(router_mode|worker_id|instance_id|elapsed_ms|input_tokens|output_tokens|ttft_ms|avg_itl_ms|prefill_worker_id|decode_worker_id)=[^ ]+' | tr '\n' ' ')
        printf "  %s  %-24s %s\n" "$TIME" "$EVENT" "$FIELDS"
    done
}

for ROLE in frontend prefill decode; do
    POD=$(kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-component-type=$ROLE,nvidia.com/dynamo-graph-deployment-name=vllm-disagg -o jsonpath='{.items[0].metadata.name}')
    echo ""
    echo "━━ $ROLE: $POD ━━"
    kubectl logs $POD -n $NAMESPACE -c main --since=5m | sed 's/\x1b\[[0-9;]*m//g' | grep "$REQUEST_ID" | summarize
done
```

### Step 2: Read the Workers' Metrics

Every worker publishes counters on its **system port** (9090) at `/metrics`, in the Prometheus text format that Lab 2 builds on. Two of them prove disaggregation:
- `dynamo_component_requests_total{dynamo_endpoint="generate"}`: requests handled by this worker. Prefill and decode should have handled the **same** number of requests, because every request visits both.
- `vllm:nixl_xfer_time_seconds` and `vllm:nixl_bytes_transferred`: KV-cache transfers done with NIXL (count, total bytes, total time). The decode worker pulls the KV cache from the prefill worker, so the transfers appear on the decode side.

> 💡 Pod IPs (`10.1.x.x`) are reachable from this machine because the notebook runs on the Kubernetes node itself.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}

metric() {  # $1 = metrics text, $2 = regex for the metric line; prints the sum of matching values
  echo "$1" | grep -E "$2" | awk '{s += $NF} END {printf "%.0f", s}'
}

for ROLE in prefill decode; do
    POD_IP=$(kubectl get pods -n $NAMESPACE -l nvidia.com/dynamo-component-type=$ROLE,nvidia.com/dynamo-graph-deployment-name=vllm-disagg -o jsonpath='{.items[0].status.podIP}')
    M=$(curl -s http://$POD_IP:9090/metrics)
    REQS=$(metric "$M" '^dynamo_component_requests_total\{.*dynamo_endpoint="generate"')
    XFERS=$(metric "$M" '^vllm:nixl_xfer_time_seconds_count')
    BYTES=$(metric "$M" '^vllm:nixl_bytes_transferred_sum')
    XFER_MS=$(echo "$M" | grep -E '^vllm:nixl_xfer_time_seconds_sum' | awk '{s += $NF} END {printf "%.1f", s * 1000}')
    MB=$(awk -v b="$BYTES" 'BEGIN {printf "%.1f", b / 1e6}')
    PER_TRANSFER=$(awk -v n="$XFERS" -v b="$BYTES" -v ms="$XFER_MS" 'BEGIN {if (n > 0) printf "%.2f MB in %.1f ms", b / n / 1e6, ms / n; else printf "-"}')
    printf "%-8s requests handled: %-4s NIXL transfers: %-4s KV cache moved: %6s MB   average transfer: %s\n" \
        "$ROLE" "$REQS" "$XFERS" "$MB" "$PER_TRANSFER"
done

echo ""
echo "💡 Both workers handled the same requests: prefill built each KV cache, decode received it and generated the answer."
```

> 🎓 **Is disaggregation faster here?** Not necessarily, and that's an important lesson. On this single machine the two worker pods exchange the KV cache over the pod network, which moves only a few hundred MB per second. The short prompts you have sent so far have small KV caches that move quickly. The benchmarks in the next section use ~550-token prompts: with the FP8 KV cache, the KV cache of each one is about 38 MB, and moving it takes about 140 ms, while the prefill computation itself takes only about 50 ms. So most of the time to first token you'll measure is spent moving the KV cache from one pod to the other. That's why this lab stores the KV cache in FP8: when we tested with the default 16-bit KV cache (75 MB per prompt), the time to first token was about 1.6 times as long with one user (384 ms instead of 245 ms) and 2.3 times as long with 8 users (1.6 s instead of 0.7 s). Disaggregation pays off at scale: with large models, long prompts and many users, keeping big prefills from interrupting token generation (and sizing the prefill and decode pools separately) improves throughput and latency consistency. In production, NIXL moves the KV cache over NVLink or RDMA networking, which is much faster. In Lab 3 you'll run the same model *aggregated* and can compare the numbers.

---

## Section 6: Benchmark with AIPerf

### Objectives
- Install AIPerf, NVIDIA's open-source load generator for LLM endpoints
- Measure latency and throughput at low and high load, and explain the difference

### Metrics You'll See

| Metric | Meaning | Users feel it as... |
|--------|---------|---------------------|
| **TTFT** (time to first token) | Time from sending the request to receiving the first token. Dominated by queueing + prefill | "How long until the answer starts?" |
| **ITL** (inter-token latency) | Average time between consecutive tokens. Dominated by decode | "How fast is the text streaming?" |
| **Request latency** | Time for the complete answer | Total wait for the whole response |
| **Output token throughput** | Tokens per second generated across *all* users | How much work the deployment does (cost efficiency) |
| **Request throughput** | Completed requests per second | Capacity |

Each latency metric is reported as an average and as percentiles: **p50** (the median request), **p90** and **p99** (the slow tail that the unluckiest 10% and 1% of requests experience). Production targets are usually written as percentiles, for example "p90 TTFT below 500 ms".

### Step 1: Install AIPerf

This installs a pinned AIPerf version into the notebook's Python environment, which is also on the `PATH` of JupyterLab terminals.

```python
import subprocess
import sys

result = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aiperf==0.14.0"])
version = subprocess.run([sys.executable, "-m", "pip", "show", "aiperf"], capture_output=True, text=True).stdout
version = next((line.split(":", 1)[1].strip() for line in version.splitlines() if line.startswith("Version:")), None)
print(f"✅ AIPerf {version} installed" if result.returncode == 0 and version else "❌ AIPerf installation failed (see the error above)")
```

### Step 2: Run the Baseline Benchmark (One User at a Time)

> ⚠️ **Run benchmarks in a terminal, not in a notebook cell.** AIPerf draws a live dashboard and runs for a few minutes, which notebook cells don't handle well.

1. Open a terminal: **File → New → Terminal**
2. Paste and run:

```
cd ~/dynamo-grove-brev && resources/run-benchmark.sh baseline
```

This sends 50 requests **one at a time** (concurrency 1), each with a ~550-token prompt and a 150-token answer, and takes about 3 minutes. If the model ends an answer before 150 tokens, AIPerf prints an `OSL mismatch` warning (OSL = output sequence length). That's harmless: the results report the real lengths. With only one request in flight there's no queueing, so the numbers show the best-case latency of this deployment.

> 💡 **Expected messages in AIPerf's Application Logs panel.** Two kinds are harmless:
> - Yellow `GPU Telemetry: http://localhost:9400/metrics is not reachable` warnings, and later `Optional service 'gpu_telemetry_manager' ... missed heartbeats`. AIPerf looks for NVIDIA's GPU metrics exporter (DCGM exporter) on this machine's `localhost`, but here it runs inside Kubernetes, so AIPerf continues without GPU data. You'll see these GPU metrics in Prometheus and Grafana in Lab 2.
> - Red `ERROR` lines that mention `on_profiling_progress` and `active_app`. They come from a display bug in the dashboard of AIPerf 0.14.0, not from your deployment. Parts of the dashboard may stop updating, but the benchmark keeps running and its results are complete.

### Step 3: Run the High-Concurrency Benchmark

In the same terminal:

```
cd ~/dynamo-grove-brev && resources/run-benchmark.sh high
```

This keeps **8 requests in flight** at all times (200 requests in total) and takes about 1.5 minutes. Before you look at the results, predict what happens to TTFT, ITL and total output throughput compared with the baseline.

### Step 4: Compare the Runs

AIPerf saves every run under `artifacts/benchmarks/<mode>-<timestamp>/`: `profile_export_aiperf.json` holds the summary statistics, and `run-info.json` (written by the script) records which deployment and router mode were measured. This cell prints the latest run of each kind side by side. You'll reuse it in Lab 3.

```python
import glob
import json
import os

# Keep the latest run for each (deployment, router mode, benchmark mode) combination.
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
    print("No benchmark results yet: run resources/run-benchmark.sh in a terminal first (Steps 2 and 3).")
else:
    print(f"{'deployment':<17}{'router':<13}{'run':<10}{'TTFT avg':>10}{'TTFT p90':>10}{'ITL avg':>9}"
          f"{'latency avg':>13}{'output tok/s':>14}{'req/s':>7}")
    for (deployment, router, mode), (started, r) in sorted(latest.items(), key=lambda item: item[1][0]):
        print(f"{deployment:<17}{router:<13}{mode:<10}"
              f"{r['time_to_first_token']['avg']:>8.1f}ms{r['time_to_first_token']['p90']:>8.1f}ms"
              f"{r['inter_token_latency']['avg']:>7.2f}ms{r['request_latency']['avg']:>11.0f}ms"
              f"{r['output_token_throughput']['avg']:>14.0f}{r['request_throughput']['avg']:>7.2f}")
```

**How to read the comparison**
- **Throughput goes up a lot** with 8 concurrent requests: the GPUs process requests in *batches*, and a batch of 8 costs barely more per step than a batch of 1.
- **ITL goes up a little**: each decode step now does more work.
- **TTFT goes up**, but not because the prefill worker is overloaded: each prefill still takes only about 70 ms. With 8 requests in flight, several KV-cache transfers from the prefill pod to the decode pod run at the same time and share the pod network, so each transfer takes longer (about 240 ms instead of 140 ms when we tested) and each request waits longer for its first token. (In Lab 2 you'll measure each part of the TTFT with Prometheus.)
- This is the fundamental trade-off of LLM serving: **throughput (cost per token) versus latency (user experience)**. Dynamo's features (disaggregation, KV-aware routing, autoscaling with the Planner) are tools for getting more of both.

> 💡 **Optional**: `resources/run-benchmark.sh rate` sends a steady 4 requests per second instead of a fixed concurrency, which is closer to real traffic. In Lab 2 you'll run the same load as `high` for 2 minutes (`sustained` mode) and watch it live in Grafana.

---

## Troubleshooting

Run this cell for a quick health report of everything in the namespace.

```bash
export NAMESPACE=${NAMESPACE:-dynamo}

echo "=== DynamoGraphDeployments ==="
kubectl get dgd -n $NAMESPACE
echo ""
echo "=== Pods ==="
kubectl get pods -n $NAMESPACE -L nvidia.com/dynamo-component-type
echo ""
echo "=== Recent warnings ==="
kubectl get events -n $NAMESPACE --field-selector type=Warning --sort-by=.lastTimestamp 2>/dev/null | tail -10
```

### Common Problems

| Symptom | Likely cause | What to do |
|---------|--------------|------------|
| Pod stuck in `Pending` | No free GPU (an old deployment still holds one) | `kubectl describe pod <pod> -n dynamo` and read *Events*. List GPU pods with `kubectl get pods -A -o wide`, delete old deployments with `kubectl delete dgd <name> -n dynamo` |
| Pod in `ContainerCreating` for minutes | Large image being pulled | Wait; `kubectl describe pod <pod> -n dynamo` shows `Pulling image` |
| Pod in `CrashLoopBackOff` or `RESTARTS` > 0 | The worker process exited | `kubectl logs <pod> -n dynamo --previous` shows the logs of the crashed run |
| `READY 0/1` for more than 5 minutes | The worker is still loading, or is unhealthy | `kubectl logs -f <pod> -n dynamo` |
| `curl: (7) Failed to connect ... 30100` | NodePort service missing or frontend not ready | Re-run Section 3 Step 6; check `kubectl get endpointslices -n dynamo` |
| `{"error": ... "model not found"}` | No worker has registered the model yet | Wait for Ready; check `curl http://$NODE_IP:30100/v1/models` |
| `kubectl apply` rejected with a webhook error | The operator's validation caught a mistake in the manifest | Read the message: it names the field that's wrong |

**Useful commands**

```
kubectl get pods -n dynamo                                      # status of everything
kubectl describe dgd vllm-disagg -n dynamo                      # deployment status and events
kubectl logs -f <pod-name> -n dynamo                            # live logs of a pod
kubectl logs <pod-name> -n dynamo --previous                    # logs of the previous (crashed) container
kubectl logs -n dynamo -l app.kubernetes.io/name=dynamo-operator --tail=50   # operator logs
k9s -n dynamo                                                   # terminal UI for Kubernetes (press ? for help, :q to quit)
```

---

## Summary

### What You Learned
- ✅ Prefill is compute-bound and decides TTFT; decode is memory-bound and decides ITL
- ✅ The KV cache is the per-request working memory that disaggregated serving moves between GPUs with NIXL
- ✅ The Dynamo operator turns one `DynamoGraphDeployment` into pods, services and discovery records
- ✅ Dynamo 1.7 needs no etcd or NATS: discovery uses the Kubernetes API and requests use direct TCP
- ✅ The frontend is OpenAI-compatible: curl and the OpenAI SDK work unchanged
- ✅ Logs and metrics prove each request visited both the prefill and the decode GPU
- ✅ Load testing shows the throughput-versus-latency trade-off

### Next Steps
- **Lab 2: Monitoring and Observability.** Keep this deployment running! You'll connect it to Prometheus and Grafana and watch these metrics live.
- **Lab 3: KV-Aware Routing.** Run two identical workers behind Dynamo's cache-aware router.

---

## Appendix: Cleanup

> ⚠️ **Don't run this during the workshop.** Lab 2 uses this deployment, and Lab 3 removes it for you when it needs the GPUs.

```
# Remove the Lab 1 deployment and its NodePort service (frees both GPUs)
kubectl delete dgd vllm-disagg -n dynamo
kubectl delete svc vllm-frontend-nodeport -n dynamo

# Remove everything, including the Dynamo platform (only when you're done with ALL labs)
helm uninstall dynamo-platform -n dynamo
kubectl delete namespace dynamo
```
