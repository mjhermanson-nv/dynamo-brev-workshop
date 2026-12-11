# Dynamo on Brev: Hands-On Workshop

Three hands-on Jupyter labs that take you from an empty Kubernetes cluster to a monitored, multi-GPU LLM service built with **[NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) 1.7.1**. The labs run on a [Brev](https://brev.nvidia.com) GPU instance that comes with Kubernetes, the NVIDIA GPU Operator, Prometheus and Grafana already set up.

The labs are written for engineers who are new to LLM serving: every step explains *what* it does and *why*, and every lab ends with troubleshooting tips and a summary.

## 📚 Labs

| Lab | Notebook | Duration | What you'll do |
|-----|----------|----------|----------------|
| **1. Deploy disaggregated serving** | `01-dynamo-deployment-guide.ipynb` | ~90 min | Learn prefill, decode and the KV cache; install the Dynamo platform with Helm; deploy NVIDIA's multimodal **Nemotron 3.5 Bolt** with separate **prefill and decode workers** on two GPUs; call the OpenAI-compatible API with curl and the OpenAI SDK, with pictures and with "thinking" turned on; see how sliding-window attention and KV sharing keep its KV cache small, and measure the KV cache that moves between the GPUs; benchmark with AIPerf |
| **2. Monitoring and observability** | `02-monitoring-and-observability.ipynb` | ~50 min | See how Prometheus scrapes Dynamo (PodMonitors, labels); query TTFT, ITL, throughput and GPU metrics with PromQL; break down where an image request's time goes; load the official Dynamo Grafana dashboards and watch a load test live; rebuild a request's timeline from logs; create an alerting rule |
| **3. KV-aware routing** | `03-kv-aware-routing.ipynb` | ~75 min | Run two identical workers behind Dynamo's **KV-aware router**; see prefix caching (and what a sliding window changes), KV events and the router's cost decisions; compare against round-robin with a controlled experiment and under load; keep follow-up questions about a picture on one worker with **session affinity** |

Plan for about 3.5 hours plus breaks. The labs build on each other: Lab 2 monitors the Lab 1 deployment, and Lab 3 replaces it.

## 🖥️ The Environment

| Component | Version / details |
|-----------|-------------------|
| GPUs | 2 × NVIDIA GPU (tested on 2 × L40S 48 GB) |
| Kubernetes | MicroK8s, single node, with the NVIDIA GPU Operator (device plugin, DCGM exporter) |
| Dynamo | 1.7.1: `dynamo-platform` Helm chart and `nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.1` (vLLM backend) |
| Model | [`nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16): a small multimodal model (text, pictures and audio; the labs use text and pictures). About 5.1 billion parameters, of which about 2 billion are used for computation ("E2B" = effective 2B), ~10 GB in BF16, public and ungated. Licensed under OpenMDW-1.1 (see the model card) |
| Monitoring | kube-prometheus-stack (Prometheus, Grafana, Alertmanager), Grafana read-only without login |
| Benchmarking | [AIPerf](https://github.com/ai-dynamo/aiperf) 0.14.0 |

**No NGC API key or Hugging Face token is needed**: Dynamo's container images and Helm charts are public, and so is the model.

### What `oneshot.sh` sets up

When the Brev instance is created, `oneshot.sh` prepares everything the labs need (about 5-10 minutes after the instance boots). It is idempotent, so it is safe to run again:
- MicroK8s with DNS, storage and Helm; the NVIDIA GPU Operator, configured for the instance's driver
- kube-prometheus-stack with a Grafana port-forward on port 30080 for the Brev secure link, and GPU metrics (DCGM) wired into Prometheus
- Command-line tools: `kubectl`, `helm`, `k9s` (a terminal UI for Kubernetes) and `uv` (JupyterLab itself comes with the Brev instance)
- A pre-pulled Dynamo runtime image and a pre-downloaded model, so the labs don't wait on large downloads
- A final check that Kubernetes can schedule the GPUs

## 🚀 Getting Started

1. Deploy the workshop launchable on Brev (your instructor will share the link) and wait until the instance is **Running** and the setup has finished.
2. In the Brev console, open **JupyterLab** for your instance.
3. In JupyterLab, open `01-dynamo-deployment-guide.ipynb` and run the cells from top to bottom (**Shift+Enter**).
4. Grafana is used from Lab 2 on. Its link is printed in Lab 2, and you can also find it in the Brev console under **Access → Using Secure Links** (port 30080).

## 👩‍🏫 Notes for Instructors

**Before the session**, on each instance (or a sample of them), open a JupyterLab terminal and check:

```bash
kubectl get nodes                                                          # STATUS Ready
kubectl get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}'; echo   # 2
kubectl get pods -n monitoring                                             # all Running
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:30080/api/health # 200
```

**Timing.** The slowest steps are the first model deployment in Lab 1 (2-4 minutes) and the AIPerf runs (1-2 minutes each). The benchmarks run in a terminal, so students can read ahead while they run.

**Where students get stuck**
- Running cells out of order. Every bash cell sets its own defaults, but Python cells depend on earlier Python cells in the same lab.
- Lab 3 needs both GPUs: its first section deletes the Lab 1 deployment. If worker pods stay `Pending`, the Lab 1 pods still hold the GPUs.
- Grafana is read-only. Viewers can change time ranges and variables but cannot edit panels or use Explore; the PromQL exercises run in the notebook instead.

**Resetting a student's environment**: each lab ends with a cleanup appendix. To start over completely: `kubectl delete dgd --all -n dynamo`, `helm uninstall dynamo-platform -n dynamo`, `kubectl delete namespace dynamo`.

## 📁 Repository Structure

```
dynamo-brev-workshop/
├── 01-dynamo-deployment-guide.md/.ipynb       # Lab 1: disaggregated serving
├── 02-monitoring-and-observability.md/.ipynb  # Lab 2: Prometheus, Grafana, alerts
├── 03-kv-aware-routing.md/.ipynb              # Lab 3: KV-aware routing
├── oneshot.sh                                 # Instance setup (run by the Brev launchable)
├── resources/
│   ├── dashboards/                            # Official Dynamo Grafana dashboards (used in Lab 2)
│   ├── images/                                # Sample pictures for the multimodal requests (Labs 1 and 3)
│   ├── run-benchmark.sh                       # AIPerf wrapper: baseline | high | rate | sustained | prefix
│   ├── sync-notebooks.sh                      # Regenerates the .ipynb files from the .md sources
│   ├── QUICK-REFERENCE.md                     # Command cheat sheet for the workshop
│   ├── NOTEBOOK-WORKFLOW.md                   # How to edit the labs
│   └── README.md                              # About the resources
└── artifacts/                                 # Created by the labs: manifests, benchmark results (gitignored)
```

## ✏️ Editing the Labs

The **`.md` files are the source**; the `.ipynb` notebooks are generated from them with [Jupytext](https://jupytext.readthedocs.io). Edit the markdown, then regenerate and commit both:

```bash
resources/sync-notebooks.sh
git add 0*-*.md 0*-*.ipynb
```

See [resources/NOTEBOOK-WORKFLOW.md](resources/NOTEBOOK-WORKFLOW.md) for the conventions (bash cells, Python cells, expected outputs).

## 🔧 Troubleshooting

Each lab has a troubleshooting section for its own steps. For the environment itself:

| Problem | What to check |
|---------|---------------|
| `kubectl` can't reach the cluster | `sudo microk8s status --wait-ready`. The setup script's output is in `~/.lifecycle-script-ls-*.log` |
| Kubernetes reports 0 GPUs | `kubectl get pods -n gpu-operator-resources`: all pods should be Running or Completed. Re-running `bash ~/dynamo-brev-workshop/oneshot.sh` as `ubuntu`, the way the launchable runs it (it's safe to run again), fixes most setup problems |
| Grafana link doesn't open | `sudo systemctl restart grafana-portforward`, then `curl http://localhost:30080/api/health` |
| JupyterLab is not reachable | Restart it from the Brev console |

## 📖 Further Reading

- Dynamo documentation: https://docs.nvidia.com/dynamo/latest/
- Dynamo 1.7.1 release: https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.1
- Dynamo Kubernetes examples for vLLM: https://github.com/ai-dynamo/dynamo/tree/v1.7.1/examples/backends/vllm/deploy
- AIPerf: https://github.com/ai-dynamo/aiperf
- Brev documentation: https://docs.nvidia.com/brev/latest/
