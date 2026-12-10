# Workshop Resources

Helper files used by the labs. Students don't need to open these files: the notebooks call them, and each lab explains what they do.

| File | Used in | What it is |
|------|---------|------------|
| `run-benchmark.sh` | Labs 1, 2, 3 | Runs an [AIPerf](https://github.com/ai-dynamo/aiperf) load test against the current deployment (see below) |
| `dashboards/dynamo-dashboard.json` | Lab 2 | The official **Dynamo Dashboard**: request rate, TTFT, ITL, KV cache usage, GPU metrics |
| `dashboards/dynamo-disagg-dashboard.json` | Lab 2 | The official **Dynamo Disaggregated Analysis** dashboard: prefill vs decode workers, KV transfer (NIXL) |
| `images/*.png` | Labs 1, 3 | Small sample pictures for the multimodal requests, bundled so the labs don't depend on external URLs |
| `images/make-images.py` | Authors | Regenerates the sample pictures (needs Pillow) |
| `sync-notebooks.sh` | Authors | Regenerates the `.ipynb` notebooks from the `.md` sources |
| `NOTEBOOK-WORKFLOW.md` | Authors | How the labs are written and edited |
| `QUICK-REFERENCE.md` | Everyone | Command cheat sheet for the workshop |
| `.jupytext.toml` | Authors | Jupytext settings for markdown files in this folder |

## `run-benchmark.sh`

```bash
resources/run-benchmark.sh baseline   # or: high | rate | sustained | prefix
```

It sends OpenAI-style chat requests to the frontend NodePort (`http://<node-ip>:30100`) and saves the results under `artifacts/benchmarks/<mode>-<timestamp>/`.

| Mode | Load pattern | Used for |
|------|--------------|----------|
| `baseline` | 1 request at a time, 100 requests | Latency of a single user (Lab 1) |
| `high` | 8 requests at a time, 200 requests | Behavior under load (Labs 1 and 2) |
| `rate` | 4 new requests per second, 200 requests | Fixed arrival rate, like real traffic |
| `sustained` | 8 requests at a time for 2 minutes | Long enough to watch in Grafana and to trigger an alert (Lab 2) |
| `prefix` | 8 at a time, 800 requests; each starts with one of 199 shared 2,000-token prefixes | Prefix caching and KV-aware routing (Lab 3) |

`baseline`, `high`, `rate` and `sustained` use random 550-token prompts and ask for 150-token answers. In `prefix` mode, each request is one of 199 shared 2,000-token "documents" followed by a 100-token question, and asks for a 100-token answer. The model can end an answer before the requested length (a few percent of the answers do here); AIPerf then logs an `OSL mismatch` warning, which is expected.

Two other kinds of messages in AIPerf's log panel are harmless too. `GPU Telemetry: http://localhost:9400/metrics is not reachable` (and later `gpu_telemetry_manager ... missed heartbeats`) means AIPerf found no DCGM exporter on `localhost`: here it runs inside Kubernetes, and Lab 2 reads its GPU metrics through Prometheus. Red `ERROR` lines that mention `on_profiling_progress` and `active_app` come from a display bug in the dashboard of AIPerf 0.14.0. Parts of the dashboard may stop updating, but the benchmark and its results are unaffected.

Next to AIPerf's own `profile_export_aiperf.json`, the script writes `run-info.json`, which records which deployment and router mode were measured. Labs 1 and 3 use it to print results side by side. Every run uses a new random seed, so new prompts: the workers keep the KV cache of earlier prompts (prefix caching), and re-sending the same prompts would make a later run look faster than it really is. The seed is saved in `run-info.json`; to repeat a run exactly, pass it back with `SEED=<seed> resources/run-benchmark.sh <mode>`.

Environment variables you can override: `NAMESPACE` (default `dynamo`) and `MODEL` (default `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`). Run it from a JupyterLab terminal, not a notebook cell: AIPerf draws a live dashboard and runs for a few minutes.

AIPerf itself is installed by Lab 1 (Section 6, Step 1) with `uv tool install aiperf==0.14.0`, which gives it its own Python environment and puts the `aiperf` command in `~/.local/bin`; the script adds that folder to its `PATH`.

## Dashboards

Both dashboards come from the Dynamo v1.7.1 repository ([`deploy/observability/`](https://github.com/ai-dynamo/dynamo/tree/v1.7.1/deploy/observability)), extracted from `grafana-dynamo-dashboard-configmap.yaml` and `grafana-disagg-dashboard-configmap.yaml`, with small workshop changes:
- **Dynamo Dashboard**: refreshes every 10 seconds and shows the last 15 minutes (upstream: no refresh, last 24 hours)
- **Disaggregated Analysis**: the namespace variable defaults to `dynamo`

Lab 2 loads them into Grafana as ConfigMaps labeled `grafana_dashboard=1`; Grafana's sidecar picks up any ConfigMap with that label.

## Updating to a New Dynamo Release

The Dynamo version is set in one variable, `RELEASE_VERSION`, which selects both the Helm chart and the `vllm-runtime` container image:
1. Change the default in `oneshot.sh` and in the first cell of each lab that sets it (`grep -n 'RELEASE_VERSION:-' oneshot.sh 0*.md`).
2. Read the release notes for changes to the `DynamoGraphDeployment` format, metric names and router flags. Compare the lab manifests with the upstream examples in `examples/backends/vllm/deploy/`.
3. Refresh the dashboards from `deploy/observability/` and re-apply the changes listed above.
4. Regenerate the notebooks (`resources/sync-notebooks.sh`) and run all three labs end to end on a fresh instance.
