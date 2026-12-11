# Workshop Quick Reference

Commands you'll use throughout the labs. Run them in a JupyterLab terminal (**File → New → Terminal**). Everything the labs deploy lives in the Kubernetes namespace `dynamo`.

## Where things are

| What | Address |
|------|---------|
| Dynamo frontend (OpenAI-compatible API) | `http://$NODE_IP:30100` (NodePort, created in Lab 1) |
| Grafana | The Brev secure link for port 30080 (Lab 2 prints it), or `http://$NODE_IP:31080` from the instance |
| Prometheus | Inside the cluster only: `http://$(kubectl get svc kube-prometheus-stack-prometheus -n monitoring -o jsonpath='{.spec.clusterIP}'):9090` |
| Lab outputs (manifests, benchmark results) | `~/dynamo-brev-workshop/artifacts/` |

```bash
# The node's IP address, used in most commands below
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
```

## Deployments and pods

```bash
kubectl get dgd -n dynamo                               # DynamoGraphDeployments and whether they are Ready
kubectl get pods -n dynamo -L nvidia.com/dynamo-component-type   # pods with their role (frontend, prefill, decode, worker)
kubectl describe pod <pod> -n dynamo                    # why is a pod Pending or restarting? Read "Events" at the bottom
kubectl get events -n dynamo --sort-by=.lastTimestamp | tail -20
```

## Logs

```bash
kubectl logs -n dynamo -l nvidia.com/dynamo-component-type=frontend --tail=50   # frontend (router decisions)
kubectl logs -n dynamo -l nvidia.com/dynamo-component-type=decode --tail=50     # decode worker (Lab 1)
kubectl logs -n dynamo -l nvidia.com/dynamo-component-type=prefill --tail=50    # prefill worker (Lab 1)
kubectl logs -n dynamo -l nvidia.com/dynamo-component-type=worker --tail=50 --prefix   # both workers (Lab 3)
kubectl logs -n dynamo <pod> -f                         # follow one pod live (Ctrl+C to stop)
```

## Talking to the model

```bash
curl -s http://$NODE_IP:30100/health
curl -s http://$NODE_IP:30100/v1/models
curl -s http://$NODE_IP:30100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
  "messages": [{"role": "user", "content": "What is a KV cache? One sentence."}],
  "max_tokens": 60
}'
```

## Metrics

```bash
curl -s http://$NODE_IP:30100/metrics | grep '^dynamo_frontend_requests_total'    # frontend metrics
POD_IP=$(kubectl get pods -n dynamo -l nvidia.com/dynamo-component-type=decode -o jsonpath='{.items[0].status.podIP}')
curl -s http://$POD_IP:9090/metrics | grep -E '^vllm:num_requests_(running|waiting)'   # worker + vLLM metrics
```

## Benchmarks

```bash
cd ~/dynamo-brev-workshop
resources/run-benchmark.sh baseline   # 1 request at a time
resources/run-benchmark.sh high       # 8 at a time
resources/run-benchmark.sh rate       # 4 new requests per second
resources/run-benchmark.sh sustained  # 8 at a time for 2 minutes (watch it in Grafana)
resources/run-benchmark.sh prefix     # shared document prefixes (Lab 3)
```

## GPUs

```bash
nvidia-smi                                                   # GPU memory and utilization, per process
kubectl describe node | grep -A8 'Allocated resources'       # how many GPUs Kubernetes has handed out
kubectl get pods -n gpu-operator-resources                   # GPU Operator components (all Running or Completed)
```

## Cleaning up

```bash
kubectl delete dgd vllm-disagg -n dynamo        # Lab 1 deployment (frees both GPUs)
kubectl delete dgd vllm-agg-router -n dynamo    # Lab 3 deployment
helm uninstall dynamo-platform -n dynamo        # the Dynamo operator (only when you're completely done)
```

## Editing the labs (authors)

```bash
resources/sync-notebooks.sh        # regenerate all .ipynb files from the .md sources
```

See [NOTEBOOK-WORKFLOW.md](NOTEBOOK-WORKFLOW.md).
