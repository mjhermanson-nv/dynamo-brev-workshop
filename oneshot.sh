#!/bin/bash
# =============================================================================
# Dynamo on Brev - Idempotent cluster setup (NVIDIA Dynamo 1.7.1 workshop)
#
# Intended for Brev oncreate lifecycle (curl | bash), often as root.
# Safe to re-run: each step checks before acting.
#
# What this prepares (the labs install Dynamo itself):
#   - single-node microk8s with the NVIDIA GPU operator
#   - kubectl, helm, k9s, uv
#   - local-path storage, Prometheus + Grafana (with GPU metrics from DCGM)
#   - a warm Hugging Face model cache and the Dynamo vLLM runtime image
#
# Idempotency / failure-hardening ideas adapted from woodgaines
# (https://github.com/mjhermanson-nv/dynamo-brev-workshop/pull/1).
# =============================================================================

set -euo pipefail

# --- Colors / step helpers ---------------------------------------------------
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

step_num=0

# Print a numbered step banner.
# Input: human-readable step title
step() {
    step_num=$((step_num + 1))
    echo ""
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}  Step $step_num: $1${NC}"
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# Echo then run a command (so logs show what executed).
# Input: command + args
run() {
    echo -e "${YELLOW}  ▶ $*${NC}"
    "$@"
}

# Mark a step as already satisfied.
# Input: short reason string
skip() {
    echo -e "${GREEN}  ✓ Already done: $1${NC}"
}

# Fail the script if a check command exits non-zero.
# Input: $1 description, $2 shell expression to evaluate
validate() {
    echo -e "${YELLOW}  🔍 Validating: $1${NC}"
    if eval "$2"; then
        echo -e "${GREEN}  ✓ Validated${NC}"
    else
        echo -e "${RED}  ✗ Validation failed: $1${NC}"
        exit 1
    fi
}

# When lifecycle runs as root, chown paths back to the Brev user.
# Input: one or more filesystem paths
fix_owner() {
    if [ "$(id -u)" -eq 0 ]; then
        chown -R "$USER:$USER" "$@"
    fi
}

# Detect Brev user (handles ubuntu, nvidia, shadeform, etc.)
# Returns: username on stdout
detect_brev_user() {
    if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ]; then
        echo "$SUDO_USER"
        return
    fi
    for user_home in /home/*; do
        username=$(basename "$user_home")
        [ "$username" = "launchpad" ] && continue
        if ls "$user_home"/.lifecycle-script-ls-*.log 2>/dev/null | grep -q . || \
           [ -f "$user_home/.verb-setup.log" ] || \
           { [ -L "$user_home/.cache" ] && [ "$(readlink "$user_home/.cache")" = "/ephemeral/cache" ]; }; then
            echo "$username"
            return
        fi
    done
    [ -d "/home/nvidia" ] && echo "nvidia" && return
    [ -d "/home/ubuntu" ] && echo "ubuntu" && return
    echo "ubuntu"
}

# Brev oncreate often invokes this as root; remap HOME/USER to the instance user
# so kubeconfig and shell rc updates land in the right place.
if [ "$(id -u)" -eq 0 ] || [ "${USER:-}" = "root" ]; then
    DETECTED_USER=$(detect_brev_user)
    export USER="$DETECTED_USER"
    export HOME="/home/$DETECTED_USER"
fi

export RELEASE_VERSION="${RELEASE_VERSION:-1.7.1}"
export NAMESPACE="${NAMESPACE:-dynamo}"
export CACHE_PATH="${CACHE_PATH:-/data/huggingface-cache}"
# Model and runtime image used by the labs; pre-fetched at the end of setup.
export WORKSHOP_MODEL="${WORKSHOP_MODEL:-nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16}"
export DYNAMO_RUNTIME_IMAGE="${DYNAMO_RUNTIME_IMAGE:-nvcr.io/nvidia/ai-dynamo/vllm-runtime:${RELEASE_VERSION}}"

echo "☸️  Setting up Kubernetes with Dynamo..."
echo "User: $USER  HOME: $HOME"

# The workshop repo was renamed from dynamo-grove-brev to dynamo-brev-workshop (December 2026).
# Brev clones the repo into a folder named after its URL, so a launchable that still uses the old
# URL (GitHub redirects it) puts the repo in ~/dynamo-grove-brev, while the labs use
# ~/dynamo-brev-workshop. Link the new name to the old folder so the labs work either way.
if [ -d "$HOME/dynamo-grove-brev" ] && [ ! -e "$HOME/dynamo-brev-workshop" ]; then
    run ln -s dynamo-grove-brev "$HOME/dynamo-brev-workshop"
    if [ "$(id -u)" -eq 0 ]; then chown -h "$USER:$USER" "$HOME/dynamo-brev-workshop"; fi
fi

# =============================================================================
# Step 1: microk8s
# =============================================================================
step "Install microk8s"

if snap list microk8s &>/dev/null; then
    skip "microk8s is installed"
else
    run sudo snap install microk8s --classic
fi

if ! groups "$USER" | grep -q microk8s; then
    run sudo usermod -a -G microk8s "$USER"
else
    skip "$USER is in microk8s group"
fi

# Brev bootstrap sometimes writes disabled_plugins = ["cri"] into containerd
# configs. That URI is invalid on current containerd and prevents microk8s from
# becoming ready. Strip it if present, then restart containerd only when needed.
if grep -q 'disabled_plugins.*"cri"' /var/snap/microk8s/*/args/containerd.toml 2>/dev/null || \
   grep -q 'disabled_plugins.*"cri"' /var/snap/microk8s/*/args/containerd-template.toml 2>/dev/null; then
    echo -e "${YELLOW}  ⚠ Fixing corrupted containerd config (removing invalid 'cri' plugin entry)${NC}"
    sudo sed -i '/disabled_plugins.*cri/d' /var/snap/microk8s/*/args/containerd.toml 2>/dev/null || true
    sudo sed -i '/disabled_plugins.*cri/d' /var/snap/microk8s/*/args/containerd-template.toml 2>/dev/null || true
    if [ -f /etc/containerd/config.toml ] && grep -q 'disabled_plugins.*"cri"' /etc/containerd/config.toml; then
        sudo bash -c 'echo "version = 2" > /etc/containerd/config.toml'
    fi
    sudo systemctl reset-failed snap.microk8s.daemon-containerd 2>/dev/null || true
    sudo systemctl restart snap.microk8s.daemon-containerd
    sleep 5
fi

echo -e "${YELLOW}  ▶ sudo microk8s status --wait-ready${NC}"
sudo microk8s status --wait-ready
validate "microk8s is running" "sudo microk8s status | grep -q 'microk8s is running'"

# =============================================================================
# Step 2: addons (dns + nvidia; skip Kubernetes Dashboard)
# Dashboard is deprecated upstream, not used by the labs, and the wait path on
# main broke when microk8s moved it out of kube-system.
# =============================================================================
step "Enable microk8s addons (dns, nvidia)"

if sudo microk8s status --addon dns 2>&1 | grep -q "enabled"; then
    skip "dns addon enabled"
else
    run sudo microk8s enable dns
fi

if sudo microk8s status --addon nvidia 2>&1 | grep -q "enabled"; then
    skip "nvidia addon enabled"
else
    run sudo microk8s enable nvidia
fi

validate "dns addon enabled" "sudo microk8s status --addon dns 2>&1 | grep -q 'enabled'"
validate "nvidia addon enabled" "sudo microk8s status --addon nvidia 2>&1 | grep -q 'enabled'"

# GPU operator compatibility settings.
# With the GPU operator bundled in the microk8s nvidia addon (v25.10) and the
# 565.x host driver on Brev images, the default container-toolkit setup (CDI mode,
# toolkit 1.18.0) crashes in libnvidia-sandboxutils, so the device plugin never
# advertises nvidia.com/gpu and every GPU pod stays Pending. Legacy runtime mode
# without CDI, on toolkit v1.18.2, works. The operator rolls the toolkit
# DaemonSet when the ClusterPolicy changes; GPU readiness is checked in the final step.
MK="sudo microk8s kubectl"
echo -e "${YELLOW}  ▶ Waiting for the GPU operator ClusterPolicy...${NC}"
CP_NAME=""
for i in $(seq 1 60); do
    CP_NAME=$($MK get clusterpolicy -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
    [ -n "$CP_NAME" ] && break
    sleep 5
done
if [ -z "$CP_NAME" ]; then
    echo -e "${RED}  ✗ No ClusterPolicy found; is the GPU operator installed? (sudo microk8s kubectl get pods -A | grep gpu)${NC}"
    exit 1
fi

CP_CHANGED=0
if [ "$($MK get clusterpolicy "$CP_NAME" -o jsonpath='{.spec.cdi.enabled}')" != "false" ]; then
    run $MK patch clusterpolicy "$CP_NAME" --type merge -p '{"spec":{"cdi":{"enabled":false}}}'
    CP_CHANGED=1
fi
if [ "$($MK get clusterpolicy "$CP_NAME" -o jsonpath='{.spec.toolkit.version}')" != "v1.18.2" ]; then
    run $MK patch clusterpolicy "$CP_NAME" --type merge -p '{"spec":{"toolkit":{"version":"v1.18.2"}}}'
    CP_CHANGED=1
fi
if [ "$($MK get clusterpolicy "$CP_NAME" -o jsonpath='{.spec.toolkit.env[?(@.name=="NVIDIA_CONTAINER_RUNTIME_MODE")].value}')" != "legacy" ]; then
    if [ -n "$($MK get clusterpolicy "$CP_NAME" -o jsonpath='{.spec.toolkit.env}')" ]; then
        run $MK patch clusterpolicy "$CP_NAME" --type json \
            -p '[{"op":"add","path":"/spec/toolkit/env/-","value":{"name":"NVIDIA_CONTAINER_RUNTIME_MODE","value":"legacy"}}]'
    else
        run $MK patch clusterpolicy "$CP_NAME" --type json \
            -p '[{"op":"add","path":"/spec/toolkit/env","value":[{"name":"NVIDIA_CONTAINER_RUNTIME_MODE","value":"legacy"}]}]'
    fi
    CP_CHANGED=1
fi
if [ "$CP_CHANGED" -eq 1 ]; then
    # Restart the pods that cache a failed toolkit check so they re-validate promptly.
    $MK delete pod -n gpu-operator-resources -l app=nvidia-operator-validator --wait=false 2>/dev/null || true
    $MK delete pod -n gpu-operator-resources -l app=nvidia-device-plugin-daemonset --wait=false 2>/dev/null || true
    echo -e "${GREEN}  ✓ GPU operator settings applied (rollout continues in the background)${NC}"
else
    skip "GPU operator settings already applied"
fi

# =============================================================================
# Step 3: kubeconfig (always refresh so partial runs do not leave a stale file)
# =============================================================================
step "Configure kubeconfig"

mkdir -p "$HOME/.kube"
echo -e "${YELLOW}  ▶ sudo microk8s config > ~/.kube/config${NC}"
sudo microk8s config > "$HOME/.kube/config"
chmod 600 "$HOME/.kube/config"
fix_owner "$HOME/.kube"

export KUBECONFIG="$HOME/.kube/config"

for shell_config in "$HOME/.bashrc" "$HOME/.zshrc"; do
    if [ -f "$shell_config" ] && ! grep -q "KUBECONFIG.*kube/config" "$shell_config"; then
        {
            echo ""
            echo "# Kubernetes config"
            echo 'export KUBECONFIG=$HOME/.kube/config'
        } >> "$shell_config"
        fix_owner "$shell_config"
    fi
done

# Retry for up to 60s — nvidia GPU operator install can briefly churn the API server,
# and standalone kubectl isn't installed until Step 6 so fall back to microk8s kubectl.
echo -e "${YELLOW}  🔍 Validating: cluster reachable (retrying up to 60s)${NC}"
CLUSTER_OK=0
for i in $(seq 1 12); do
    if kubectl cluster-info &>/dev/null 2>&1 || sudo microk8s kubectl cluster-info &>/dev/null 2>&1; then
        echo -e "${GREEN}  ✓ Validated${NC}"
        CLUSTER_OK=1
        break
    fi
    echo -e "${YELLOW}  ⏳ API server not ready yet, retrying ($i/12)...${NC}"
    sleep 5
done
if [ "$CLUSTER_OK" -eq 0 ]; then
    echo -e "${RED}  ✗ Validation failed: cluster reachable${NC}"
    exit 1
fi

# =============================================================================
# Step 4: Dynamo env vars
# =============================================================================
step "Set Dynamo environment variables"

for shell_config in "$HOME/.bashrc" "$HOME/.zshrc"; do
    [ -f "$shell_config" ] || continue
    if grep -q '^export RELEASE_VERSION=' "$shell_config"; then
        # Refresh the version so re-runs (or older images) pick up the current release.
        sed -i "s/^export RELEASE_VERSION=.*/export RELEASE_VERSION=\"${RELEASE_VERSION}\"/" "$shell_config"
        skip "Dynamo vars already in $(basename "$shell_config") (RELEASE_VERSION=${RELEASE_VERSION})"
    else
        cat >> "$shell_config" <<DYNAMO_ENV

# NVIDIA Dynamo configuration
export RELEASE_VERSION="${RELEASE_VERSION}"
export NAMESPACE="${NAMESPACE}"
export CACHE_PATH="${CACHE_PATH}"
DYNAMO_ENV
    fi
    fix_owner "$shell_config"
done

validate "RELEASE_VERSION is set" '[ -n "$RELEASE_VERSION" ]'

# =============================================================================
# Step 5: Hugging Face cache dir
# =============================================================================
step "Create cache directory"

if [ -d "$CACHE_PATH" ]; then
    skip "$CACHE_PATH exists"
else
    run sudo mkdir -p "$CACHE_PATH"
fi
# World-writable so notebook / container users can share the HF cache volume.
run sudo chmod 777 "$CACHE_PATH"
validate "cache dir writable" "[ -w \"$CACHE_PATH\" ]"

# =============================================================================
# Step 6: standalone kubectl (fallback to microk8s binary on download failure)
# =============================================================================
step "Install standalone kubectl"

sudo snap unalias kubectl 2>/dev/null || true

if [ -x /usr/local/bin/kubectl ]; then
    skip "kubectl at /usr/local/bin/kubectl"
else
    KUBECTL_VERSION=$(curl -fsSL --connect-timeout 10 --max-time 30 https://dl.k8s.io/release/stable.txt 2>/dev/null | head -n 1 | tr -d '\r\n') || true
    if [ -z "$KUBECTL_VERSION" ] || ! echo "$KUBECTL_VERSION" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+$'; then
        echo -e "${YELLOW}  ⚠ Could not determine kubectl version, falling back to microk8s symlink${NC}"
        run sudo ln -sf /snap/microk8s/current/kubectl /usr/local/bin/kubectl
    elif ! curl -fsSL --connect-timeout 10 --max-time 120 --retry 3 --retry-delay 5 \
        "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl" -o /tmp/kubectl 2>/dev/null; then
        echo -e "${YELLOW}  ⚠ Download failed, falling back to microk8s symlink${NC}"
        run sudo ln -sf /snap/microk8s/current/kubectl /usr/local/bin/kubectl
    else
        run chmod +x /tmp/kubectl
        run sudo mv /tmp/kubectl /usr/local/bin/kubectl
    fi
fi

validate "kubectl works" "kubectl version --client &>/dev/null"

# =============================================================================
# Step 7: standalone helm
# =============================================================================
step "Install standalone helm"

if command -v helm &>/dev/null; then
    skip "helm is installed"
else
    echo -e "${YELLOW}  ▶ curl ... | bash (helm installer)${NC}"
    curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
fi

validate "helm works" "helm version --short &>/dev/null"

# =============================================================================
# Step 8: k9s (optional; non-fatal)
# =============================================================================
step "Install k9s (optional)"

if command -v k9s &>/dev/null; then
    skip "k9s is installed"
else
    if wget -q --timeout=15 https://github.com/derailed/k9s/releases/latest/download/k9s_Linux_amd64.tar.gz -O /tmp/k9s_Linux_amd64.tar.gz 2>/dev/null; then
        tar -xzf /tmp/k9s_Linux_amd64.tar.gz -C /tmp
        sudo chmod +x /tmp/k9s
        sudo mv /tmp/k9s /usr/local/bin/
        rm -f /tmp/k9s_Linux_amd64.tar.gz /tmp/LICENSE /tmp/README.md 2>/dev/null || true
        echo -e "${GREEN}  ✓ k9s installed${NC}"
    else
        echo -e "${YELLOW}  ⚠ k9s download failed, skipping (not required for tutorial)${NC}"
    fi
fi

# =============================================================================
# Step 9: uv (Python tooling used by notebooks)
# =============================================================================
step "Install uv"

# Newer uv installs to ~/.local/bin; older installers used ~/.cargo/bin.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if command -v uv &>/dev/null; then
    skip "uv is installed ($(command -v uv))"
else
    echo -e "${YELLOW}  ▶ curl ... | sh (uv installer)${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fix_owner "$HOME/.local" "$HOME/.cargo" 2>/dev/null || true
fi

if command -v uv &>/dev/null; then
    echo -e "${GREEN}  ✓ uv at $(command -v uv)${NC}"
else
    echo -e "${YELLOW}  ⚠ uv not found on PATH after install, continuing${NC}"
fi

# =============================================================================
# Step 10: local-path storage provisioner
# =============================================================================
step "Install local-path storage provisioner"

if kubectl get deployment local-path-provisioner -n local-path-storage &>/dev/null; then
    skip "local-path-provisioner deployed"
else
    run kubectl apply -f https://raw.githubusercontent.com/rancher/local-path-provisioner/v0.0.24/deploy/local-path-storage.yaml
    echo -e "${YELLOW}  ▶ Waiting for provisioner...${NC}"
    kubectl wait --for=condition=available --timeout=60s deployment/local-path-provisioner -n local-path-storage
fi

if kubectl get storageclass local-path -o jsonpath='{.metadata.annotations.storageclass\.kubernetes\.io/is-default-class}' 2>/dev/null | grep -q "true"; then
    skip "local-path is default storage class"
else
    run kubectl patch storageclass local-path -p '{"metadata": {"annotations":{"storageclass.kubernetes.io/is-default-class":"true"}}}'
fi

validate "storage class exists" "kubectl get storageclass local-path &>/dev/null"

# =============================================================================
# Step 11: Prometheus + Grafana (keep dashboard sidecars for Lab 2 ConfigMaps)
# =============================================================================
step "Install Prometheus + Grafana"

kubectl create namespace monitoring --dry-run=client -o yaml | kubectl apply -f -

# An earlier run as root (Brev's on-create hook) can leave helm's config and cache owned by
# root. A re-run as the Brev user then fails with "permission denied". Take them back first.
if [ "$(id -u)" -ne 0 ]; then
    for path in "$HOME/.config/helm" "$HOME/.cache/helm"; do
        if [ -e "$path" ] && [ -n "$(find "$path" ! -user "$(id -un)" -print -quit 2>/dev/null)" ]; then
            run sudo chown -R "$(id -un):$(id -gn)" "$path"
        fi
    done
fi

if helm repo list 2>/dev/null | grep -q prometheus-community; then
    skip "prometheus-community helm repo"
else
    run helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
fi
run helm repo update

# Write values even on re-run so upgrades pick up current settings.
# Use a quoted heredoc + placeholder so password generation cannot break YAML.
if command -v openssl >/dev/null 2>&1; then
    GRAFANA_ADMIN_PASSWORD=$(openssl rand -base64 18 | tr -d '=+/')
else
    GRAFANA_ADMIN_PASSWORD="admin-$(date +%s)"
fi

# A fresh file per run: a fixed name in /tmp left by an earlier root run could not be overwritten.
VALUES_FILE=$(mktemp /tmp/kube-prometheus-stack-values.XXXXXX)
cat <<'VALEOF' | sed "s/__GRAFANA_PASSWORD__/${GRAFANA_ADMIN_PASSWORD}/" >"$VALUES_FILE"
grafana:
  enabled: true
  adminPassword: "__GRAFANA_PASSWORD__"
  grafana.ini:
    auth:
      disable_login_form: true
    auth.anonymous:
      enabled: true
      org_role: Viewer
    server:
      root_url: ""
  service:
    type: NodePort
    nodePort: 31080
  sidecar:
    dashboards:
      enabled: true
      label: grafana_dashboard
      searchNamespace: ALL
      env:
        SKIP_TLS_VERIFY: "true"
    datasources:
      enabled: true
      env:
        SKIP_TLS_VERIFY: "true"
VALEOF

if helm list -n monitoring 2>/dev/null | grep -q kube-prometheus-stack; then
    echo -e "${YELLOW}  ▶ helm upgrade kube-prometheus-stack (existing release)${NC}"
else
    echo -e "${YELLOW}  ▶ helm install kube-prometheus-stack (this takes several minutes)${NC}"
fi

MAX_RETRIES=3
RETRY_COUNT=0
while [ "$RETRY_COUNT" -lt "$MAX_RETRIES" ]; do
    if helm upgrade --install kube-prometheus-stack prometheus-community/kube-prometheus-stack \
        -n monitoring \
        -f "$VALUES_FILE" \
        --wait \
        --timeout 10m; then
        echo -e "${GREEN}  ✓ kube-prometheus-stack installed/upgraded${NC}"
        break
    else
        RETRY_COUNT=$((RETRY_COUNT + 1))
        if [ "$RETRY_COUNT" -lt "$MAX_RETRIES" ]; then
            echo -e "${YELLOW}  ⚠ Helm install failed (attempt $RETRY_COUNT/$MAX_RETRIES), retrying in 10s...${NC}"
            sleep 10
        else
            echo -e "${RED}  ✗ Helm install failed after $MAX_RETRIES attempts${NC}"
            echo "    Retry manually with:"
            echo "    helm upgrade --install kube-prometheus-stack prometheus-community/kube-prometheus-stack -n monitoring -f $VALUES_FILE --wait --timeout 10m"
            exit 1
        fi
    fi
done

# When this script runs as root (HOME points at the Brev user), helm writes its repository
# config and cache into the user's home as root, and wget its .wget-hsts. Give them back:
# otherwise `helm fetch` in Lab 1 fails with "permission denied" on ~/.config/helm.
HELM_PATHS=("$HOME/.config" "$HOME/.wget-hsts")
if [ -L "$HOME/.cache" ]; then   # on some Brev images ~/.cache is a symlink to /ephemeral/cache
    HELM_PATHS+=("$HOME/.cache/helm")
else
    HELM_PATHS+=("$HOME/.cache")
fi
for path in "${HELM_PATHS[@]}"; do
    if [ -e "$path" ]; then
        fix_owner "$path"
    fi
done

# GPU metrics: the GPU operator already runs the DCGM exporter. Ask it to create a
# ServiceMonitor carrying the label this Prometheus selects (release=kube-prometheus-stack),
# so Lab 2's dashboards can show GPU utilization and memory next to Dynamo metrics.
if [ "$(kubectl get clusterpolicy "$CP_NAME" -o jsonpath='{.spec.dcgmExporter.serviceMonitor.enabled}')" = "true" ]; then
    skip "DCGM exporter ServiceMonitor enabled"
else
    run kubectl patch clusterpolicy "$CP_NAME" --type merge \
        -p '{"spec":{"dcgmExporter":{"serviceMonitor":{"enabled":true,"additionalLabels":{"release":"kube-prometheus-stack"}}}}}'
fi

# =============================================================================
# Step 12: Grafana dashboards via ConfigMaps (the Grafana sidecar auto-loads any
# ConfigMap labeled grafana_dashboard=1). Lab 2 adds the Dynamo inference dashboards.
# =============================================================================
step "Provision Grafana dashboard ConfigMaps"

# Dynamo 1.x no longer uses NATS or etcd; remove dashboards left by older versions.
kubectl delete configmap grafana-dashboard-nats grafana-dashboard-etcd -n monitoring --ignore-not-found

kubectl apply -n monitoring -f - <<'EOF'
apiVersion: v1
kind: ConfigMap
metadata:
  name: grafana-dashboard-cluster-overview
  labels:
    grafana_dashboard: "1"
data:
  cluster-overview.json: |
    {
      "annotations": {
        "list": [
          {
            "builtIn": 1,
            "datasource": "-- Grafana --",
            "enable": true,
            "hide": true,
            "iconColor": "rgba(0, 211, 255, 1)",
            "name": "Annotations & Alerts",
            "type": "dashboard"
          }
        ]
      },
      "panels": [
        {
          "type": "stat",
          "title": "Nodes",
          "datasource": { "type": "prometheus", "uid": "prometheus" },
          "targets": [{ "expr": "count(kube_node_info)", "refId": "A" }],
          "gridPos": { "h": 4, "w": 6, "x": 0, "y": 0 }
        },
        {
          "type": "stat",
          "title": "Pods",
          "datasource": { "type": "prometheus", "uid": "prometheus" },
          "targets": [{ "expr": "count(kube_pod_info)", "refId": "A" }],
          "gridPos": { "h": 4, "w": 6, "x": 6, "y": 0 }
        },
        {
          "type": "stat",
          "title": "CPU Usage (cores)",
          "datasource": { "type": "prometheus", "uid": "prometheus" },
          "targets": [
            {
              "expr": "sum(rate(container_cpu_usage_seconds_total{job=\"kubelet\",image!=\"\"}[5m]))",
              "refId": "A"
            }
          ],
          "gridPos": { "h": 4, "w": 6, "x": 12, "y": 0 }
        },
        {
          "type": "stat",
          "title": "Memory Usage (bytes)",
          "datasource": { "type": "prometheus", "uid": "prometheus" },
          "targets": [
            {
              "expr": "sum(container_memory_working_set_bytes{job=\"kubelet\",image!=\"\"})",
              "refId": "A"
            }
          ],
          "gridPos": { "h": 4, "w": 6, "x": 18, "y": 0 }
        },
        {
          "type": "timeseries",
          "title": "CPU Usage by Node",
          "datasource": { "type": "prometheus", "uid": "prometheus" },
          "targets": [
            { "expr": "sum(rate(node_cpu_seconds_total{mode!=\"idle\"}[5m])) by (instance)", "refId": "A" }
          ],
          "gridPos": { "h": 8, "w": 24, "x": 0, "y": 4 }
        }
      ],
      "schemaVersion": 36,
      "title": "Kubernetes Cluster Overview",
      "version": 1,
      "refresh": "30s",
      "timezone": "browser"
    }
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: grafana-dashboard-dynamo-operator
  labels:
    grafana_dashboard: "1"
data:
  dynamo-operator.json: |
    {
      "annotations": { "list": [] },
      "panels": [
        {
          "type": "text",
          "title": "Notes",
          "options": {
            "content": "Health of the Dynamo Kubernetes operator (controller-runtime metrics). Data appears after Lab 1 installs the Dynamo platform.",
            "mode": "markdown"
          },
          "gridPos": { "h": 4, "w": 24, "x": 0, "y": 0 }
        },
        {
          "type": "timeseries",
          "title": "Reconciles (total)",
          "datasource": { "type": "prometheus", "uid": "prometheus" },
          "targets": [
            { "expr": "sum(rate(controller_runtime_reconcile_total{job=~\".*dynamo.*\"}[5m]))", "refId": "A" }
          ],
          "gridPos": { "h": 8, "w": 24, "x": 0, "y": 4 }
        },
        {
          "type": "timeseries",
          "title": "Reconcile Errors",
          "datasource": { "type": "prometheus", "uid": "prometheus" },
          "targets": [
            { "expr": "sum(rate(controller_runtime_reconcile_errors_total{job=~\".*dynamo.*\"}[5m]))", "refId": "A" }
          ],
          "gridPos": { "h": 8, "w": 24, "x": 0, "y": 12 }
        },
        {
          "type": "timeseries",
          "title": "Workqueue Depth",
          "datasource": { "type": "prometheus", "uid": "prometheus" },
          "targets": [
            { "expr": "sum(workqueue_depth{name=~\".*dynamo.*\"})", "refId": "A" }
          ],
          "gridPos": { "h": 8, "w": 24, "x": 0, "y": 20 }
        }
      ],
      "schemaVersion": 36,
      "title": "Dynamo Operator",
      "version": 1,
      "refresh": "30s",
      "timezone": "browser"
    }
EOF

# Wait for the Grafana Deployment; do not hard-fail on HTTP health (NodePort /
# InternalIP reachability varies on Brev).
if kubectl wait --for=condition=available --timeout=180s deployment/kube-prometheus-stack-grafana -n monitoring; then
    echo -e "${GREEN}  ✓ Grafana deployment available${NC}"
else
    echo -e "${YELLOW}  ⚠ Grafana deployment not ready within timeout; check: kubectl get pods -n monitoring${NC}"
fi

echo -e "${GREEN}  ✓ Dashboard ConfigMaps applied (the Grafana sidecar loads them automatically)${NC}"

# Final permission fix for any files created while running as root
if [ "$(id -u)" -eq 0 ] && [ -d "$HOME/.kube" ]; then
    chown -R "$USER:$USER" "$HOME/.kube" 2>/dev/null || true
fi

# =============================================================================
# Step 13: Grafana port-forward service (Brev app proxy expects host port 30080)
# =============================================================================
# The Brev secure-link proxy for the "grafana" port connects to the instance on port 30080.
# microk8s kube-proxy iptables rules intercept NodePort traffic before it reaches
# any user-space process, so Grafana's NodePort is set to 31080 above to free
# port 30080. We then run a kubectl port-forward on 30080 that Pomerium can reach.
step "Install Grafana port-forward service"

if systemctl is-active grafana-portforward &>/dev/null; then
    skip "grafana-portforward service already running"
else
    printf '[Unit]\nDescription=Port-forward Grafana to host port 30080\nAfter=network.target\n\n[Service]\nUser=%s\nExecStart=/usr/local/bin/kubectl port-forward svc/kube-prometheus-stack-grafana 30080:80 -n monitoring --address 0.0.0.0\nEnvironment=KUBECONFIG=%s/.kube/config\nRestart=always\nRestartSec=5\n\n[Install]\nWantedBy=multi-user.target\n' "$USER" "$HOME" \
        | sudo tee /etc/systemd/system/grafana-portforward.service > /dev/null
    sudo systemctl daemon-reload
    run sudo systemctl enable --now grafana-portforward
fi

# The port-forward needs a few seconds after (re)start, so retry instead of checking once.
echo -e "${YELLOW}  🔍 Validating: Grafana reachable on port 30080 (retrying up to 90s)${NC}"
GRAFANA_OK=0
for i in $(seq 1 18); do
    if curl -s -o /dev/null -w '%{http_code}' http://localhost:30080/api/health 2>/dev/null | grep -q 200; then
        GRAFANA_OK=1
        break
    fi
    [ "$i" -eq 9 ] && sudo systemctl restart grafana-portforward
    sleep 5
done
if [ "$GRAFANA_OK" -eq 1 ]; then
    echo -e "${GREEN}  ✓ Validated${NC}"
else
    # Not fatal: Grafana is still reachable on NodePort 31080, and the labs do not depend on it.
    echo -e "${YELLOW}  ⚠ Grafana not answering on port 30080 yet. Check: sudo systemctl status grafana-portforward${NC}"
fi

# =============================================================================
# Step 14: Pre-warm the Dynamo runtime image and the model cache
# =============================================================================
# The labs run the Dynamo vLLM runtime image (several GB) and download the workshop
# model from Hugging Face. Doing both now, while the instance is provisioning, saves
# students several minutes in Lab 1. A Kubernetes Job pulls the image (so it lands in
# the cluster's containerd cache) and downloads the model into the shared host cache.
# Best effort: if anything fails here, Lab 1 performs the same download itself.
step "Pre-warm Dynamo runtime image and model cache"

MODEL_DIR="$CACHE_PATH/hub/models--$(echo "$WORKSHOP_MODEL" | sed 's#/#--#g')"
if ls "$MODEL_DIR"/snapshots/*/config.json &>/dev/null && \
   sudo microk8s ctr images ls -q 2>/dev/null | grep -qx "$DYNAMO_RUNTIME_IMAGE"; then   # microk8s ctr already uses the k8s.io namespace
    skip "image and model already cached"
else
    kubectl delete job dynamo-prewarm -n default --ignore-not-found --wait=true >/dev/null 2>&1 || true
    PREWARM_APPLIED=1
    kubectl apply -f - <<PREWARM || PREWARM_APPLIED=0
apiVersion: batch/v1
kind: Job
metadata:
  name: dynamo-prewarm
  namespace: default
spec:
  backoffLimit: 3
  ttlSecondsAfterFinished: 86400
  template:
    spec:
      restartPolicy: OnFailure
      containers:
      - name: prewarm
        image: ${DYNAMO_RUNTIME_IMAGE}
        command: ["python3", "-c"]
        args:
        - |
          from huggingface_hub import snapshot_download
          path = snapshot_download("${WORKSHOP_MODEL}")
          print("model cached at", path)
        env:
        - name: HF_HOME
          value: ${CACHE_PATH}
        volumeMounts:
        - name: hf-cache
          mountPath: ${CACHE_PATH}
      volumes:
      - name: hf-cache
        hostPath:
          path: ${CACHE_PATH}
          type: DirectoryOrCreate
PREWARM
    echo -e "${YELLOW}  ▶ Waiting for the pre-warm Job (image pull + model download, up to 20 min)...${NC}"
    if [ "$PREWARM_APPLIED" -eq 1 ] && kubectl wait --for=condition=complete job/dynamo-prewarm -n default --timeout=20m; then
        kubectl logs job/dynamo-prewarm -n default --tail=1 2>/dev/null || true
        echo -e "${GREEN}  ✓ Runtime image and model cached${NC}"
    else
        echo -e "${YELLOW}  ⚠ Pre-warm did not finish; Lab 1 will download on demand. Check: kubectl describe job dynamo-prewarm -n default${NC}"
    fi
fi

# =============================================================================
# Step 15: Verify GPUs are schedulable
# =============================================================================
# Everything in the labs needs nvidia.com/gpu to be advertised by the device plugin.
# The GPU operator settings from Step 2 have been rolling out in the background.
step "Verify GPUs are schedulable"

GPU_COUNT=0
for i in $(seq 1 60); do
    GPU_COUNT=$(kubectl get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}' 2>/dev/null || true)
    GPU_COUNT=${GPU_COUNT:-0}
    [ "$GPU_COUNT" -ge 1 ] 2>/dev/null && break
    [ $((i % 6)) -eq 0 ] && echo -e "${YELLOW}  ⏳ No allocatable GPUs yet ($((i * 10))s); GPU operator pods:${NC}" && \
        { kubectl get pods -n gpu-operator-resources --no-headers 2>/dev/null | awk '{print "     " $1, $3}' || true; }
    sleep 10
done
if [ "$GPU_COUNT" -ge 1 ] 2>/dev/null; then
    echo -e "${GREEN}  ✓ $GPU_COUNT GPU(s) allocatable on $(kubectl get nodes -o jsonpath='{.items[0].metadata.name}')${NC}"
else
    echo -e "${RED}  ✗ No allocatable GPUs after 10 minutes. Inspect:${NC}"
    echo "      kubectl get pods -n gpu-operator-resources"
    echo "      kubectl logs -n gpu-operator-resources -l app=nvidia-operator-validator --all-containers --tail=20"
    exit 1
fi

# =============================================================================
# Summary
# =============================================================================
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}' 2>/dev/null || true)

echo ""
echo "Verifying installation..."
sudo microk8s status || true

echo ""
echo "kubectl binary: $(command -v kubectl)"
echo "helm binary:    $(command -v helm)"
echo "k9s binary:     $(command -v k9s 2>/dev/null || echo 'not installed')"
echo "uv binary:      $(command -v uv 2>/dev/null || echo 'not installed')"

export KUBECONFIG="$HOME/.kube/config"
kubectl version --client || true
echo ""
echo "Testing cluster access..."
kubectl get nodes 2>/dev/null && echo "✓ kubectl can access cluster without group membership!" || echo "⚠️  kubectl will work after sourcing shell config"

echo ""
echo "Testing helm..."
helm version --short 2>/dev/null && echo "✓ helm is ready!" || echo "⚠️  helm will work after sourcing shell config"

echo ""
echo "Verifying storage class..."
kubectl get storageclass || true

echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  ✅ Kubernetes ready for Dynamo ${RELEASE_VERSION}!${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "Kubeconfig: ~/.kube/config"
echo ""
echo "Quick start:"
echo "  kubectl get nodes"
echo "  kubectl get pods -A"
echo "  kubectl get storageclass"
echo "  helm version"
echo "  k9s"
echo ""
# Brev records the public hostname of every exposed port in this (root-only) file.
GRAFANA_URL=$(sudo python3 -c 'import json; d = json.load(open("/etc/brev/environment-context.json")); print(next("https://" + p["fqdn"] + "/" for p in d["ports"] if p["destination_port"] == 30080))' 2>/dev/null || true)
[ -z "$GRAFANA_URL" ] && GRAFANA_URL="https://grafana-$(hostname | sed 's/^brev-//').gobrev.dev/  (or use the 'grafana' link in the Brev console)"
echo "Grafana:"
echo "  Brev URL: $GRAFANA_URL"
if [ -n "${NODE_IP:-}" ]; then
    echo "  Direct:   http://${NODE_IP}:31080"
else
    echo "  Direct:   http://<node-ip>:31080"
fi
echo "  Anonymous access enabled as Viewer (no login required)"
echo "  Note: port 30080 is the Brev proxy target (port-forward service)"
echo "        port 31080 is the raw NodePort for direct access"
echo ""
echo "Next steps:"
echo "  Open JupyterLab (the 'jupyter' link in the Brev console) and start with"
echo "  01-dynamo-deployment-guide.ipynb. Dynamo ${RELEASE_VERSION} images and charts are public:"
echo "  no NGC API key is needed."
echo ""
