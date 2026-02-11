#!/bin/bash
# =============================================================================
# Dynamo on Brev - Idempotent Setup Script
# Run as: ubuntu user (uses sudo where needed)
#
# Features:
#   - Idempotent: checks before running, safe to re-run
#   - Verbose: shows each command before execution
#   - Validated: confirms expected results after each step
# =============================================================================

set -euo pipefail

# --- Colors and helpers ------------------------------------------------------
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

step_num=0

step() {
    step_num=$((step_num + 1))
    echo ""
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}  Step $step_num: $1${NC}"
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

run() {
    echo -e "${YELLOW}  ▶ $*${NC}"
    "$@"
}

skip() {
    echo -e "${GREEN}  ✓ Already done: $1${NC}"
}

validate() {
    echo -e "${YELLOW}  🔍 Validating: $1${NC}"
    if eval "$2"; then
        echo -e "${GREEN}  ✓ Validated${NC}"
    else
        echo -e "${RED}  ✗ Validation failed: $1${NC}"
        exit 1
    fi
}

# --- Environment variables ---------------------------------------------------
export RELEASE_VERSION="${RELEASE_VERSION:-0.7.1}"
export NAMESPACE="${NAMESPACE:-dynamo}"
export CACHE_PATH="${CACHE_PATH:-/data/huggingface-cache}"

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

echo -e "${YELLOW}  ▶ sudo microk8s status --wait-ready${NC}"

# Fix containerd config if Brev bootstrap corrupted it
if grep -q 'disabled_plugins.*"cri"' /var/snap/microk8s/*/args/containerd.toml 2>/dev/null; then
    echo -e "${YELLOW}  ⚠ Fixing corrupted containerd config (removing invalid 'cri' plugin entry)${NC}"
    sudo sed -i '/disabled_plugins.*cri/d' /var/snap/microk8s/*/args/containerd.toml
    sudo sed -i '/disabled_plugins.*cri/d' /var/snap/microk8s/*/args/containerd-template.toml 2>/dev/null || true
    # Also fix /etc/containerd/config.toml if it has the same issue
    if [ -f /etc/containerd/config.toml ] && grep -q 'disabled_plugins.*"cri"' /etc/containerd/config.toml; then
        sudo bash -c 'echo "version = 2" > /etc/containerd/config.toml'
    fi
    sudo systemctl reset-failed snap.microk8s.daemon-containerd 2>/dev/null || true
    sudo killall containerd-shim-runc-v2 2>/dev/null || true
    sleep 2
    sudo systemctl restart snap.microk8s.daemon-containerd
    sleep 5
fi

sudo microk8s status --wait-ready

validate "microk8s is running" "sudo microk8s status | grep -q 'microk8s is running'"

# =============================================================================
# Step 2: microk8s addons (dns, nvidia — skip dashboard)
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

# =============================================================================
# Step 3: kubeconfig
# =============================================================================
step "Configure kubeconfig"

mkdir -p ~/.kube

if [ -f ~/.kube/config ]; then
    skip "~/.kube/config exists"
else
    echo -e "${YELLOW}  ▶ sudo microk8s config > ~/.kube/config${NC}"
    sudo microk8s config > ~/.kube/config
    chmod 600 ~/.kube/config
fi

export KUBECONFIG="$HOME/.kube/config"

if grep -q "KUBECONFIG.*kube/config" ~/.bashrc 2>/dev/null; then
    skip "KUBECONFIG in .bashrc"
else
    run bash -c 'echo "export KUBECONFIG=\$HOME/.kube/config" >> ~/.bashrc'
fi

validate "kubeconfig is valid" "sudo microk8s kubectl cluster-info &>/dev/null"

# =============================================================================
# Step 4: Dynamo env vars in .bashrc
# =============================================================================
step "Set Dynamo environment variables"

if grep -q "DYNAMO" ~/.bashrc 2>/dev/null; then
    skip "Dynamo vars in .bashrc"
else
    run bash -c 'cat >> ~/.bashrc <<EOF

# NVIDIA Dynamo configuration
export RELEASE_VERSION="0.7.1"
export NAMESPACE="dynamo"
export CACHE_PATH="/data/huggingface-cache"
EOF'
fi

validate "RELEASE_VERSION is set" '[ -n "$RELEASE_VERSION" ]'

# =============================================================================
# Step 5: Cache directory
# =============================================================================
step "Create cache directory"

if [ -d "$CACHE_PATH" ]; then
    skip "$CACHE_PATH exists"
else
    run sudo mkdir -p "$CACHE_PATH"
    run sudo chmod 777 "$CACHE_PATH"
fi

validate "cache dir writable" "[ -w $CACHE_PATH ]"

# =============================================================================
# Step 6: Standalone kubectl
# =============================================================================
step "Install standalone kubectl"

sudo snap unalias kubectl 2>/dev/null || true

if [ -x /usr/local/bin/kubectl ]; then
    skip "kubectl at /usr/local/bin/kubectl"
else
    KUBECTL_VERSION=$(curl -fsSL --connect-timeout 10 --max-time 30 https://dl.k8s.io/release/stable.txt 2>/dev/null | head -n 1 | tr -d '\r\n') || true
    if [ -z "$KUBECTL_VERSION" ] || ! echo "$KUBECTL_VERSION" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+$'; then
        echo -e "${YELLOW}  ⚠ Could not determine kubectl version, falling back to symlink${NC}"
        run sudo ln -sf /snap/microk8s/current/kubectl /usr/local/bin/kubectl
    elif ! curl -fsSL --connect-timeout 10 --max-time 120 --retry 3 --retry-delay 5 "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl" -o /tmp/kubectl 2>/dev/null; then
        echo -e "${YELLOW}  ⚠ Download failed, falling back to symlink${NC}"
        run sudo ln -sf /snap/microk8s/current/kubectl /usr/local/bin/kubectl
    else
        run chmod +x /tmp/kubectl
        run sudo mv /tmp/kubectl /usr/local/bin/kubectl
    fi
fi

validate "kubectl works" "kubectl version --client &>/dev/null"

# =============================================================================
# Step 7: Standalone helm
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
# Step 8: k9s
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
        echo -e "${YELLOW}  ⚠ k9s download failed — skipping (not required for tutorial)${NC}"
    fi
fi

# =============================================================================
# Step 9: local-path storage provisioner
# =============================================================================
step "Install local-path storage provisioner"

if kubectl get deployment local-path-provisioner -n local-path-storage &>/dev/null; then
    skip "local-path-provisioner deployed"
else
    run kubectl apply -f https://raw.githubusercontent.com/rancher/local-path-provisioner/v0.0.24/deploy/local-path-storage.yaml
    echo -e "${YELLOW}  ▶ Waiting for provisioner...${NC}"
    kubectl wait --for=condition=available --timeout=60s deployment/local-path-provisioner -n local-path-storage
fi

# Ensure it's the default storage class
if kubectl get storageclass local-path -o jsonpath='{.metadata.annotations.storageclass\.kubernetes\.io/is-default-class}' 2>/dev/null | grep -q "true"; then
    skip "local-path is default storage class"
else
    run kubectl patch storageclass local-path -p '{"metadata": {"annotations":{"storageclass.kubernetes.io/is-default-class":"true"}}}'
fi

validate "storage class exists" "kubectl get storageclass local-path &>/dev/null"

# =============================================================================
# Step 10: Prometheus + Grafana (kube-prometheus-stack)
# =============================================================================
step "Install Prometheus + Grafana"

echo -e "${YELLOW}  ▶ kubectl create namespace monitoring${NC}"
kubectl create namespace monitoring --dry-run=client -o yaml | kubectl apply -f -

if helm repo list 2>/dev/null | grep -q prometheus-community; then
    skip "prometheus-community helm repo"
else
    run helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
fi
run helm repo update

if helm list -n monitoring 2>/dev/null | grep -q kube-prometheus-stack; then
    skip "kube-prometheus-stack helm release exists"
else
    GRAFANA_PASSWORD="admin-$(date +%s)"
    cat <<'VALEOF' | sed "s/__GRAFANA_PASSWORD__/${GRAFANA_PASSWORD}/" >/tmp/kube-prometheus-stack-values.yaml
grafana:
  enabled: true
  adminPassword: "__GRAFANA_PASSWORD__"
  grafana.ini:
    auth:
      disable_login_form: false
    auth.anonymous:
      enabled: true
      org_role: Admin
    server:
      root_url: ""
  service:
    type: NodePort
    nodePort: 30080
  sidecar:
    dashboards:
      enabled: false
    datasources:
      enabled: false
  additionalDataSources:
    - name: Prometheus
      type: prometheus
      access: proxy
      url: http://kube-prometheus-stack-prometheus.monitoring.svc.cluster.local:9090
      isDefault: true
      editable: true
VALEOF

    echo -e "${YELLOW}  ▶ helm upgrade --install kube-prometheus-stack ... (this takes several minutes)${NC}"
    helm upgrade --install kube-prometheus-stack prometheus-community/kube-prometheus-stack \
        -n monitoring \
        -f /tmp/kube-prometheus-stack-values.yaml \
        --wait \
        --timeout 10m
fi

validate "Grafana is running" "kubectl get deployment kube-prometheus-stack-grafana -n monitoring &>/dev/null"

# =============================================================================
# Step 11: Grafana dashboards (ConfigMaps)
# =============================================================================
step "Import Grafana dashboards"

echo -e "${YELLOW}  ▶ Waiting for Grafana to be ready...${NC}"
kubectl wait --for=condition=available --timeout=180s deployment/kube-prometheus-stack-grafana -n monitoring

GRAFANA_URL="http://$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}'):30080"

# Wait for Grafana to respond
GRAFANA_READY=false
for i in $(seq 1 30); do
    if curl -sf "$GRAFANA_URL/api/health" &>/dev/null; then
        GRAFANA_READY=true
        break
    fi
    echo -e "${YELLOW}  ⏳ Waiting for Grafana API ($i/30)...${NC}"
    sleep 5
done

if [ "$GRAFANA_READY" = false ]; then
    echo -e "${YELLOW}  ⚠ Grafana API not responding — dashboards will need manual import${NC}"
fi

import_dashboard() {
    local name="$1"
    local json_file="$2"

    if [ ! -f "$json_file" ]; then
        echo -e "${YELLOW}  ⚠ Dashboard file not found: $json_file${NC}"
        return 0
    fi

    echo -e "${YELLOW}  ▶ Importing dashboard: $name${NC}"
    if curl -sf -X POST "$GRAFANA_URL/api/dashboards/db" \
        -H "Content-Type: application/json" \
        -d "{\"dashboard\": $(cat "$json_file"), \"overwrite\": true}" >/dev/null 2>&1; then
        echo -e "${GREEN}  ✓ Imported: $name${NC}"
    else
        echo -e "${YELLOW}  ⚠ Failed to import: $name (import manually via /dashboard/import)${NC}"
    fi
    return 0
}

# Import dashboards from the repo if available
REPO_DIR="$HOME/dynamo-grove-brev"
if [ "$GRAFANA_READY" = true ] && [ -d "$REPO_DIR/resources" ]; then
    import_dashboard "Dynamo Inference" "$REPO_DIR/resources/dynamo-inference-dashboard.json"
    import_dashboard "NATS Overview" "$REPO_DIR/resources/nats-overview-dashboard.json"
elif [ "$GRAFANA_READY" = false ]; then
    echo -e "${YELLOW}  ⚠ Skipping dashboard imports — Grafana not ready${NC}"
else
    echo -e "${YELLOW}  ⚠ Repo not found at $REPO_DIR — skipping dashboard imports${NC}"
    echo -e "${YELLOW}    Import dashboards manually via Grafana UI at /dashboard/import${NC}"
fi

validate "Grafana is healthy" "curl -sf $GRAFANA_URL/api/health &>/dev/null"

# =============================================================================
# Final summary
# =============================================================================
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  ✅ Setup complete!${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "  kubectl:  $(which kubectl)"
echo "  helm:     $(which helm)"
echo "  k9s:      $(which k9s 2>/dev/null || echo 'not installed')"
echo "  Node IP:  $NODE_IP"
echo ""
echo "  Grafana:  http://$NODE_IP:30080  (anonymous access, no login)"
echo ""
echo "  Next steps:"
echo "    1. helm registry login nvcr.io"
echo "       Username: \$oauthtoken"
echo "       Password: <your NGC API key from https://ngc.nvidia.com/>"
echo ""
echo "    2. Open Jupyter and start 01-dynamo-deployment-guide.ipynb"
echo ""
