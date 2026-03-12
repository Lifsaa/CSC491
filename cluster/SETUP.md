# Nautilus Setup (kubectl + helm)

This is the minimum setup you need to run the Nautilus Ray experiments.

## 1) Install tools

### kubectl

- Install: `https://kubernetes.io/docs/tasks/tools/`
- Verify:

```bash
kubectl version --client
```

### Helm

- Install: `https://helm.sh/docs/intro/install/`
- Verify:

```bash
helm version
```

### Krew (kubectl plugin manager)

- Install: `https://krew.sigs.k8s.io/docs/user-guide/setup/install/`
- Verify:

```bash
kubectl krew version
```

### OIDC login plugin (required for Nautilus)

```bash
kubectl krew install oidc-login
kubectl oidc-login --help
```

## 2) Configure kubeconfig

1. Get your Nautilus kubeconfig from the NRP portal (or your team lead).
2. Save it to:
   - **Mac/Linux**: `~/.kube/config`
   - **Windows**: `C:\\Users\\<you>\\.kube\\config`

### Windows fixes (recommended)

In your kubeconfig under the `oidc-login` args, set:

- `token-cache-storage=disk`
- `listen-address=127.0.0.1:18000`

These avoid browser/OIDC issues on Windows.

## 3) Add the KubeRay Helm repo

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm
helm repo update
```

## 4) Verify you can access the namespace

```bash
kubectl get pods -n cal-poly-mpanto01
```

If that works, you’re ready to run:

```bash
./cluster/run.sh
```

