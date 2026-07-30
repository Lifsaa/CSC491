# Nautilus setup (kubectl and Helm)

This is the minimum setup you need to run the Nautilus Ray experiments.

## 1) Install the tools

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

### OIDC login plugin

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

## 3) Add the KubeRay Helm repository

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm
helm repo update
```

## 4) Verify you can access the namespace

```bash
kubectl get pods -n cal-poly-mpanto01
```

## 5) Build and push the Ray image

The cluster pulls a custom image with our Python deps (`torch`, `gymnasium`, `pygame`, `box2d-py`) baked in, so worker/head pods don't have to `pip install` on startup. You only need to (re)build this when `cluster/Dockerfile` changes.

### Prerequisites

- Docker Desktop (or any Docker engine with `buildx`) running locally.
- A Docker Hub account. Create a public repo named `ray-rl` under your user.

### Log in to Docker Hub

```bash
docker login
```

### Set the image name

Edit the image reference in two places so they match your Docker Hub user:

- `cluster/build-image.sh`: set `IMAGE="docker.io/<yourDockerHubUser>/ray-rl:2.46.0-rl"`.
- `cluster/values.yaml`: set `image.repository: docker.io/<yourDockerHubUser>/ray-rl` and keep `image.tag: 2.46.0-rl` (bump the tag if you want to version future rebuilds).

### Build and push

```bash
./cluster/build-image.sh
```

`build-image.sh` runs `docker buildx build --platform linux/amd64 ... --push`. The `linux/amd64` flag is required: Apple Silicon Macs are `arm64` but Nautilus nodes are `amd64`, and without it pods fail with `exec format error`.

First build takes a few minutes (conda + pip layers). Subsequent builds are cached and fast unless `cluster/Dockerfile` changes.

## 6) Run the cluster

Once the image is pushed and `values.yaml` points at it:

```bash
./cluster/run.sh
```

## 7) Open the Ray dashboard

Find the head pod and forward the dashboard port:

```bash
kubectl get pods -n cal-poly-mpanto01 | grep head
kubectl port-forward <head-pod-name> 8265:8265 -n cal-poly-mpanto01
```

Open `http://localhost:8265` in a browser.

