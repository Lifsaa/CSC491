  #!/usr/bin/env bash
  set -e
  IMAGE="docker.io/<yourDockerHubUser>/ray-rl:2.46.0-rl"
  docker buildx build --platform linux/amd64 \
    -t "$IMAGE" -f cluster/Dockerfile --push .
  