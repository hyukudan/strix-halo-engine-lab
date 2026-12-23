# Strix Docker Blueprints

> **Status:** Both `Dockerfile.hip` and `Dockerfile.cuda` are **unbuilt blueprint templates pending first CI image build & smoke test**. No container images are published yet (see [docs/releasing/prebuilt-packages.md](../../docs/releasing/prebuilt-packages.md)).

## AMD HIP / ROCm (`gfx1151`)

```bash
docker build -f packaging/docker/Dockerfile.hip -t strix:hip .
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  -p 8080:8080 -v /path/to/models:/models:ro strix:hip \
  --model qwen3.8-flash-next --asset /models/model.gguf --bind 0.0.0.0 --port 8080
```

## NVIDIA CUDA (`sm_120`, unqualified on Linux)

```bash
docker build -f packaging/docker/Dockerfile.cuda -t strix:cuda .
docker run --rm --gpus all -p 8080:8080 -v /path/to/models:/models:ro strix:cuda \
  --model qwen3.8-flash-next --asset /models/model.gguf --bind 0.0.0.0 --port 8080
```

Override target architectures at build time with `--build-arg HIP_ARCHS=gfx1151` or `--build-arg CUDA_ARCHS=120`.
Run `docker run --rm --entrypoint strix strix:hip doctor` to check runtime detection inside the container.
Both runtime stages drop privileges to the unprivileged `strix` system user (matching `packaging/linux/sysusers-strix.conf`).
Static Dockerfile hygiene is checked by `tests/packaging/test_dockerfiles.py` and `.github/workflows/docker-lint.yml`.
