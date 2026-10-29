# `run_on_runpod`

`scripts/run_on_runpod.py` — runs one LC reservoir design on a RunPod GPU pod
with GPUmeep: creates a pod, uploads the code and the data folder by `rsync`,
runs the simulation, pulls the results back and terminates the pod.

!!! warning "Stale since the repository reorganization"
    - `repo_root = Path(__file__).resolve().parent` is `scripts/` now that the file lives there, so `--data` resolves relative to `scripts/` and only `scripts/**/*.py` is uploaded.
    - The default `--script class_simulation.py` was removed in commit `4d17990`, and the pod command passes `--backend gpumeep --precision … --lc-only` / `--empty-only`; [`run.py`](../root/run.md) takes the design positionally and has no `--lc-only` / `--empty-only`.
    - `GPUMEEP_PATH` is set for the remote run but the current code locates SimpleSim through `SIMPLESIM_PATH`, which is not set or uploaded.

    Documented as written; not usable without changes.

## Command line

```bash
python scripts/run_on_runpod.py --data data/test2D --gpu "NVIDIA GeForce RTX 4090" --precision fp32
python scripts/run_on_runpod.py --data data/source_mnist --gpu "NVIDIA H100 80GB HBM3" --precision fp64 --empty
```

| flag | default | meaning |
|---|---|---|
| `--data` | required | local data folder, uploaded to `/workspace/reservoir/data/<name>` |
| `--gpu` | `NVIDIA GeForce RTX 4090` | GPU type id; a comma list is tried in order until one has capacity |
| `--cloud` | `COMMUNITY` | `SECURE` or `COMMUNITY` |
| `--image` | `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` | container image |
| `--disk` | `30` | container disk, GB |
| `--precision` | `fp32` | `fp32`/`fp64` |
| `--empty` | off | vacuum reference run (`--empty-only`) instead of `--lc-only` |
| `--script` | `class_simulation.py` | script run on the pod |
| `--no-terminate` | off | leave the pod running |
| `--name` | `reservoir-<unix time>` | pod name |
| `--ssh_key` | `~/.ssh/id_ed25519.pub` | public key injected via the `PUBLIC_KEY` env var; the private key is the same path without `.pub` |
| `--gpumeep_dir` | `~/Nextcloud/Doktorski/Projects/GPUmeep/gitcode` | its `src/` is rsynced to `/workspace/GPUmeep/src` (must contain `fdtd_core.py`) |

**Credentials:** `RUNPOD_API_KEY` or `~/.runpod/api_key`. Requires
`pip install runpod`.

**Steps:** create the pod with a public TCP port 22 (the `ssh.runpod.io` proxy
does not allow rsync); poll up to 72 × 5 s for the port mapping; install
`rsync` and `jax[cuda12] scipy matplotlib nlopt`; upload code and data; run
`cd /workspace/reservoir && GPUMEEP_PATH=/workspace/GPUmeep/src python <script> --path data/<name> <extra>`;
rsync the data folder back; terminate (in a `finally`, unless `--no-terminate`).
SSH runs with `StrictHostKeyChecking=no` and `UserKnownHostsFile=/dev/null`.

## Functions

| function | signature | what it does |
|---|---|---|
| `load_api_key` | `load_api_key() -> str` | env var, else `~/.runpod/api_key`, else exit |
| `parse_args` | `parse_args()` | the flags above |
| `main` | `main()` | the workflow; inner helpers `rrun(cmd, check=True)` (ssh command) and `rsync_to(local_dir, remote_dir, extra_args=())` |
