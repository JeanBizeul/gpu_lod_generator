# COMP429-Final-Project
GPU-Accelerated Voxel-Based Mesh Simplification Using Spatial Tiling

## Running on Valar

Everything (Nix, the flake's dependencies, caches) is installed under `.hpc/`.
Compute nodes have no internet access, so prepare it once from the login node:

```sh
./scripts/hpc-shell
```

Then run the GPU tests on an A40:

```sh
sbatch scripts/gpu-test.sbatch
```

`./scripts/hpc-shell` alone opens a shell with the development environment;
`./scripts/hpc-shell CMD...` runs a single command in it (for example under `srun`).
Start both from a plain login shell, not from inside `hpc-shell`.

## Running

Install the project (from the repository root):
```python
    pip install -e .
```
Run stage 1 (preprocessing) on a mesh:
```python
    python -m gpu_lod_generator preprocess --mesh data/icosphere.obj --N 128
```
Options: `--N` (grid resolution, >= 5), `--block`, `--block-tri` (Triton block sizes,
powers of two), `--warmup`, `--repeats`. Use `--help` for details.

The command prints cleaning statistics, grid parameters, per-stage timings and a list of
sanity checks, and exits with code 1 if a check fails.
