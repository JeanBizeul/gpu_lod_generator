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
