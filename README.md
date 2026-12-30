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

### CPU

The preprocessing command uses CUDA when available and otherwise falls back to
CPU PyTorch operations. The CPU path is intended for functional testing, not
performance comparisons. The i7-1260P has no GPU-style tensor cores; PyTorch
uses the CPU's regular vector instructions.

For a CPU-only environment, install a CPU PyTorch wheel and the project:
```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

Run a small CPU correctness check (replace the mesh path with one that exists):
```sh
python -m gpu_lod_generator preprocess --mesh path/to/mesh.obj --N 32 --device cpu --warmup 0 --repeats 1
```
The CPU path uses equivalent PyTorch operations; Triton kernels remain on the
CUDA path. `--device auto` selects CUDA when available and otherwise uses CPU.
Install the optional `gpu` extra for the cuTile/CuPy GPU test dependencies.

## Stage 2: Voxelization

The `gpu_lod_generator.voxelization` package defines the `VoxelizationPipeline`
and `VoxelGrid` interfaces. Select `"triangle-centric"` or `"voxel-centric"`
when constructing the pipeline. The result is a boolean `[N, N, N]` surface
occupancy grid that retains the preprocessing grid transform.

The triangle-centric SAT kernel is implemented. The voxel-centric launcher
remains a stub until its voxel-to-triangle candidate lookup is designed.

On a CPU-only machine, validate the triangle-centric kernel with Triton's
interpreter:
```sh
TRITON_INTERPRET=1 python -m pytest -q test_voxelization.py
```
This checks behavior but not CUDA compilation or GPU atomic performance; run
the test on Valar as well to validate the GPU backend.

## Stages 3 and 4: greedy meshing and reconstruction

`gpu_lod_generator.meshing` finds the exposed voxel faces (a 6-neighbor
stencil, Triton on CUDA) and merges them into axis-aligned rectangles:
maximal runs along one in-plane axis, then runs with the same extent stacked
along the other. Every exposed face is covered exactly once; the cover is not
always the minimal rectangle count, but each step is a data-parallel tensor
operation. `gpu_lod_generator.reconstruction` triangulates the rectangles
with outward winding, welds the (integer) corner coordinates exactly and
returns a world-space mesh.

Method 1 runs end to end with:
```sh
python -m gpu_lod_generator simplify --mesh data/icosphere.obj --N 128
```
The command prints reduction statistics, per-stage timings and sanity checks
(exit code 1 on failure), and writes the simplified mesh next to the input.
On CPU, run it (and the tests `test_method1.py`) under
`TRITON_INTERPRET=1`; interpreted timings are not meaningful.

### Reference models

`scripts/fetch_models.py` downloads scanned models from the Stanford 3D
Scanning Repository into `data/` (bunny, armadillo, dragon, happy, lucy;
`--list` shows sizes, Lucy is a 323 MB download with 28M triangles):
```sh
python scripts/fetch_models.py bunny lucy
python -m pytest -q test_models.py   # CUDA; skips models not fetched
```
The registry has a `sha256` slot per model; pin the digests after a first
trusted download. Fetch from the login node on Valar (compute nodes are
offline).

Known limitations: rectangle borders can create T-junction vertices (fine
for LOD rendering, visible to watertightness checkers), and the voxel shell
keeps its inner surface until a flood-fill step exists.

## cuTile backend

`--backend cutile` selects cuTile translations of the voxelization and
exposed-face kernels (CUDA only, no interpreter). See
`docs/cutile-translation.md` for the construct mapping and the validation
steps to run on Valar.
