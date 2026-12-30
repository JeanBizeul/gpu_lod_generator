# Triton to cuTile translation

The cuTile backend (`--backend cutile`) mirrors the two Triton kernels of
method 1. The goal is a fair comparison: same algorithm, same work
decomposition where the model allows it, idiomatic constructs where it does
not.

| Kernel | Triton | cuTile |
| ------ | ------ | ------ |
| SAT voxelization | `voxelization/kernels/triangle_centric.py` | `voxelization/kernels/triangle_centric_cutile.py` |
| Exposed-face stencil | `meshing/kernels/exposed_faces.py` | `meshing/kernels/exposed_faces_cutile.py` |

## Construct mapping

| Triton | cuTile | Note |
| ------ | ------ | ---- |
| `tl.program_id(i)` | `ct.bid(i)` | |
| `tl.load(ptr + offs, mask, other)` | `ct.gather(array, indices, mask=, padding_value=)` | cuTile keeps arrays multi-dimensional; no flat pointer arithmetic. |
| `tl.store(ptr + offs, v, mask)` | `ct.scatter(array, indices, v, mask=)` | |
| `tl.atomic_or(ptr + idx, 1, mask=hit)` | `ct.atomic_or(array, indices, 1)` with misses pushed out of bounds | `atomic_or` has no mask; out-of-bounds indices are skipped when `check_bounds=True` (the default), so `where(hit, x, N)` masks. |
| `tl.constexpr` | `ct.Constant[...]` | |
| `@triton.jit` helper | `@ct.function` | |
| `for start in range(0, n, BLOCK)` over runtime `n` | 2D launch grid `(triangles, chunks)` | Avoids relying on data-dependent loop support; costs one host sync for `n_candidates.max()`. |
| branch on `program_id(1)` (direction) | direction as `ct.Constant`, one launch per direction | cuTile specializes per constant; 6 tiny launches instead of one 2D one. |

## Differences that can affect benchmarks

- The SAT kernel's 2D grid launches `cdiv(max_candidates, BLOCK)` chunks for
  every triangle; triangles with small bounding boxes exit early via the
  mask. The Triton version loops exactly as long as each triangle needs.
  Candidate-count imbalance therefore shows up as idle blocks in cuTile and
  as long-running programs in Triton.
- The stencil is 6 launches instead of one; launch overhead is measurable
  for small N.
- Both kernels use `gather`/`scatter`/`atomic_or` (element indexed), not
  tile-space `ct.load`/`ct.store`. A tile-native stencil (3D tile loads with
  halos) is a possible follow-up; it changes the memory access pattern and
  belongs in a separate measurement.

## Validation status

Written against cuda-tile 1.9.0 documentation; not yet run on a GPU. On
Valar:

```sh
python -m pytest -q test_cutile_backend.py
python -m gpu_lod_generator simplify --mesh data/icosphere.obj --N 128 --backend cutile
```

`test_cutile_backend.py` checks the stencil against the PyTorch reference
and the SAT kernel against the Triton backend on the same input.
