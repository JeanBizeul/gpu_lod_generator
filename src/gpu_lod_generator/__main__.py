"""Command-line entry point: ``python -m gpu_lod_generator``."""

import statistics
from pathlib import Path

import click

from .meshing import FaceRects, MeshingPipeline
from .preprocessing import GridMesh, PreprocessingPipeline
from .reconstruction import ReconstructionPipeline, SimplifiedMesh
from .voxelization import VoxelizationPipeline

# src/gpu_lod_generator/__main__.py -> repository root is two levels up.
DEFAULT_MESH = Path(__file__).resolve().parents[2] / "data" / "icosphere.obj"


def run_checks(gm: GridMesh) -> list[tuple[str, bool]]:
    """Check the guarantees that later stages rely on.

    Args:
        gm: Preprocessing result.

    Returns:
        List of ``(description, passed)``.
    """
    N = gm.grid_resolution
    eps = 1e-3

    vmin = gm.vertices_grid.min().item()
    vmax = gm.vertices_grid.max().item()
    largest_extent = max(
        (
            gm.vertices_grid.max(dim=0).values - gm.vertices_grid.min(dim=0).values
        ).tolist()
    )

    return [
        (
            "vertices lie in [2, N-2] in grid space",
            vmin >= 2 - eps and vmax <= N - 2 + eps,
        ),
        ("largest extent spans N-4 voxels", abs(largest_extent - (N - 4)) < 1e-2),
        ("tri_min <= tri_max everywhere", bool((gm.tri_min <= gm.tri_max).all())),
        (
            "voxel border stays empty (indices in [1, N-2])",
            int(gm.tri_min.min()) >= 1 and int(gm.tri_max.max()) <= N - 2,
        ),
        ("n_candidates >= 1 for every triangle", int(gm.n_candidates.min()) >= 1),
    ]


@click.group()
@click.version_option(package_name="gpu-lod-generator")
def main() -> None:
    """GPU mesh simplification (Triton / cuTile)."""


@main.command()
@click.option(
    "--mesh",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_MESH,
    show_default=True,
    help="Input mesh file.",
)
@click.option(
    "--N",
    "grid_resolution",
    type=click.IntRange(min=5),
    default=128,
    show_default=True,
    help="Grid resolution.",
)
@click.option(
    "--block",
    type=int,
    default=256,
    show_default=True,
    help="Vertices per Triton program (power of two).",
)
@click.option(
    "--block-tri",
    type=int,
    default=128,
    show_default=True,
    help="Triangles per Triton program (power of two).",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cpu", "cuda"]),
    default="auto",
    show_default=True,
    help="Execution device; auto prefers CUDA and falls back to CPU.",
)
@click.option(
    "--warmup",
    type=click.IntRange(min=0),
    default=1,
    show_default=True,
    help="Runs before measured runs.",
)
@click.option(
    "--repeats",
    type=click.IntRange(min=1),
    default=5,
    show_default=True,
    help="Measured runs (median is reported).",
)
def preprocess(
    mesh: Path,
    grid_resolution: int,
    block: int,
    block_tri: int,
    device: str,
    warmup: int,
    repeats: int,
) -> None:
    """Preprocess a mesh, check it and print a report."""
    try:
        pipeline = PreprocessingPipeline(
            N=grid_resolution,
            block=block,
            block_tri=block_tri,
            device=device,
        )
    except ValueError as error:
        raise click.UsageError(str(error)) from error
    except RuntimeError as error:
        raise click.ClickException(str(error)) from error

    for _ in range(warmup):
        pipeline.run(str(mesh))

    runs = [pipeline.run(str(mesh)) for _ in range(repeats)]
    gm = runs[-1]

    stats = gm.load_stats
    click.echo(f"Mesh: {mesh}")
    click.echo(f"  device: {gm.vertices_grid.device}")
    click.echo(
        f"  raw: {stats['vertices_raw']} vertices, {stats['faces_raw']} faces"
        f"  ->  clean: {stats['vertices_final']} vertices, {stats['faces_final']} faces"
    )
    click.echo(
        f"  removed: {stats['vertices_merged_away']} merged vertices, "
        f"{stats['degenerate_faces_removed']} degenerate faces, "
        f"{stats['duplicate_faces_removed']} duplicate faces"
    )

    click.echo(f"\nGrid: N={gm.grid_resolution}, voxel_size={gm.voxel_size:.6g}")
    click.echo(f"  origin = {[round(x, 6) for x in gm.origin.tolist()]}")

    nc = gm.n_candidates
    click.echo("\nCandidate voxels per triangle:")
    click.echo(
        f"  min={int(nc.min())}  median={int(nc.median())}  "
        f"mean={nc.float().mean().item():.1f}  max={int(nc.max())}"
    )

    click.echo(f"\nTimings (median of {repeats} runs, ms):")
    for name in gm.timings_ms:
        median = statistics.median(r.timings_ms[name] for r in runs)
        click.echo(f"  {name:<16}{median:10.3f}")

    click.echo("\nChecks:")
    checks = run_checks(gm)
    for description, passed in checks:
        status = (
            click.style("OK", fg="green") if passed else click.style("FAIL", fg="red")
        )
        click.echo(f"  [{status}] {description}")

    if not all(passed for _, passed in checks):
        raise click.exceptions.Exit(1)


def run_simplify_checks(
    rects: FaceRects,
    result: SimplifiedMesh,
) -> list[tuple[str, bool]]:
    """Check the invariants of the meshing and reconstruction stages."""
    n_vertices = result.vertices.shape[0]
    faces = result.faces
    return [
        (
            "rect areas cover each exposed face exactly once",
            rects.total_area() == rects.n_exposed_faces,
        ),
        ("output mesh is not empty", faces.shape[0] > 0),
        (
            "face indices are valid",
            faces.shape[0] > 0
            and int(faces.min()) >= 0
            and int(faces.max()) < n_vertices,
        ),
    ]


@main.command()
@click.option(
    "--mesh",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_MESH,
    show_default=True,
    help="Input mesh file.",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output mesh file [default: <mesh stem>_lod<N>.obj].",
)
@click.option("--N", "grid_resolution", type=click.IntRange(min=5), default=128, show_default=True, help="Grid resolution.")
@click.option(
    "--method",
    type=click.Choice(["triangle-centric", "voxel-centric"]),
    default="triangle-centric",
    show_default=True,
    help="Voxelization strategy.",
)
@click.option(
    "--backend",
    type=click.Choice(["triton", "cutile"]),
    default="triton",
    show_default=True,
    help="Tile programming model for stages 2 and 3 (cutile needs CUDA).",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cpu", "cuda"]),
    default="auto",
    show_default=True,
    help="Execution device; auto prefers CUDA and falls back to CPU.",
)
def simplify(
    mesh: Path,
    out: Path | None,
    grid_resolution: int,
    method: str,
    backend: str,
    device: str,
) -> None:
    """Simplify a mesh end to end (stages 1-4, method 1) and save it.

    Block sizes, warmup and repeats stay on `preprocess` (and a future
    `bench`); this command runs each stage once with the defaults.
    """
    if out is None:
        out = mesh.with_name(f"{mesh.stem}_lod{grid_resolution}.obj")

    try:
        gm = PreprocessingPipeline(N=grid_resolution, device=device).run(str(mesh))
        vg = VoxelizationPipeline(method=method, backend=backend).run(gm)  # type: ignore[arg-type]
        fr = MeshingPipeline(backend=backend).run(vg)
        sm = ReconstructionPipeline().run(fr)
    except ValueError as error:
        raise click.UsageError(str(error)) from error
    except (NotImplementedError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error

    sm.save(out)

    n_faces_in = gm.load_stats["faces_final"]
    n_faces_out = sm.faces.shape[0]
    click.echo(f"Mesh: {mesh}")
    click.echo(f"  device: {gm.vertices_grid.device}, N={grid_resolution}")
    click.echo(f"  input:  {gm.vertices_grid.shape[0]} vertices, {n_faces_in} faces")
    click.echo(f"  output: {sm.vertices.shape[0]} vertices, {n_faces_out} faces")
    click.echo(f"  faces: {n_faces_out / n_faces_in:.2%} of input")
    click.echo(
        f"  exposed faces: {fr.n_exposed_faces}, merged into {fr.rects.shape[0]} rects"
    )
    click.echo(f"  saved to: {out}")

    click.echo("\nTimings (single run, includes Triton compilation, ms):")
    timings = {**gm.timings_ms, **vg.timings_ms, **fr.timings_ms, **sm.timings_ms}
    for name, value in timings.items():
        click.echo(f"  {name:<16}{value:10.3f}")

    click.echo("\nChecks:")
    checks = run_simplify_checks(fr, sm)
    for description, passed in checks:
        status = click.style("OK", fg="green") if passed else click.style("FAIL", fg="red")
        click.echo(f"  [{status}] {description}")

    if not all(passed for _, passed in checks):
        raise click.exceptions.Exit(1)


if __name__ == "__main__":
    main()
