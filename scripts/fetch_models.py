"""Fetch reference meshes from the Stanford 3D Scanning Repository.

Downloads well-known scanned models into ``data/`` so tests and benchmarks
run on real geometry instead of generated spheres. Archives are unpacked to
a single ``data/<name>.ply`` and removed.

Example:
    python scripts/fetch_models.py bunny
    python scripts/fetch_models.py --list
    python scripts/fetch_models.py lucy  # 320 MB download, 28M triangles
"""

import argparse
import gzip
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE = "https://graphics.stanford.edu"


@dataclass(frozen=True)
class Model:
    """One downloadable reference mesh.

    Attributes:
        url: Archive URL.
        member: Path of the PLY inside the tar archive, or None for a
            plain gzipped PLY.
        triangles: Approximate triangle count, for --list.
        megabytes: Approximate download size, for --list.
        sha256: Expected archive digest, or None to skip verification
            (pin it after the first trusted download).
    """

    url: str
    member: str | None
    triangles: str
    megabytes: int
    sha256: str | None = None


MODELS = {
    "bunny": Model(
        url=f"{BASE}/pub/3Dscanrep/bunny.tar.gz",
        member="bunny/reconstruction/bun_zipper.ply",
        triangles="70k",
        megabytes=4,
    ),
    "armadillo": Model(
        url=f"{BASE}/pub/3Dscanrep/armadillo/Armadillo.ply.gz",
        member=None,
        triangles="345k",
        megabytes=3,
    ),
    "dragon": Model(
        url=f"{BASE}/pub/3Dscanrep/dragon/dragon_recon.tar.gz",
        member="dragon_recon/dragon_vrip.ply",
        triangles="871k",
        megabytes=11,
    ),
    "happy": Model(
        url=f"{BASE}/pub/3Dscanrep/happy/happy_recon.tar.gz",
        member="happy_recon/happy_vrip.ply",
        triangles="1.1M",
        megabytes=13,
    ),
    "lucy": Model(
        url=f"{BASE}/data/3Dscanrep/lucy.tar.gz",
        member="lucy.ply",
        triangles="28M",
        megabytes=323,
    ),
}


def model_path(name: str, data_dir: Path) -> Path:
    """Where :func:`fetch` puts a model."""
    return data_dir / f"{name}.ply"


def download(url: str, destination: Path, expected_sha256: str | None) -> None:
    """Download ``url`` to ``destination``, verifying the digest if pinned."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, destination.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 2**20:.0f}/{total / 2**20:.0f} MB", end="")
        print()

    if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
        destination.unlink()
        raise RuntimeError(
            f"sha256 mismatch for {url}: got {digest.hexdigest()}, "
            f"expected {expected_sha256}"
        )


def extract_ply(archive: Path, member: str | None, destination: Path) -> None:
    """Pull the PLY out of a .tar.gz (``member``) or a .ply.gz (``None``)."""
    if member is None:
        with gzip.open(archive, "rb") as source, destination.open("wb") as out:
            shutil.copyfileobj(source, out)
        return

    with tarfile.open(archive, "r:gz") as tar:
        entry = tar.extractfile(member)
        if entry is None:
            raise RuntimeError(f"{member} not found in {archive.name}")
        with entry, destination.open("wb") as out:
            shutil.copyfileobj(entry, out)


def fetch(name: str, data_dir: Path, force: bool = False) -> Path:
    """Download and unpack one model; returns the PLY path."""
    model = MODELS[name]
    destination = model_path(name, data_dir)
    if destination.exists() and not force:
        print(f"{destination} already exists (use --force to re-download)")
        return destination

    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {model.url} (~{model.megabytes} MB)")
    with tempfile.NamedTemporaryFile(dir=data_dir, suffix=".download") as tmp:
        archive = Path(tmp.name)
        download(model.url, archive, model.sha256)
        extract_ply(archive, model.member, destination)

    print(f"  -> {destination} ({destination.stat().st_size / 2**20:.1f} MB)")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "names",
        nargs="*",
        metavar="name",
        help=f"Models to fetch: {', '.join(MODELS)} (default: bunny).",
    )
    parser.add_argument(
        "--list", action="store_true", help="List the known models and exit."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
        help="Destination directory [default: <repo>/data].",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download existing models."
    )
    args = parser.parse_args()

    if args.list:
        for name, model in MODELS.items():
            print(
                f"{name:<10} ~{model.triangles:>5} triangles, "
                f"~{model.megabytes} MB download"
            )
        return 0

    for name in args.names:
        if name not in MODELS:
            parser.error(f"unknown model {name!r}; see --list")

    for name in args.names or ["bunny"]:
        fetch(name, args.data_dir, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
