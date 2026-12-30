"""Published SPHEREx PSFs: extract one table per detector from L2 images, and
build photutils PSF models from it.

Two on-disk formats exist in L2 spectral images:

* VERSION >= 7.0: ``EPSF`` binary table, one row per zone (21x21 grid), with
  columns XCENTER, YCENTER [pixel], CWAVE [um], EPSF (33x33), and header
  OVSMPX / OVSMPY (oversampling, 5).
* VERSION < 7.0: ``PSF`` image cube (121 planes = 11x11 zones, 101x101),
  header OVERSAMP (10) and XCTR_i / YCTR_i zone centres. In QR1/QR2 files made
  before pipeline 6.5.6 (and not tagged ``+psffix1``) the plane order is wrong:
  the header implies plane = x*n + y, but the true order is plane = y*n + x
  (IRSA PSF header errata). Verified on local det-1 files: the PSF width trends
  along the header's *x* zone index, while wavelength (hence PSF size) varies
  along detector *y*.

Both are converted to one cached format, ``epsf_det{N}.fits``: a table with
XCENTER, YCENTER, CWAVE (NaN when unknown) and PSF (oversampled stamp), with
OVERSAMP in the header. Stamps are stored as published; models are normalised
when built (the 6.2.1 cube is not normalised, 6.4 cubes sum to 1 per plane).
"""
from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from packaging.version import InvalidVersion, Version
from photutils.psf import ImagePSF

logger = logging.getLogger(__name__)

DETECTORS = (1, 2, 3, 4, 5, 6)
EPSF_TABLE_MIN_VERSION = Version("7.0")
PSF_ORDER_FIXED_VERSION = Version("6.5.6")
FITS_SUFFIXES = (".fits", ".fits.gz")


# --- picking files at random without listing huge directories ---

def _first_entries(directory: str, max_entries: int) -> list[os.DirEntry]:
    """Up to max_entries entries of a directory, streamed (never the full listing)."""
    entries = []
    with os.scandir(directory) as entry_iterator:
        for entry in entry_iterator:
            entries.append(entry)
            if len(entries) >= max_entries:
                break
    return entries


def sample_fits_files(image_dir: str | Path, rng: np.random.Generator,
                      filename_prefix: str = "level2_",
                      max_entries_per_dir: int = 2000,
                      max_depth: int = 8,
                      max_walks: int = 10_000):
    """Yield FITS file paths picked by random walks down image_dir.

    At each level only the first max_entries_per_dir entries the filesystem
    returns are read, and one is chosen at random: directories are descended
    into, FITS files starting with filename_prefix are yielded, and anything
    else ends the walk. Stops after max_walks walks (so a directory without
    matching files cannot hang). Files may repeat.
    """
    image_dir = os.fspath(image_dir)
    for _ in range(max_walks):
        current_dir = image_dir
        for _ in range(max_depth):
            entries = _first_entries(current_dir, max_entries_per_dir)
            if not entries:
                break
            chosen = entries[rng.integers(len(entries))]
            if chosen.is_dir(follow_symlinks=False):
                current_dir = chosen.path
                continue
            if chosen.name.startswith(filename_prefix) and chosen.name.endswith(FITS_SUFFIXES):
                yield Path(chosen.path)
            break


# --- reading PSFs from one L2 file ---

@dataclass
class PsfZones:
    """Zone-resolved PSFs of one detector, in the common (cached) format."""
    detector: int
    table: Table              # XCENTER, YCENTER, CWAVE, PSF (oversampled stamp)
    oversampling: tuple[int, int]  # (y, x)
    version: str
    source_format: str        # "EPSF-table" or "PSF-cube"
    source_file: str


def _parse_version(version_string: str) -> Version | None:
    try:
        return Version(str(version_string).strip())
    except InvalidVersion:
        return None


def _psf_cube_has_order_bug(version: Version) -> bool:
    """QR1/QR2 PSF cubes before 6.5.6 have swapped plane order unless tagged +psffix1."""
    return version < PSF_ORDER_FIXED_VERSION and "psffix" not in (version.local or "")


def _zones_from_epsf_table(hdu: fits.BinTableHDU) -> tuple[Table, tuple[int, int]]:
    epsf_table = Table(hdu.data)
    oversampling = (int(hdu.header.get("OVSMPY", 1)), int(hdu.header.get("OVSMPX", 1)))
    zones = Table({
        "XCENTER": np.asarray(epsf_table["XCENTER"], dtype=float),
        "YCENTER": np.asarray(epsf_table["YCENTER"], dtype=float),
        "CWAVE": np.asarray(epsf_table["CWAVE"], dtype=float),
        "PSF": np.asarray(epsf_table["EPSF"], dtype=float),
    })
    return zones, oversampling


def _zones_from_psf_cube(hdu: fits.ImageHDU, version: Version) -> tuple[Table, tuple[int, int]]:
    cube = np.asarray(hdu.data, dtype=float)
    n_planes = cube.shape[0]
    n_zones_per_side = int(round(np.sqrt(n_planes)))
    if n_zones_per_side ** 2 != n_planes:
        raise ValueError(f"PSF cube has {n_planes} planes, not a square zone grid")
    header = hdu.header
    header_x_centres = np.array([header[f"XCTR_{plane + 1}"] for plane in range(n_planes)])
    header_y_centres = np.array([header[f"YCTR_{plane + 1}"] for plane in range(n_planes)])
    if _psf_cube_has_order_bug(version):
        # header labels plane k as zone (x=k//n, y=k%n); it really is (x=k%n, y=k//n).
        # The zone grid is the same along x and y, so the true centres are the
        # header's centres with x and y swapped.
        x_centres, y_centres = header_y_centres, header_x_centres
    else:
        x_centres, y_centres = header_x_centres, header_y_centres
    oversampling = int(header.get("OVERSAMP", 1))
    zones = Table({
        "XCENTER": x_centres,
        "YCENTER": y_centres,
        "CWAVE": np.full(n_planes, np.nan),
        "PSF": cube,
    })
    return zones, (oversampling, oversampling)


def read_psf_zones(path: str | Path) -> PsfZones | None:
    """PSF zones of one L2 file, or None (reason logged) if unusable."""
    try:
        with fits.open(path, memmap=True) as hdul:
            hdu_names = [hdu.name for hdu in hdul]
            version_string = hdul["PRIMARY"].header.get("VERSION", "")
            version = _parse_version(version_string)
            if version is None:
                logger.warning(f"{path}: unreadable VERSION {version_string!r}")
                return None
            detector = int(hdul["IMAGE"].header["DETECTOR"])
            if "EPSF" in hdu_names and version >= EPSF_TABLE_MIN_VERSION:
                zones, oversampling = _zones_from_epsf_table(hdul["EPSF"])
                source_format = "EPSF-table"
            elif "PSF" in hdu_names:
                zones, oversampling = _zones_from_psf_cube(hdul["PSF"], version)
                source_format = "PSF-cube"
            else:
                logger.warning(f"{path}: no EPSF or PSF extension")
                return None
    except Exception as error:  # unreadable / truncated file
        logger.warning(f"{path}: could not read PSF ({error})")
        return None
    return PsfZones(detector=detector, table=zones, oversampling=oversampling,
                    version=str(version_string), source_format=source_format,
                    source_file=str(path))


# --- extracting and caching one table per detector ---

INCOMPARABLE = -1.0  # MAXRDIFF value when files' zone grids or stamp shapes differ


def _zones_in_grid_order(zones: PsfZones) -> Table:
    """Zones sorted by position, so files with different plane orders line up."""
    table = zones.table.copy()
    table["_y_key"] = np.round(table["YCENTER"], 2)
    table["_x_key"] = np.round(table["XCENTER"], 2)
    table.sort(["_y_key", "_x_key"])
    return table


def _max_relative_difference(reference: PsfZones, other: PsfZones) -> float:
    """Largest |PSF difference| / reference peak, zones matched by centre;
    INCOMPARABLE if the zone grids or stamp shapes differ."""
    reference_zones = _zones_in_grid_order(reference)
    other_zones = _zones_in_grid_order(other)
    if reference_zones["PSF"].shape != other_zones["PSF"].shape:
        return INCOMPARABLE
    if (np.any(reference_zones["_x_key"] != other_zones["_x_key"])
            or np.any(reference_zones["_y_key"] != other_zones["_y_key"])):
        return INCOMPARABLE
    reference_stamps = np.asarray(reference_zones["PSF"], dtype=float)
    other_stamps = np.asarray(other_zones["PSF"], dtype=float)
    # normalise each stamp, so a pure normalisation change is not a difference
    reference_stamps /= reference_stamps.sum(axis=(1, 2), keepdims=True)
    other_stamps /= other_stamps.sum(axis=(1, 2), keepdims=True)
    return float(np.abs(other_stamps - reference_stamps).max() / reference_stamps.max())


def write_psf_zones(zones: PsfZones, output_path: str | Path, n_checked: int,
                    max_relative_difference: float, checked_versions: list[str]) -> None:
    table = zones.table.copy()
    table.meta.update({
        "DETECTOR": zones.detector,
        "OVSMPY": zones.oversampling[0],
        "OVSMPX": zones.oversampling[1],
        "VERSION": zones.version,
        "PSFFMT": zones.source_format,
        "SRCFILE": Path(zones.source_file).name,
        "NCHECKED": n_checked,
        "MAXRDIFF": max_relative_difference,
        "VERSALL": ",".join(checked_versions),
    })
    table.write(output_path, format="fits", overwrite=True)


def extract_psf_tables(image_dir: str | Path, output_dir: str | Path,
                       n_per_detector: int = 3, max_files: int = 500,
                       seed: int | None = None,
                       filename_prefix: str = "level2_") -> dict[int, Path]:
    """Sample L2 files from image_dir at random and cache one PSF table per detector.

    For each detector, n_per_detector distinct files are read and compared (the
    first is written); a nonzero max relative difference means the PSF is not
    the same across that detector's images. Stops after max_files files opened.
    Returns {detector: written path}.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    zones_by_detector: dict[int, list[PsfZones]] = {detector: [] for detector in DETECTORS}
    files_seen: set[Path] = set()
    n_sampled = 0  # sampled paths, repeats included (repeats are common in small directories)

    for path in sample_fits_files(image_dir, rng, filename_prefix=filename_prefix):
        if n_sampled >= max_files:
            break
        if all(len(found) >= n_per_detector for found in zones_by_detector.values()):
            break
        n_sampled += 1
        if path in files_seen:
            continue
        files_seen.add(path)
        zones = read_psf_zones(path)
        if zones is None or zones.detector not in zones_by_detector:
            continue
        if len(zones_by_detector[zones.detector]) < n_per_detector:
            zones_by_detector[zones.detector].append(zones)
            logger.info(f"det {zones.detector}: {path.name} (v{zones.version}, {zones.source_format})")

    written = {}
    for detector, found in zones_by_detector.items():
        if not found:
            print(f"det {detector}: no usable file found")
            continue
        # write the newest pipeline version (fixed plane order, newest calibration)
        found.sort(key=lambda zones: _parse_version(zones.version), reverse=True)
        reference = found[0]
        differences = [_max_relative_difference(reference, other) for other in found[1:]]
        if INCOMPARABLE in differences:
            max_relative_difference = INCOMPARABLE
        else:
            max_relative_difference = max(differences, default=0.0)
        versions = [zones.version for zones in found]
        output_path = output_dir / f"epsf_det{detector}.fits"
        write_psf_zones(reference, output_path, len(found), max_relative_difference, versions)
        written[detector] = output_path
        if len(found) == 1:
            status = "only 1 file, not compared"
        elif max_relative_difference == INCOMPARABLE:
            status = "zone grids differ between files, not compared"
        elif max_relative_difference == 0:
            status = "identical across files"
        else:
            status = f"max rel. diff {max_relative_difference:.2e} (after normalising)"
        print(f"det {detector}: {len(found)} file(s), versions {versions}, wrote v{reference.version} "
              f"{reference.source_format}, {status} -> {output_path}")
    print(f"sampled {n_sampled} paths ({len(files_seen)} distinct files opened)")
    return written


# --- using the cached tables ---

@dataclass
class EpsfTable:
    table: Table
    oversampling: tuple[int, int]  # (y, x)
    source_format: str             # "EPSF-table" (pixel-integrated) or "PSF-cube" (optical)


def load_epsf_tables(psf_dir: str | Path) -> dict[int, EpsfTable]:
    """{detector: EpsfTable} from the epsf_det{N}.fits files written by extract_psf_tables."""
    tables = {}
    for detector in DETECTORS:
        path = Path(psf_dir) / f"epsf_det{detector}.fits"
        if path.exists():
            table = Table.read(path)
            oversampling = (int(table.meta["OVSMPY"]), int(table.meta["OVSMPX"]))
            tables[detector] = EpsfTable(table=table, oversampling=oversampling,
                                         source_format=str(table.meta["PSFFMT"]))
    return tables


def _centred_box_kernel(width: int) -> np.ndarray:
    """1-D box of the given width in samples, centred on a sample: for an even
    width the end samples get half weight, so convolving does not shift."""
    if width % 2:
        kernel = np.ones(width)
    else:
        kernel = np.ones(width + 1)
        kernel[[0, -1]] = 0.5
    return kernel / kernel.sum()


def pixel_integrate(stamp: np.ndarray, oversampling: tuple[int, int]) -> np.ndarray:
    """Convolve an oversampled optical PSF with one native pixel (a box of
    oversampling samples per axis), giving the effective PSF whose point samples
    are pixel values."""
    from scipy.ndimage import convolve1d
    oversampling_y, oversampling_x = oversampling
    integrated = convolve1d(stamp, _centred_box_kernel(oversampling_y), axis=0, mode="constant")
    return convolve1d(integrated, _centred_box_kernel(oversampling_x), axis=1, mode="constant")


def epsf_model_at(epsf_table: EpsfTable, x: float, y: float) -> tuple[ImagePSF, Table.Row]:
    """photutils PSF model for detector position (x=col, y=row; 0-based) and its zone.

    * nearest zone (zone centres are 1-based pixel coordinates);
    * optical PSF cubes (VERSION < 7) are pixel-integrated first; the EPSF table
      already is an effective (pixel-integrated) PSF;
    * normalised so the model sums to 1 over native pixels, so a fitted flux is
      the source's total flux;
    * model origin at the stamp's light centroid, so (x_0, y_0) is the source
      centroid (published stamps are off-centre by up to ~0.1 native px).
    """
    zones = epsf_table.table
    distance = np.hypot(zones["XCENTER"] - (x + 1), zones["YCENTER"] - (y + 1))
    zone = zones[int(np.argmin(distance))]
    oversampling_y, oversampling_x = epsf_table.oversampling
    stamp = np.asarray(zone["PSF"], dtype=float)
    if epsf_table.source_format == "PSF-cube":
        stamp = pixel_integrate(stamp, epsf_table.oversampling)
    stamp = stamp * (oversampling_x * oversampling_y) / stamp.sum()
    stamp_rows, stamp_cols = np.indices(stamp.shape)
    centroid_col = float((stamp * stamp_cols).sum() / stamp.sum())
    centroid_row = float((stamp * stamp_rows).sum() / stamp.sum())
    model = ImagePSF(stamp, oversampling=(oversampling_y, oversampling_x),
                     origin=(centroid_col, centroid_row))
    return model, zone


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subcommands = parser.add_subparsers(dest="command", required=True)
    extract_parser = subcommands.add_parser("extract", help="cache one PSF table per detector")
    extract_parser.add_argument("--image_dir", required=True,
                                help="directory (tree) of L2 spectral image FITS files")
    extract_parser.add_argument("--output_dir", required=True)
    extract_parser.add_argument("--n_per_detector", type=int, default=3)
    extract_parser.add_argument("--max_files", type=int, default=500)
    extract_parser.add_argument("--seed", type=int, default=None)
    extract_parser.add_argument("--filename_prefix", default="level2_")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "extract":
        extract_psf_tables(args.image_dir, args.output_dir,
                           n_per_detector=args.n_per_detector, max_files=args.max_files,
                           seed=args.seed, filename_prefix=args.filename_prefix)
