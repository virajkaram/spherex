"""Aperture and PSF photometry at a sky position from a talltable pixel table.

Rebuilds a small cutout per image from the table's (row, col) grid. Aperture
photometry runs the same photutils code as the FITS path
(spherex.photometry.aperture_photometry_on_arrays); PSF photometry fits the
published SPHEREx PSF of the image's detector and zone (spherex.psf) with
photutils PSFPhotometry.
"""
from __future__ import annotations

import argparse
import math
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from astropy.table import QTable

from spherex.photometry import (ANNULUS_R_IN, ANNULUS_R_OUT, APERTURE_RADIUS,
                                PIX_AREA_SR, aperture_photometry_on_arrays)
from spherex.pixel_table import (BITMASK, PIXEL_SOURCE_EPILOG, add_image_times,
                                 add_pixel_source_arguments, build_cutout,
                                 pixel_table_from_args, query_image_times,
                                 target_pixel_coords, unpack_pixel_table)

logger = logging.getLogger(__name__)

PSF_FIT_SHAPE = 7  # native pixels per side of the PSF fitting box


def _images_with_target(table: pa.Table, ra: float, dec: float):
    """(target position per image, for images the target falls on; {imageid: pixels})."""
    pixels = unpack_pixel_table(table, ra, dec)
    target_coords = target_pixel_coords(pixels, ra, dec)
    target_coords = target_coords[target_coords["on_image"]]
    pixels_by_image = dict(tuple(pixels.groupby("imageid")))
    return target_coords, pixels_by_image


def _nearest_pixel(image_pixels: pd.DataFrame, x: float, y: float) -> pd.Series:
    distance_to_target_pix = np.hypot(image_pixels["col"].to_numpy() - x,
                                      image_pixels["row"].to_numpy() - y)
    return image_pixels.iloc[int(np.argmin(distance_to_target_pix))]


def _image_cutouts(image_pixels: pd.DataFrame, x: float, y: float, half_width: int):
    """flux_sub / variance / flags cutouts around (x, y), and the cutout origin."""
    cutouts = {}
    for column, fill in (("flux_sub", np.nan), ("variance", np.nan), ("flags", 0)):
        cutouts[column], col_start, row_start = build_cutout(
            image_pixels, x, y, half_width=half_width, column=column, fill=fill)
    return cutouts, col_start, row_start


def photometry_from_pixel_table(table: pa.Table, ra: float, dec: float,
                                aperture_radius: float = APERTURE_RADIUS,
                                annulus_inner_radius: float = ANNULUS_R_IN,
                                annulus_outer_radius: float = ANNULUS_R_OUT,
                                exclude_flagged: bool = False,
                                ) -> pd.DataFrame:
    """One row per image: aperture photometry of (ra, dec), sorted by wavelength.

    exclude_flagged: leave BITMASK-flagged pixels out of the sums and background
    (see aperture_photometry_on_arrays); `flagged` then means a flagged or
    missing pixel inside the aperture.

    Columns follow extract.perform_aperture_photometry_on_list, with imageid and
    det in place of file/mjd (the CLI adds mjd from the images table, see
    pixel_table.query_image_times), plus n_missing_aper / n_missing_bkg (pixels absent
    from the table inside the aperture / annulus). `flagged` is set when a
    BITMASK flag is hit or the aperture is missing pixels.
    """
    target_coords, pixels_by_image = _images_with_target(table, ra, dec)
    half_width = math.ceil(annulus_outer_radius) + 2

    results = []
    for image in target_coords.itertuples(index=False):
        image_pixels = pixels_by_image[image.imageid]
        cutouts, col_start, row_start = _image_cutouts(image_pixels, image.x, image.y, half_width)

        aperture_result = aperture_photometry_on_arrays(
            cutouts["flux_sub"], cutouts["variance"], cutouts["flags"],
            image.x - col_start, image.y - row_start,
            aperture_radius=aperture_radius,
            annulus_inner_radius=annulus_inner_radius,
            annulus_outer_radius=annulus_outer_radius,
            mask_nonfinite=True,
            exclude_flagged=exclude_flagged,
        )
        nearest_pixel = _nearest_pixel(image_pixels, image.x, image.y)

        results.append({
            "x": image.x,
            "y": image.y,
            "ra": ra,
            "dec": dec,
            "imageid": image.imageid,
            "det": image.det,
            "wavelength_um": float(nearest_pixel["wavelength"]),
            "bandwidth_um": float(nearest_pixel["bandwidth"]),
            "flux_jy": aperture_result["flux_jy"],
            "flux_err_jy": aperture_result["flux_err_jy"],
            "flux_bkgsub_jy": aperture_result["flux_bkgsub_jy"],
            "flux_bkgsub_err_jy": aperture_result["flux_bkgsub_err_jy"],
            "flagged": aperture_result["flagged"] or aperture_result["n_missing_aper"] > 0,
            "n_missing_aper": aperture_result["n_missing_aper"],
            "n_missing_bkg": aperture_result["n_missing_bkg"],
            "n_flagged_aper": aperture_result["n_flagged_aper"],
            "n_flagged_bkg": aperture_result["n_flagged_bkg"],
        })

    photometry = pd.DataFrame(results)
    if len(photometry) > 0:
        photometry = photometry.sort_values("wavelength_um").reset_index(drop=True)
    return photometry


def psf_photometry_from_pixel_table(table: pa.Table, ra: float, dec: float,
                                    psf_dir: str | Path,
                                    fit_position: bool = False,
                                    fit_shape: int = PSF_FIT_SHAPE,
                                    annulus_inner_radius: float = ANNULUS_R_IN,
                                    annulus_outer_radius: float = ANNULUS_R_OUT,
                                    exclude_flagged: bool = False,
                                    core_radius: float = 1.5,
                                    ) -> pd.DataFrame:
    """One row per image: PSF-fit flux of the source at (ra, dec), sorted by wavelength.

    exclude_flagged: leave BITMASK-flagged pixels out of the fit (masked) and
    out of the local background. The fit stays unbiased with pixels missing, so
    `flagged` is then set only for a masked pixel within core_radius of the
    target, or a photutils flag other than 1 ("partial fit region").

    For each image the published PSF of its detector zone (spherex.psf, cached
    in psf_dir by `python -m spherex.psf extract`) is fitted to a
    fit_shape x fit_shape box of the zodi-subtracted cutout, after subtracting
    a local background (median in the annulus, same radii as the aperture
    photometry). By default the position is held at the WCS-derived target
    position (forced photometry); fit_position=True also fits x, y.

    Columns: x, y, ra, dec, imageid, det, wavelength_um, bandwidth_um,
    flux_psf_jy, flux_psf_err_jy, local_bkg_mjysr, x_fit, y_fit, qfit, cfit,
    reduced_chi2, fit_flags (photutils), psf_zone_x, psf_zone_y, psf_zone_cwave_um,
    n_missing_fit (pixels absent from the table in the fit box), flagged
    (photutils fit flag, BITMASK flag or missing pixel in the fit box).
    """
    from photutils.background import LocalBackground, MedianBackground
    from photutils.psf import PSFPhotometry
    from spherex.psf import epsf_model_at, load_epsf_tables

    epsf_tables = load_epsf_tables(psf_dir)
    if not epsf_tables:
        raise FileNotFoundError(f"no epsf_det*.fits PSF tables in {psf_dir}")
    target_coords, pixels_by_image = _images_with_target(table, ra, dec)
    half_width = max(math.ceil(annulus_outer_radius), fit_shape // 2) + 2
    fit_half = fit_shape // 2
    local_background = LocalBackground(annulus_inner_radius, annulus_outer_radius,
                                       bkg_estimator=MedianBackground())
    PARTIAL_FIT_REGION_FLAG = 1  # photutils: some pixels in the fit box are masked
    to_jy = PIX_AREA_SR * 1e6  # MJy/sr summed over pixels -> Jy

    detectors_without_psf = sorted(set(target_coords["det"]) - set(epsf_tables))
    if detectors_without_psf:
        logger.warning(f"no PSF table for detector(s) {detectors_without_psf}; "
                       f"their images are skipped")

    results = []
    for image in target_coords.itertuples(index=False):
        if image.det not in epsf_tables:
            continue
        image_pixels = pixels_by_image[image.imageid]
        cutouts, col_start, row_start = _image_cutouts(image_pixels, image.x, image.y, half_width)
        x_in_cutout, y_in_cutout = image.x - col_start, image.y - row_start

        flux_cutout = cutouts["flux_sub"]
        missing = ~(np.isfinite(flux_cutout) & np.isfinite(cutouts["variance"]))
        bad_pixel = (cutouts["flags"] & BITMASK) != 0
        excluded = missing | bad_pixel if exclude_flagged else missing
        error_cutout = np.sqrt(np.where(missing, 1.0, np.clip(cutouts["variance"], 0, None)))
        flux_cutout_filled = np.where(missing, 0.0, flux_cutout)
        cutout_rows, cutout_cols = np.indices(flux_cutout.shape)
        in_core = np.hypot(cutout_cols - x_in_cutout, cutout_rows - y_in_cutout) <= core_radius
        n_excluded_core = int((excluded & in_core).sum())

        # pixels in the fit box (centred on the pixel containing the target)
        fit_rows = slice(int(round(y_in_cutout)) - fit_half, int(round(y_in_cutout)) + fit_half + 1)
        fit_cols = slice(int(round(x_in_cutout)) - fit_half, int(round(x_in_cutout)) + fit_half + 1)
        n_missing_fit = int(missing[fit_rows, fit_cols].sum())
        n_flagged_fit = int(bad_pixel[fit_rows, fit_cols].sum())

        psf_model, zone = epsf_model_at(epsf_tables[image.det], image.x, image.y)
        psf_model.x_0.fixed = not fit_position
        psf_model.y_0.fixed = not fit_position
        psf_photometry = PSFPhotometry(psf_model, fit_shape, local_bkg_estimator=local_background)
        initial_flux_guess = max(float(np.nansum(flux_cutout[fit_rows, fit_cols])), 1e-3)
        initial_params = QTable({"x": [x_in_cutout], "y": [y_in_cutout],
                                 "flux": [initial_flux_guess]})
        fit_table = psf_photometry(flux_cutout_filled, mask=excluded, error=error_cutout,
                                   init_params=initial_params)
        fit_row = fit_table[0]

        nearest_pixel = _nearest_pixel(image_pixels, image.x, image.y)
        fit_flags = int(fit_row["flags"])
        if exclude_flagged:
            flagged = bool((fit_flags & ~PARTIAL_FIT_REGION_FLAG) != 0 or n_excluded_core > 0)
        else:
            flagged = bool(fit_flags != 0 or n_flagged_fit > 0 or n_missing_fit > 0)
        results.append({
            "x": image.x,
            "y": image.y,
            "ra": ra,
            "dec": dec,
            "imageid": image.imageid,
            "det": image.det,
            "wavelength_um": float(nearest_pixel["wavelength"]),
            "bandwidth_um": float(nearest_pixel["bandwidth"]),
            "flux_psf_jy": float(fit_row["flux_fit"]) * to_jy,
            "flux_psf_err_jy": float(fit_row["flux_err"]) * to_jy,
            "local_bkg_mjysr": float(fit_row["local_bkg"]),
            "x_fit": float(fit_row["x_fit"]) + col_start,
            "y_fit": float(fit_row["y_fit"]) + row_start,
            "qfit": float(fit_row["qfit"]),
            "cfit": float(fit_row["cfit"]),
            # sum(((data - model) / error)**2) / (n_pixels - n_free_params) over the
            # unmasked fit box; ~1 for a good fit if the variances are right
            "reduced_chi2": float(fit_row["reduced_chi2"]),
            "fit_flags": fit_flags,
            "psf_zone_x": float(zone["XCENTER"]),
            "psf_zone_y": float(zone["YCENTER"]),
            # CWAVE is only published with the EPSF table; NaN (masked) for PSF cubes
            "psf_zone_cwave_um": float(np.ma.filled(zone["CWAVE"], np.nan)),
            "n_missing_fit": n_missing_fit,
            "n_flagged_fit": n_flagged_fit,
            "n_excluded_core": n_excluded_core,
            "flagged": flagged,
        })

    photometry = pd.DataFrame(results)
    if len(photometry) > 0:
        photometry = photometry.sort_values("wavelength_um").reset_index(drop=True)
    return photometry


PSF_ONLY_COLUMNS = ["flux_psf_jy", "flux_psf_err_jy", "local_bkg_mjysr", "x_fit", "y_fit",
                    "qfit", "cfit", "reduced_chi2", "fit_flags", "psf_zone_x", "psf_zone_y",
                    "psf_zone_cwave_um", "n_missing_fit", "n_flagged_fit", "n_excluded_core"]


def spectrum_file_stem(output_dir: str | Path, ra: float, dec: float,
                       name: str | None = None) -> Path:
    """Output path stem: spectrum_{name}_ra.._dec.. (or spectrum_ra.._dec.. without a
    name), matching the FITS pipeline's naming."""
    name_part = f"{name}_" if name else ""
    return Path(output_dir) / f"spectrum_{name_part}ra{ra:.5f}_dec{dec:.5f}"


def run_source(args, ra: float, dec: float, name: str | None = None) -> list[str]:
    """Photometry for one source with the parsed CLI options: get its pixels (query or
    --parquet), run the chosen method(s), add exposure times, write the CSV and plots.
    Returns the saved file paths."""
    from spherex.plot import plot_spectrum, plot_spectrum_psf

    start_time = time.perf_counter()
    pixel_table = pixel_table_from_args(args, ra=ra, dec=dec)
    query_done_time = time.perf_counter()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    output_stem = spectrum_file_stem(args.output_dir, ra, dec, name)
    saved_files = []
    aperture_photometry = psf_photometry = None
    if args.method in ("aperture", "both"):
        aperture_photometry = photometry_from_pixel_table(
            pixel_table, ra, dec,
            aperture_radius=args.aperture_radius,
            annulus_inner_radius=args.annulus_r_in,
            annulus_outer_radius=args.annulus_r_out,
            exclude_flagged=args.exclude_flagged,
        )
        print(f"aperture: {len(aperture_photometry)} measurements "
              f"({int(aperture_photometry['flagged'].sum()) if len(aperture_photometry) else 0} flagged)")
    if args.method in ("psf", "both"):
        psf_photometry = psf_photometry_from_pixel_table(
            pixel_table, ra, dec, args.psf_dir,
            fit_position=args.fit_position,
            annulus_inner_radius=args.annulus_r_in,
            annulus_outer_radius=args.annulus_r_out,
            exclude_flagged=args.exclude_flagged,
        )
        print(f"psf: {len(psf_photometry)} measurements "
              f"({int(psf_photometry['flagged'].sum()) if len(psf_photometry) else 0} flagged)")

    measured = aperture_photometry if aperture_photometry is not None else psf_photometry
    if len(measured) == 0:
        print(f"no images contain the target at RA={ra}, Dec={dec}; nothing saved")
        return []

    image_times_start = time.perf_counter()
    # Exposure times: in query mode use the same source (local DB / web) as the
    # pixels; with --parquet use the local DB if TALLTABLE_DB_DIR is set, else web.
    times_from_web = args.web or (args.parquet is not None
                                  and "TALLTABLE_DB_DIR" not in os.environ)
    measured_imageids = measured["imageid"]
    try:
        image_times = query_image_times(measured_imageids, web=times_from_web)
        n_missing_times = len(set(measured_imageids) - set(image_times["imageid"]))
        print(f"image times: {len(image_times)} images"
              + (f" ({n_missing_times} not in the images table)" if n_missing_times else ""))
    except Exception as error:  # photometry is still worth saving without times
        image_times = None
        print(f"WARNING: could not look up image times ({type(error).__name__}: {error}); "
              f"mjd left empty")
    image_times_time = time.perf_counter() - image_times_start

    if args.method == "aperture":
        output_table = aperture_photometry
    elif args.method == "psf":
        output_table = psf_photometry
    else:  # both: aperture columns, plus the PSF-only columns and the PSF flag
        psf_columns = psf_photometry[["imageid"] + PSF_ONLY_COLUMNS + ["flagged"]].rename(
            columns={"flagged": "flagged_psf"})
        output_table = aperture_photometry.merge(psf_columns, on="imageid", how="left")
    output_table = add_image_times(output_table, image_times)
    output_table.to_csv(f"{output_stem}.csv", index=False)
    saved_files.append(f"{output_stem}.csv")

    if not args.no_plots:
        if aperture_photometry is not None:
            plot_spectrum(aperture_photometry, ra=ra, dec=dec,
                          output_plotname=f"{output_stem}.pdf")
            saved_files.append(f"{output_stem}.pdf")
        if psf_photometry is not None:
            plot_spectrum_psf(output_table, ra=ra, dec=dec,
                              output_plotname=f"{output_stem}_psf.pdf")
            saved_files.append(f"{output_stem}_psf.pdf")

    end_time = time.perf_counter()
    print("saved " + ", ".join(saved_files))
    pixel_source = "parquet read" if args.parquet is not None else "talltable query"
    print(f"Took {end_time - start_time:.1f} s ({pixel_source} {query_done_time - start_time:.1f} s, "
          f"image times {image_times_time:.1f} s, "
          f"photometry + outputs {end_time - query_done_time - image_times_time:.1f} s)")
    return saved_files


def build_parser() -> argparse.ArgumentParser:
    """The command-line options, shared by this module and pixel_photometry_mpi."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=PIXEL_SOURCE_EPILOG + " Give either --ra/--dec (one source) or --filename "
               "(a CSV of sources, each queried from talltable in turn).")
    add_pixel_source_arguments(parser, require_position=False)
    parser.add_argument("--name", default=None,
                        help="source name, added to the output file names (single source)")
    parser.add_argument("--filename", default=None,
                        help="CSV file with multiple sources (columns --name_key, "
                             "--ra_key, --dec_key)")
    parser.add_argument("--name_key", default="name")
    parser.add_argument("--ra_key", default="ra")
    parser.add_argument("--dec_key", default="dec")
    parser.add_argument("--skip_existing", action="store_true",
                        help="with --filename: skip sources whose spectrum CSV already "
                             "exists in --output_dir (to resume an interrupted run)")
    parser.add_argument("--no_plots", action="store_true",
                        help="write only the CSV, no spectrum PDFs (faster for many sources)")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--method", choices=["aperture", "psf", "both"], default="aperture")
    parser.add_argument("--psf_dir", default=None,
                        help="directory with epsf_det{N}.fits (from `python -m spherex.psf "
                             "extract`); required for --method psf/both")
    parser.add_argument("--fit_position", action="store_true",
                        help="PSF photometry: also fit the source position "
                             "(default: hold it at the target position)")
    parser.add_argument("--exclude_flagged", action="store_true",
                        help="leave BITMASK-flagged pixels out of the sums / fit and the "
                             "background; flag only measurements with bad pixels in the "
                             "aperture (or PSF core)")
    parser.add_argument("--aperture_radius", type=float, default=APERTURE_RADIUS)
    parser.add_argument("--annulus_r_in", type=float, default=ANNULUS_R_IN)
    parser.add_argument("--annulus_r_out", type=float, default=ANNULUS_R_OUT)
    return parser


def check_args(parser: argparse.ArgumentParser, args, require_filename: bool = False) -> None:
    """Reject inconsistent option combinations (exits through parser.error)."""
    has_position = args.ra is not None and args.dec is not None
    if require_filename and args.filename is None:
        parser.error("--filename is required")
    if args.filename is None and not has_position:
        parser.error("give either --filename, or both --ra and --dec")
    if args.filename is not None and has_position:
        parser.error("give either --filename or --ra/--dec, not both")
    if args.filename is not None and args.parquet is not None:
        parser.error("--parquet holds the pixels around one position; it cannot be used "
                     "with --filename (each source is queried from talltable)")
    if args.method in ("psf", "both") and args.psf_dir is None:
        parser.error("--psf_dir is required for --method psf or both")


def read_sources(args) -> list[tuple[str, float, float]]:
    """(name, ra, dec) for every row of --filename, using --name_key/--ra_key/--dec_key."""
    sources = pd.read_csv(args.filename)
    missing_columns = [column for column in (args.name_key, args.ra_key, args.dec_key)
                       if column not in sources.columns]
    if missing_columns:
        raise ValueError(f"{args.filename} has no column(s) {missing_columns}")
    return [(str(source[args.name_key]), float(source[args.ra_key]), float(source[args.dec_key]))
            for source in sources.to_dict("records")]


def run_sources(args, sources: list[tuple[str, float, float]],
                source_numbers: list[int] | None = None, n_total: int | None = None,
                label: str = "") -> tuple[int, int, list[str]]:
    """Run run_source on each (name, ra, dec), continuing past failures; with
    --skip_existing, skip sources whose CSV exists. source_numbers / n_total only
    label the progress lines (1-based position in the full source list), and label
    prefixes them (e.g. the MPI rank). Returns (n_done, n_skipped, failed names)."""
    source_numbers = source_numbers or list(range(1, len(sources) + 1))
    n_total = n_total or len(sources)
    n_done = n_skipped = 0
    failed_sources = []
    for source_number, (name, ra, dec) in zip(source_numbers, sources):
        if args.skip_existing and Path(f"{spectrum_file_stem(args.output_dir, ra, dec, name)}.csv").exists():
            n_skipped += 1
            continue
        print(f"\n{label}[{source_number}/{n_total}] {name}  RA={ra}  Dec={dec}", flush=True)
        try:
            run_source(args, ra, dec, name=name)
            n_done += 1
        except Exception as error:  # one bad source should not stop the run
            logger.exception(f"{name} failed")
            print(f"{label}FAILED {name}: {type(error).__name__}: {error}", flush=True)
            failed_sources.append(name)
    return n_done, n_skipped, failed_sources


def run_summary(n_sources: int, elapsed_seconds: float, n_done: int, n_skipped: int,
                failed_sources: list[str]) -> str:
    failed_text = ""
    if failed_sources:
        failed_text = f": {', '.join(failed_sources[:20])}{' ...' if len(failed_sources) > 20 else ''}"
    return (f"finished {n_sources} sources in {elapsed_seconds:.1f} s: {n_done} done, "
            f"{n_skipped} skipped (already done), {len(failed_sources)} failed{failed_text}")


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    check_args(parser, args)

    if args.filename is None:
        run_source(args, args.ra, args.dec, name=args.name)
    else:
        sources = read_sources(args)
        print(f"{len(sources)} sources from {args.filename}")
        run_start_time = time.perf_counter()
        n_done, n_skipped, failed_sources = run_sources(args, sources)
        print("\n" + run_summary(len(sources), time.perf_counter() - run_start_time,
                                 n_done, n_skipped, failed_sources))
