"""Aperture photometry at a sky position from a talltable pixel table.

Rebuilds a small cutout per image from the table's (row, col) grid and runs the
same photutils code as the FITS path (spherex.photometry.aperture_photometry_on_arrays).
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from spherex.photometry import (ANNULUS_R_IN, ANNULUS_R_OUT, APERTURE_RADIUS,
                                aperture_photometry_on_arrays)
from spherex.pixel_table import (PIXEL_SOURCE_EPILOG, add_pixel_source_arguments,
                                 build_cutout, pixel_table_from_args,
                                 target_pixel_coords, unpack_pixel_table)


def photometry_from_pixel_table(table: pa.Table, ra: float, dec: float,
                                aperture_radius: float = APERTURE_RADIUS,
                                annulus_inner_radius: float = ANNULUS_R_IN,
                                annulus_outer_radius: float = ANNULUS_R_OUT,
                                ) -> pd.DataFrame:
    """One row per image: aperture photometry of (ra, dec), sorted by wavelength.

    Columns follow extract.perform_aperture_photometry_on_list, with imageid and
    det in place of file/mjd, plus n_missing_aper / n_missing_bkg (pixels absent
    from the table inside the aperture / annulus). `flagged` is set when a
    BITMASK flag is hit or the aperture is missing pixels.
    """
    pixels = unpack_pixel_table(table, ra, dec)
    target_coords = target_pixel_coords(pixels, ra, dec)
    target_coords = target_coords[target_coords["on_image"]]
    pixels_by_image = dict(tuple(pixels.groupby("imageid")))
    half_width = math.ceil(annulus_outer_radius) + 2

    results = []
    for image in target_coords.itertuples(index=False):
        image_pixels = pixels_by_image[image.imageid]
        cutouts = {}
        for column, fill in (("flux_sub", np.nan), ("variance", np.nan), ("flags", 0)):
            cutouts[column], col_start, row_start = build_cutout(
                image_pixels, image.x, image.y, half_width=half_width,
                column=column, fill=fill)

        phot = aperture_photometry_on_arrays(
            cutouts["flux_sub"], cutouts["variance"], cutouts["flags"],
            image.x - col_start, image.y - row_start,
            aperture_radius=aperture_radius,
            annulus_inner_radius=annulus_inner_radius,
            annulus_outer_radius=annulus_outer_radius,
            mask_nonfinite=True,
        )

        dist_to_target_pix = np.hypot(image_pixels["col"].to_numpy() - image.x,
                                      image_pixels["row"].to_numpy() - image.y)
        nearest_pixel = image_pixels.iloc[int(np.argmin(dist_to_target_pix))]

        results.append({
            "x": image.x,
            "y": image.y,
            "ra": ra,
            "dec": dec,
            "imageid": image.imageid,
            "det": image.det,
            "wavelength_um": float(nearest_pixel["wavelength"]),
            "bandwidth_um": float(nearest_pixel["bandwidth"]),
            "flux_jy": phot["flux_jy"],
            "flux_err_jy": phot["flux_err_jy"],
            "flux_bkgsub_jy": phot["flux_bkgsub_jy"],
            "flux_bkgsub_err_jy": phot["flux_bkgsub_err_jy"],
            "flagged": phot["flagged"] or phot["n_missing_aper"] > 0,
            "n_missing_aper": phot["n_missing_aper"],
            "n_missing_bkg": phot["n_missing_bkg"],
        })

    photometry = pd.DataFrame(results)
    if len(photometry) > 0:
        photometry = photometry.sort_values("wavelength_um").reset_index(drop=True)
    return photometry


if __name__ == "__main__":
    from spherex.plot import plot_spectrum

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog=PIXEL_SOURCE_EPILOG)
    add_pixel_source_arguments(parser)
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--aperture_radius", type=float, default=APERTURE_RADIUS)
    parser.add_argument("--annulus_r_in", type=float, default=ANNULUS_R_IN)
    parser.add_argument("--annulus_r_out", type=float, default=ANNULUS_R_OUT)
    args = parser.parse_args()

    start_time = time.perf_counter()
    pixel_table = pixel_table_from_args(args)
    query_done_time = time.perf_counter()

    photometry = photometry_from_pixel_table(
        pixel_table, args.ra, args.dec,
        aperture_radius=args.aperture_radius,
        annulus_inner_radius=args.annulus_r_in,
        annulus_outer_radius=args.annulus_r_out,
    )
    output_stem = Path(args.output_dir) / f"spectrum_ra{args.ra:.5f}_dec{args.dec:.5f}"
    photometry.to_csv(f"{output_stem}.csv", index=False)
    plot_spectrum(photometry, ra=args.ra, dec=args.dec, output_plotname=f"{output_stem}.pdf")
    end_time = time.perf_counter()
    print(f"{len(photometry)} measurements ({int(photometry['flagged'].sum())} flagged); "
          f"saved {output_stem}.csv and {output_stem}.pdf")
    pixel_source = "parquet read" if args.parquet is not None else "talltable query"
    print(f"Took {end_time - start_time:.1f} s ({pixel_source} {query_done_time - start_time:.1f} s, "
          f"photometry + outputs {end_time - query_done_time:.1f} s)")
