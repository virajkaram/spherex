"""Cutout plots rebuilt from a talltable pixel table (no FITS files needed)."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
from astropy.stats import sigma_clipped_stats  # noqa: E402
from astropy.visualization import AsinhStretch, ImageNormalize  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from photutils.aperture import CircularAperture, CircularAnnulus  # noqa: E402

from spherex.pixel_table import (PIXEL_SOURCE_EPILOG, add_pixel_source_arguments,  # noqa: E402
                                 build_cutout, pixel_table_from_args,
                                 target_pixel_coords, unpack_pixel_table)


def plot_pixel_cutout(cutout, x, y, col_start, row_start, ax,
                      aperture_radius=None, annulus_r_in=None, annulus_r_out=None,
                      n_sigma=3, title=None):
    cmap = copy.copy(plt.get_cmap("Greys"))
    cmap.set_bad("#f4c27a")  # missing / filtered pixels
    finite_values = cutout[np.isfinite(cutout)]
    if finite_values.size:
        _, median, std = sigma_clipped_stats(finite_values, sigma=3.0)
        norm = ImageNormalize(vmin=median - n_sigma * std, vmax=median + n_sigma * std,
                              stretch=AsinhStretch())
    else:
        norm = None
    n_rows, n_cols = cutout.shape
    ax.imshow(cutout, origin="lower", cmap=cmap, norm=norm,
              extent=(col_start - 0.5, col_start + n_cols - 0.5,
                      row_start - 0.5, row_start + n_rows - 0.5))
    ax.set_xlabel("col (x)")
    ax.set_ylabel("row (y)")
    if title:
        ax.set_title(title, fontsize=9)
    if aperture_radius is not None:
        CircularAperture((x, y), r=aperture_radius).plot(ax=ax, color="red", lw=1.5, label="Aperture")
    if annulus_r_in is not None and annulus_r_out is not None:
        CircularAnnulus((x, y), r_in=annulus_r_in, r_out=annulus_r_out).plot(
            ax=ax, color="blue", lw=1.5, label="Annulus")
    return ax


def make_cutout_pdf_from_pixel_table(table: pa.Table, ra: float, dec: float,
                                     output: str | Path,
                                     half_width: int = 10,
                                     aperture_radius: float | None = 2,
                                     annulus_r_in: float | None = 4,
                                     annulus_r_out: float | None = 6,
                                     n_sigma: float = 3,
                                     column: str = "flux_sub") -> Path:
    """Multi-page PDF, 4x4 cutouts per page, ordered by wavelength."""
    pixels = unpack_pixel_table(table, ra, dec)
    target_coords = target_pixel_coords(pixels, ra, dec)
    n_off_image = int((~target_coords["on_image"]).sum())
    n_too_few_pixels = pixels["imageid"].nunique() - len(target_coords)
    target_coords = (target_coords[target_coords["on_image"]]
                     .sort_values("wavelength").reset_index(drop=True))
    print(f"{len(target_coords)} images with target on image; skipped {n_off_image} "
          f"(target off image) and {n_too_few_pixels} (too few pixels)")

    pixels_by_image = dict(tuple(pixels.groupby("imageid")))
    n_rows = n_cols = 4
    per_page = n_rows * n_cols
    with PdfPages(output) as pdf:
        for page_start in range(0, len(target_coords), per_page):
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 15))
            for panel, ax in enumerate(axes.flatten()):
                image_index = page_start + panel
                if image_index >= len(target_coords):
                    ax.axis("off")
                    continue
                image = target_coords.iloc[image_index]
                cutout, col_start, row_start = build_cutout(
                    pixels_by_image[image["imageid"]], image["x"], image["y"],
                    half_width=half_width, column=column)
                title = f"{image['wavelength']:.3f} um · det {image['det']}\n{image['imageid']}"
                plot_pixel_cutout(cutout, image["x"], image["y"], col_start, row_start, ax,
                                  aperture_radius=aperture_radius,
                                  annulus_r_in=annulus_r_in, annulus_r_out=annulus_r_out,
                                  n_sigma=n_sigma, title=title)
            fig.suptitle(f"RA={ra}, Dec={dec} · {column} · page {page_start // per_page + 1}",
                         y=0.995)
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Cutout plots saved to {output}")
    return Path(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=PIXEL_SOURCE_EPILOG)
    add_pixel_source_arguments(parser)
    parser.add_argument("--output", default="pixel_cutouts.pdf")
    parser.add_argument("--half_width", type=int, default=10)
    parser.add_argument("--n_sigma", type=float, default=3)
    parser.add_argument("--column", default="flux_sub",
                        choices=["flux", "flux_sub", "zodi", "variance"])
    parser.add_argument("--aperture_radius", type=float, default=2)
    parser.add_argument("--annulus_r_in", type=float, default=4)
    parser.add_argument("--annulus_r_out", type=float, default=6)
    args = parser.parse_args()

    make_cutout_pdf_from_pixel_table(pixel_table_from_args(args), args.ra, args.dec,
                                     args.output, half_width=args.half_width,
                                     aperture_radius=args.aperture_radius,
                                     annulus_r_in=args.annulus_r_in,
                                     annulus_r_out=args.annulus_r_out,
                                     n_sigma=args.n_sigma, column=args.column)
