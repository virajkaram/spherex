"""Query and unpack SPHEREx pixels returned by talltable.

talltable returns a "tall" pyarrow.Table: one row per detector pixel per exposure
whose centre falls in the queried sky region. Columns:

    waveid      packed detector pixel: col = bits 0-10, row = bits 12-22, det = bits 24-26
    flux        surface brightness [MJy/sr] (IMAGE HDU; zodi NOT subtracted)
    variance    variance of flux [(MJy/sr)^2] (VARIANCE HDU)
    zodi        zodiacal light model [MJy/sr] (ZODI HDU)
    flags       FLAGS bitmask; bit 21 (2097152) = pixel near a known source
    hphigh      nested HEALPix index (level 22, nside 2**22, ~0.05") of the pixel centre
    imageid     identifies one exposure+detector image; group by it for a "cutout"
    wavelength  per-pixel LVF central wavelength [um] (with_wavelengths())
    bandwidth   per-pixel LVF bandwidth [um] (with_wavelengths())
"""
from __future__ import annotations

from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from talltable import PixelQuery, waveid_to_rowcoldet

HP_HIGH_NSIDE = 2**22

KNOWN_SOURCE_BIT = 21

# --- Bitmask for SPHEREx bad flags ---
BITMASK = (
    (1 << 0)  | (1 << 1)  | (1 << 2)  |
    (1 << 6)  | (1 << 7)  | (1 << 9)  |
    (1 << 10) | (1 << 11) | (1 << 15)
)


def query_pixels(ra: float, dec: float, radius_arcmin: float,
                 web: bool = False,
                 flag_mask: int | None = None) -> pa.Table:
    """Query talltable for all pixels within radius_arcmin of (ra, dec) [deg].

    flag_mask: keep pixels with (flags & flag_mask) == 0. Default (None) uses
    talltable's default (no bits set other than the known-source bit 21).
    Pass 0 to keep every pixel regardless of flags.
    """
    q = (PixelQuery(web=web)
         .disc(ra, dec, radius_arcmin)  # talltable takes the radius in arcmin
         .with_wavelengths())
    if flag_mask is not None:
        q = q.flags(custom_mask=flag_mask)
    return q.execute()


IMAGE_TIME_COLUMNS = ["obsid", "t_beg", "t_end", "mjd"]


def query_image_times(imageids, web: bool = False) -> pd.DataFrame:
    """Exposure times from talltable's images table, one row per imageid.

    Returns columns imageid, obsid, t_beg, t_end (MJD, exposure start and end, as
    stored by talltable) and mjd = (t_beg + t_end) / 2, the exposure midpoint;
    this matches the mjd IRSA gives in its spectrophotometry tables.

    Only the given imageids are looked up (one small query), rather than joining
    the times onto every pixel as PixelQuery.with_image() would. web=False reads
    $TALLTABLE_DB_DIR/image.parquet with DuckDB; web=True sends the query to the
    talltable service, where the table is called `images`.
    """
    unique_imageids = sorted({int(imageid) for imageid in imageids})
    if not unique_imageids:
        return pd.DataFrame(columns=["imageid"] + IMAGE_TIME_COLUMNS)
    id_list = ", ".join(str(imageid) for imageid in unique_imageids)
    if web:
        from talltable.client import sql_query
        query = f"SELECT imageid, obsid, t_beg, t_end FROM images WHERE imageid IN ({id_list})"
        image_times = sql_query(query, partitions=[]).to_pandas()
    else:
        import duckdb
        from talltable.paths import IMAGE_DB_PATH  # needs TALLTABLE_DB_DIR
        query = (f"SELECT imageid, obsid, t_beg, t_end FROM read_parquet('{IMAGE_DB_PATH}') "
                 f"WHERE imageid IN ({id_list})")
        image_times = duckdb.sql(query).df()
    image_times["imageid"] = image_times["imageid"].astype("int64")
    image_times["mjd"] = (image_times["t_beg"] + image_times["t_end"]) / 2
    return image_times[["imageid"] + IMAGE_TIME_COLUMNS]


def add_image_times(photometry: pd.DataFrame, image_times: pd.DataFrame | None) -> pd.DataFrame:
    """Add mjd, obsid, t_beg, t_end to a photometry table (one row per imageid),
    placed right after imageid. With image_times None, the columns are left empty."""
    if image_times is None:
        image_times = pd.DataFrame({"imageid": photometry["imageid"].astype("int64").unique()})
        for column in IMAGE_TIME_COLUMNS:
            image_times[column] = np.nan
    other_columns = [column for column in photometry.columns
                     if column not in IMAGE_TIME_COLUMNS]
    merged = photometry[other_columns].merge(image_times, on="imageid", how="left")
    imageid_position = other_columns.index("imageid") + 1
    ordered = (other_columns[:imageid_position] + ["mjd", "obsid", "t_beg", "t_end"]
               + other_columns[imageid_position:])
    return merged[ordered]


PIXEL_SOURCE_EPILOG = ("By default queries talltable and passes the table straight on in memory "
                       "(nothing written to disk); use --parquet to read a saved table instead.")


def add_pixel_source_arguments(parser, require_position: bool = True) -> None:
    """Add --ra/--dec and the talltable query (or --parquet) options to an argparse parser.
    require_position=False leaves --ra/--dec optional (for a caller that also takes a
    file of sources and checks the arguments itself)."""
    parser.add_argument("--ra", type=float, required=require_position)
    parser.add_argument("--dec", type=float, required=require_position)
    parser.add_argument("--radius_arcmin", type=float, default=2.0,
                        help="talltable query radius in arcmin (default 2). Keep it above "
                             "~1 arcmin: the annulus reaches annulus_r_out * 6.15 arcsec "
                             "(0.62 arcmin at the default 6 px) and the cutout corners ~1.5 "
                             "arcmin")
    parser.add_argument("--web", action="store_true",
                        help="query the talltable web service instead of the local database")
    parser.add_argument("--flag_mask", type=int, default=0,
                        help="talltable flag mask: keep pixels with (flags & mask) == 0. "
                             "Default 0 keeps all pixels, so bad pixels are flagged by "
                             "the photometry rather than silently missing. Pass -1 to "
                             "use talltable's own filter (no flags except bit 21)")
    parser.add_argument("--parquet", default=None,
                        help="read a saved talltable parquet file instead of querying")


def pixel_table_from_args(args, ra: float | None = None, dec: float | None = None) -> pa.Table:
    """The pixel table for parsed add_pixel_source_arguments options: read --parquet if
    given, otherwise query talltable around (ra, dec), default (args.ra, args.dec)."""
    ra = args.ra if ra is None else ra
    dec = args.dec if dec is None else dec
    if args.parquet is not None:
        pixel_table = load_pixel_table(args.parquet)
    else:
        pixel_table = query_pixels(ra, dec, args.radius_arcmin, web=args.web,
                                   flag_mask=None if args.flag_mask == -1 else args.flag_mask)
    print(f"{pixel_table.num_rows} pixels")
    return pixel_table


def save_pixel_table(table: pa.Table, path: str | Path) -> None:
    pq.write_table(table, path, compression="zstd")


def load_pixel_table(path: str | Path) -> pa.Table:
    return pq.read_table(path)


def _flag_bits(flags: int) -> tuple[int, ...]:
    return tuple(bit for bit in range(32) if flags & (1 << bit))


def unpack_pixel_table(table: pa.Table,
                       ra: float | None = None,
                       dec: float | None = None) -> pd.DataFrame:
    """Flatten a talltable pixel table into a DataFrame with decoded columns.

    Adds: row, col, det, pix_ra, pix_dec [deg], flux_sub = flux - zodi,
    flag_bits (tuple of set bits), is_bad (flags & BITMASK), and, if ra/dec
    are given, sep_arcsec from the target.
    """
    pixels = table.to_pandas()

    row, col, det = waveid_to_rowcoldet(pixels["waveid"].to_numpy())
    pixels["row"] = np.asarray(row, dtype=np.int16)
    pixels["col"] = np.asarray(col, dtype=np.int16)
    pixels["det"] = np.asarray(det, dtype=np.int8)

    pix_ra, pix_dec = hp.pix2ang(HP_HIGH_NSIDE, pixels["hphigh"].to_numpy(),
                                 nest=True, lonlat=True)
    pixels["pix_ra"] = pix_ra
    pixels["pix_dec"] = pix_dec

    pixels["flux_sub"] = pixels["flux"] - pixels["zodi"]

    # map over unique values only; flags take few distinct values
    bits_by_flag_value = {value: _flag_bits(int(value)) for value in pixels["flags"].unique()}
    pixels["flag_bits"] = pixels["flags"].map(bits_by_flag_value)
    pixels["is_bad"] = (pixels["flags"].to_numpy() & BITMASK) != 0

    if ra is not None and dec is not None:
        # haversine separation
        target_ra, target_dec = np.radians(ra), np.radians(dec)
        pixel_ra, pixel_dec = np.radians(pix_ra), np.radians(pix_dec)
        haversine = (np.sin((pixel_dec - target_dec) / 2) ** 2
                     + np.cos(target_dec) * np.cos(pixel_dec)
                     * np.sin((pixel_ra - target_ra) / 2) ** 2)
        pixels["sep_arcsec"] = np.degrees(2 * np.arcsin(np.sqrt(haversine))) * 3600.0

    return pixels


def _tangent_plane_arcsec(ra, dec, center_ra, center_dec):
    """gnomonic projection of (ra, dec) about (center_ra, center_dec) -> (xi, eta) [arcsec]"""
    ra, dec, center_ra, center_dec = map(np.radians, (ra, dec, center_ra, center_dec))
    cos_dist = (np.sin(center_dec) * np.sin(dec)
                + np.cos(center_dec) * np.cos(dec) * np.cos(ra - center_ra))
    xi = np.cos(dec) * np.sin(ra - center_ra) / cos_dist
    eta = (np.cos(center_dec) * np.sin(dec)
           - np.sin(center_dec) * np.cos(dec) * np.cos(ra - center_ra)) / cos_dist
    return np.degrees(xi) * 3600.0, np.degrees(eta) * 3600.0


# TODO: once the image-header table (the `images` SQL table) is available,
#   compute each image's target (x, y) from its own WCS header instead of the
#   hphigh fit below: build an astropy.wcs.WCS from the header row (TAN-SIP:
#   ctype*, crpix*, crval*, cdelt*, pc*, a_*/b_*/ap_*/bp_*) and call
#   world_to_pixel_values(ra, dec), as utils.get_image_coords_from_file does
#   for FITS files.
#   Join key: talltable imageid == IRSA lvf_id, which decodes to the
#   observation ID, e.g. 202528102048031 <-> 2025W28_1B_0480_3/D1
#   (year, week, group digit, letter as 01/02/.., 4-digit observation,
#   exposure, detector).
#   Why: this fit inherits talltable's stored astrometry. Against IRSA
#   x_image/y_image it agrees to a median of 0.01 px, but exposure
#   202533203016016 was off by 2.4 px (source missed, qfit ~ 99).
#   Keep the hphigh fit as a fallback, and report the difference between the
#   two positions as a per-image check.
def target_pixel_coords(pixels: pd.DataFrame, ra: float, dec: float,
                        min_pixels: int = 20) -> pd.DataFrame:
    """Detector (x=col, y=row) position of (ra, dec) on each image.

    Fits an affine map (col, row) -> tangent-plane (xi, eta) about the target
    to each imageid's pixels (local WCS from hphigh positions), then solves for
    the pixel at xi = eta = 0. `pixels` must come from unpack_pixel_table.
    """
    rows = []
    for imageid, image_pixels in pixels.groupby("imageid"):
        if len(image_pixels) < min_pixels:
            continue
        col = image_pixels["col"].to_numpy(float)
        row = image_pixels["row"].to_numpy(float)
        xi, eta = _tangent_plane_arcsec(image_pixels["pix_ra"].to_numpy(),
                                        image_pixels["pix_dec"].to_numpy(), ra, dec)
        design = np.c_[col, row, np.ones_like(col)]
        xi_coeffs, *_ = np.linalg.lstsq(design, xi, rcond=None)
        eta_coeffs, *_ = np.linalg.lstsq(design, eta, rcond=None)
        residual_arcsec = np.hypot(design @ xi_coeffs - xi, design @ eta_coeffs - eta)
        # linear part of the map: arcsec per pixel along col and row
        pix_to_sky = np.array([[xi_coeffs[0], xi_coeffs[1]],
                               [eta_coeffs[0], eta_coeffs[1]]])
        x, y = np.linalg.solve(pix_to_sky, -np.array([xi_coeffs[2], eta_coeffs[2]]))
        dist_to_target_pix = np.hypot(col - x, row - y)
        near_target = dist_to_target_pix < 1.0
        rows.append({
            "imageid": imageid,
            "det": int(image_pixels["det"].iloc[0]),
            "x": x,
            "y": y,
            "wavelength": (float(np.median(image_pixels["wavelength"].to_numpy()[near_target]))
                           if near_target.any() else np.nan),
            "n_pix": len(image_pixels),
            "pix_scale_arcsec": float(np.sqrt(abs(np.linalg.det(pix_to_sky)))),
            "fit_rms_arcsec": float(np.sqrt(np.mean(residual_arcsec ** 2))),
            "on_image": bool(dist_to_target_pix.min() < 1.0),
        })
    return pd.DataFrame(rows)


def build_cutout(image_pixels: pd.DataFrame, x: float, y: float, half_width: int = 10,
                 column: str = "flux_sub", fill=np.nan) -> tuple[np.ndarray, int, int]:
    """2D array of `column` around (x, y) from one image's pixels, indexed
    [row - row_start, col - col_start]. Pixels absent from the table get `fill`
    (NaN by default; pass e.g. 0 for an integer flags cutout).

    Returns (cutout, col_start, row_start).
    """
    col_start = int(np.round(x)) - half_width
    row_start = int(np.round(y)) - half_width
    side = 2 * half_width
    values = image_pixels[column].to_numpy()
    dtype = float if isinstance(fill, float) else values.dtype
    cutout = np.full((side, side), fill, dtype=dtype)
    col_in_cutout = image_pixels["col"].to_numpy() - col_start
    row_in_cutout = image_pixels["row"].to_numpy() - row_start
    inside = ((col_in_cutout >= 0) & (col_in_cutout < side)
              & (row_in_cutout >= 0) & (row_in_cutout < side))
    cutout[row_in_cutout[inside], col_in_cutout[inside]] = values[inside]
    return cutout, col_start, row_start


def summarize_pixel_table(pixels: pd.DataFrame) -> pd.DataFrame:
    """One row per imageid: detector, pixel count, wavelength, separation, flags."""
    agg = {
        "det": ("det", "first"),
        "n_pix": ("waveid", "size"),
        "wavelength_med": ("wavelength", "median"),
        "wavelength_min": ("wavelength", "min"),
        "wavelength_max": ("wavelength", "max"),
        "n_bad": ("is_bad", "sum"),
        "flags_unique": ("flags", lambda flag_values: sorted(flag_values.unique().tolist())),
    }
    if "sep_arcsec" in pixels:
        agg["sep_min_arcsec"] = ("sep_arcsec", "min")
    return (pixels.groupby("imageid").agg(**agg)
            .sort_values("wavelength_med").reset_index())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parquet", help="parquet file saved from a talltable query")
    parser.add_argument("--ra", type=float)
    parser.add_argument("--dec", type=float)
    args = parser.parse_args()

    pixels = unpack_pixel_table(load_pixel_table(args.parquet), args.ra, args.dec)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(f"{len(pixels)} pixels, {pixels['imageid'].nunique()} images, "
          f"detectors {sorted(pixels['det'].unique().tolist())}")
    print(pixels.head(10))
    print(summarize_pixel_table(pixels))
