"""Aperture photometry on in-memory images (shared by the FITS and pixel-table paths).

Kept free of database / SPHEREX_OUTPUT_DIR imports so it can be used anywhere.
"""
import numpy as np
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry

from spherex.pixel_table import BITMASK

APERTURE_RADIUS = 2  # pixels
ANNULUS_R_IN = 2.0 * APERTURE_RADIUS
ANNULUS_R_OUT = 3.0 * APERTURE_RADIUS

ARCSEC_PER_PIX = 6.15
PIX_AREA_SR = (ARCSEC_PER_PIX / 3600 * np.pi / 180) ** 2


def aperture_photometry_on_arrays(flux_img: np.ndarray,
                                  var_img: np.ndarray,
                                  flags_img: np.ndarray,
                                  x: float, y: float,
                                  aperture_radius: float = APERTURE_RADIUS,
                                  annulus_inner_radius: float = ANNULUS_R_IN,
                                  annulus_outer_radius: float = ANNULUS_R_OUT,
                                  mask_nonfinite: bool = False,
                                  exclude_flagged: bool = False,
                                  ) -> dict:
    """Aperture photometry at (x, y) on a zodi-subtracted surface-brightness
    image [MJy/sr] and its variance, with local annulus background subtraction.

    mask_nonfinite: exclude NaN/inf pixels (e.g. pixels missing from a talltable
    query) from the sums instead of letting them propagate.
    exclude_flagged: also exclude BITMASK-flagged pixels from the aperture sums
    and the background median (implies mask_nonfinite). `flagged` is then set
    only when a flagged or missing pixel lies inside the aperture (where leaving
    it out lowers the sum); flagged pixels in the annulus are just dropped.
    Default False keeps the original behaviour: flagged pixels are summed and
    any BITMASK pixel in the aperture or annulus sets `flagged`.
    """
    aperture = CircularAperture([(x, y)], r=aperture_radius)
    annulus = CircularAnnulus([(x, y)], r_in=annulus_inner_radius,
                              r_out=annulus_outer_radius)

    # Evaluate masks across full image shape
    aper_mask = aperture.to_mask(method="center")[0].to_image(shape=flags_img.shape).astype(bool)
    annulus_mask = annulus.to_mask(method="center")[0].to_image(shape=flags_img.shape).astype(bool)

    is_flagged_src = np.any(flags_img[aper_mask] & BITMASK)
    is_flagged_bkg = np.any(flags_img[annulus_mask] & BITMASK)
    is_flagged = bool(is_flagged_src or is_flagged_bkg)

    finite = np.isfinite(flux_img) & np.isfinite(var_img)
    n_missing_aper = int(np.sum(aper_mask & ~finite))
    n_missing_bkg = int(np.sum(annulus_mask & ~finite))
    bad_pixel = (flags_img & BITMASK) != 0
    n_flagged_aper = int(np.sum(aper_mask & bad_pixel))
    n_flagged_bkg = int(np.sum(annulus_mask & bad_pixel))
    if exclude_flagged:
        phot_mask = ~finite | bad_pixel
        is_flagged = bool(n_flagged_aper > 0 or n_missing_aper > 0)
    else:
        phot_mask = ~finite if mask_nonfinite else None

    # Photometry
    flux_tbl = aperture_photometry(flux_img, aperture, mask=phot_mask)
    var_tbl = aperture_photometry(var_img, aperture, mask=phot_mask)
    flux = flux_tbl["aperture_sum"][0]
    flux_err = np.sqrt(var_tbl["aperture_sum"][0]) if flux > 0 else 0.0

    bkg_var_tbl = aperture_photometry(var_img, annulus, mask=phot_mask)
    bkg_var_total = bkg_var_tbl["aperture_sum"][0]
    bkg_area = float(annulus.area)
    bkg_median_perpix, bkg_var_perpix, n_bkg = 0.0, 0.0, 0.0
    if np.isfinite(bkg_area) and (bkg_area > 0):
        if exclude_flagged:
            background_pixels = flux_img[annulus_mask & finite & ~bad_pixel]
            bkg_median_perpix = np.median(background_pixels) if background_pixels.size else np.nan
        else:
            bkg_median_perpix = np.nanmedian(flux_img[annulus_mask])
        bkg_var_perpix = bkg_var_total / bkg_area
        n_bkg = bkg_area

    aperture_area = float(aperture.area)
    flux_total_bkgsub = flux - bkg_median_perpix * aperture_area
    if bkg_area > 0:
        var_bkg = (bkg_var_perpix * aperture_area**2) / n_bkg
    else:
        var_bkg = 0.0
    flux_err_bkgsub = np.sqrt(flux_err**2 + var_bkg)
    flux_err_bkgsub = max(0.0, flux_err_bkgsub)

    # MJy/sr summed over pixels -> Jy
    return {
        "flux_jy": flux * PIX_AREA_SR * 1e6,
        "flux_err_jy": flux_err * PIX_AREA_SR * 1e6,
        "flux_bkgsub_jy": flux_total_bkgsub * PIX_AREA_SR * 1e6,
        "flux_bkgsub_err_jy": flux_err_bkgsub * PIX_AREA_SR * 1e6,
        "flagged": is_flagged,
        "n_missing_aper": n_missing_aper,
        "n_missing_bkg": n_missing_bkg,
        "n_flagged_aper": n_flagged_aper,
        "n_flagged_bkg": n_flagged_bkg,
    }
