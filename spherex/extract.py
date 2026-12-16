from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
import logging
from astropy import log
from spherex.cutouts import make_cutout_plots_from_filelist
from spherex.retrieve_files import get_images_within_coordinates
from spherex.plot import plot_spectrum
from spherex.utils import get_timetagged_output_dir, BASE_OUTPUT_DIR
from spherex.tables import LATEST_QR_VERSION


from spherex.utils import get_image_coords_from_file

log.setLevel("WARNING")

logger = logging.getLogger(__name__)

APERTURE_RADIUS = 2  # pixels
ANNULUS_R_IN = 2.0 * APERTURE_RADIUS
ANNULUS_R_OUT = 3.0 * APERTURE_RADIUS

# --- Bitmask for SPHEREx bad flags ---
BITMASK = (
    (1 << 0)  | (1 << 1)  | (1 << 2)  |
    (1 << 6)  | (1 << 7)  | (1 << 9)  |
    (1 << 10) | (1 << 11) | (1 << 15)
)


def aperture_photometry_on_file(x: float, y: float,
                                filepath: Path,
                                aperture_radius: float = APERTURE_RADIUS,
                                annulus_inner_radius: float = ANNULUS_R_IN,
                                annulus_outer_radius: float = ANNULUS_R_OUT,
                                ):
    (lam, dlam, flux_jy, flux_err_jy, flux_bkgsub_jy,
     flux_err_bkgsub_jy, is_masked) = (np.nan, np.nan, np.nan, np.nan, np.nan,
                                       np.nan, True)
    try:
        with fits.open(filepath, memmap=False) as hdul:
            flux_img = hdul["IMAGE"].data
            var_img = hdul["VARIANCE"].data
            flags_img = hdul["FLAGS"].data
            zodi_img = hdul["ZODI"].data
            flux_img -= zodi_img

            logger.debug(f"Median of the zodiacal subtracted image"
                         f" is {np.nanmedian(flux_img):.3e}")

            aperture = CircularAperture([(x, y)], r=aperture_radius)
            annulus = CircularAnnulus([(x, y)], r_in=annulus_inner_radius,
                                      r_out=annulus_outer_radius)

            # Evaluate mask across full image shape
            mask = aperture.to_mask(method="center")[0]
            aper_mask = mask.to_image(shape=flags_img.shape).astype(bool)
            annulus_mask = annulus.to_mask(method="center")[0].to_image(shape=flags_img.shape).astype(bool)

            aper_flags = flags_img[aper_mask]
            is_flagged = np.any(aper_flags & BITMASK)

            is_flagged_src = np.any(flags_img[aper_mask] & BITMASK)
            is_flagged_bkg = np.any(flags_img[annulus_mask] & BITMASK)
            is_flagged = bool(is_flagged_src or is_flagged_bkg)

            # Photometry
            flux_tbl = aperture_photometry(flux_img, aperture)
            var_tbl = aperture_photometry(var_img, aperture)
            flux = flux_tbl["aperture_sum"][0]
            flux_err = np.sqrt(var_tbl["aperture_sum"][0]) if flux > 0 else 0.0

            # bkg_flux_tbl = aperture_photometry(flux_img, annulus)
            bkg_var_tbl = aperture_photometry(var_img, annulus)
            # bkg_flux_total = bkg_flux_tbl["aperture_sum"][0]
            bkg_var_total = bkg_var_tbl["aperture_sum"][0]
            bkg_area = float(annulus.area)
            bkg_median_perpix, bkg_var_perpix, n_bkg = 0.0, 0.0, 0.0
            if np.isfinite(bkg_area) and (bkg_area > 0):
                bkg_median_perpix = np.nanmedian(
                    flux_img[annulus_mask])  # bkg_flux_total / bkg_area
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

            wave_wcs = WCS(hdul[1].header, hdul, key='W')
            lam, dlam = wave_wcs.wcs_pix2world(x, y, 0)

            arcsec_per_pix = 6.15
            pix_area_sr = (arcsec_per_pix / 3600 * np.pi / 180) ** 2
            flux_jy = flux * pix_area_sr * 1e6
            flux_err_jy = flux_err * pix_area_sr * 1e6
            flux_bkgsub_jy = flux_total_bkgsub * pix_area_sr * 1e6
            flux_err_bkgsub_jy = flux_err_bkgsub * pix_area_sr * 1e6

    except Exception as e:
        logger.error(f"Failed on {filepath}: {e}")

    return lam, dlam, flux_jy, flux_err_jy, flux_bkgsub_jy, flux_err_bkgsub_jy, is_flagged, hdul[1].header['MJD-OBS']


def perform_aperture_photometry_on_list(ra: float, dec: float,
                                        filelist: list,
                                        aperture_radius: float = APERTURE_RADIUS,
                                        annulus_inner_radius: float = ANNULUS_R_IN,
                                        annulus_outer_radius: float = ANNULUS_R_OUT,
                                        ) -> pd.DataFrame:
    results = []
    logger.debug(f"Running aperture photometry for RA={ra}, Dec={dec} on {len(filelist)} files.")
    for filepath in filelist:
        try:
            x, y = get_image_coords_from_file(ra, dec, filepath)
            (lam, dlam, flux_jy_val, flux_err_jy_val, flux_bkgsub_jy_val, flux_bkgsub_err_jy_val,
             is_masked, mjd) = aperture_photometry_on_file(x, y, filepath,
                                                      aperture_radius=aperture_radius,
                                                      annulus_inner_radius=annulus_inner_radius,
                                                      annulus_outer_radius=annulus_outer_radius,
                                                      )
            results.append({
                "x": x,
                "y": y,
                "ra": ra,
                "dec": dec,
                "file": filepath.as_posix(),
                "wavelength_um": lam,
                "bandwidth_um": dlam,
                "flux_jy": flux_jy_val,
                "flux_err_jy": flux_err_jy_val,
                "flux_bkgsub_jy": flux_bkgsub_jy_val,
                "flux_bkgsub_err_jy": flux_bkgsub_err_jy_val,
                "flagged": is_masked,
                "mjd": mjd,
            })
            logger.debug(f"Processed {filepath}: λ={lam:.3f} µm, "
                         f"Flux={flux_jy_val:.3e} Jy {'(FLAGGED)' if is_masked else ''}")
        except ValueError as ve:
            logger.warning(f"Skipping {filepath}: {ve}")
        except Exception as e:
            logger.error(f"Error processing {filepath}: {e}")
    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        results_df = results_df.sort_values("wavelength_um").reset_index(drop=True)
    return results_df


def extract_aperture_photometry(ra, dec,
                                aperture_radius=APERTURE_RADIUS,
                                annulus_inner_radius=ANNULUS_R_IN,
                                annulus_outer_radius=ANNULUS_R_OUT,
                                name="source",
                                output_dir: Path=get_timetagged_output_dir(BASE_OUTPUT_DIR),
                                plot_cutouts: bool=False,
                                qr_version: int = LATEST_QR_VERSION,
                                mjd_min: float = None, mjd_max: float = None,
                                max_files: int = 10000,
                                ):
    """
    Main function to extract aperture photometry from images within a certain radius of given coordinates.
    """
    xmatch_filenames_df = get_images_within_coordinates(ra=ra, dec=dec,
                                                        qr_version=qr_version, 
                                                        mjd_min=mjd_min, mjd_max=mjd_max)
    logger.debug(f"Found {len(xmatch_filenames_df)} files.")

    if len(xmatch_filenames_df) > max_files:
        raise ValueError(f"Found {len(xmatch_filenames_df)} files, which exceeds the maximum limit of {max_files}. "
                         f"Please refine your search criteria.")
    
    if len(xmatch_filenames_df) > 0:
        file_paths = [Path(x) for x in xmatch_filenames_df['savepath'].tolist()]
        logger.debug(f"Performing aperture photometry on {len(file_paths)} images.")
        photometry_results = perform_aperture_photometry_on_list(ra=ra,
                                                                 dec=dec,
                                                                 filelist=file_paths,
                                                                 aperture_radius=aperture_radius,
                                                                 annulus_inner_radius=annulus_inner_radius,
                                                                 annulus_outer_radius=annulus_outer_radius,
                                                                 )
        photometry_filename = output_dir / f"spectrum_{name}_ra{ra:.5f}_dec{dec:.5f}.csv"
        photometry_results.to_csv(photometry_filename,
                                  index=False)
        plot_spectrum(photometry_results, ra=ra, dec=dec,
                      output_plotname=f"{output_dir}/spectrum_{name}_ra{ra:.5f}_dec{dec:.5f}.pdf")

        if plot_cutouts:
            cutout_plotname = Path(output_dir) / f"cutouts_{name}_ra{ra:.5f}_dec{dec:.5f}.pdf"
            photometry_results = pd.read_csv(photometry_filename)
            if len(photometry_results) > 0:
                output_plotname = cutout_plotname.as_posix()
                text_strings = [f"{round(row['wavelength_um'], 3)} um" for idx, row in photometry_results.iterrows()]
                make_cutout_plots_from_filelist(photometry_results['file'].to_list(),
                                                ra, dec,
                                                output_plotname,
                                                title_text=text_strings,
                                                aperture_radius=aperture_radius,
                                                annulus_r_in=annulus_inner_radius,
                                                annulus_r_out=annulus_outer_radius,
                                                )
                logger.info(f"Saved cutout plots to {output_plotname}")
        logger.debug("Aperture photometry completed.")

    else:
        logger.debug("No images found to perform aperture photometry.")
