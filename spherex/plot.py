import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import logging
matplotlib.use('Agg')  # Use non-interactive backend

logger = logging.getLogger(__name__)

def plot_spectrum(photometry_df: pd.DataFrame, ra: float, dec: float,
                    output_plotname: str):
    fig = plt.figure(figsize=(8, 5))
    unflagged = photometry_df[~photometry_df["flagged"]]
    flagged = photometry_df[photometry_df["flagged"]]

    plt.errorbar(unflagged["wavelength_um"], unflagged["flux_jy"],
                 yerr=unflagged["flux_err_jy"], fmt='.', capsize=3, label="No bkg sub",
                 color='black')
    plt.scatter(flagged["wavelength_um"], flagged["flux_jy"],
                color='red', marker='x', s=40, label="")

    plt.errorbar(unflagged["wavelength_um"], unflagged["flux_bkgsub_jy"],
                 yerr=unflagged["flux_bkgsub_err_jy"], fmt='.', capsize=3, label="Bkg sub",
                 color='green')
    plt.scatter(flagged["wavelength_um"], flagged["flux_bkgsub_jy"],
                color='red', marker='x', s=40, label="")

    plotted_flux = pd.concat([photometry_df["flux_jy"], photometry_df["flux_bkgsub_jy"]])
    if (plotted_flux > 0).any():
        plt.yscale("log")
    else:
        logger.warning("No positive flux values to plot; using a linear y-axis instead of log.")

    plt.xlabel("Wavelength (µm)")
    plt.ylabel("Flux (Jy)")
    plt.title(f"SPHEREx Spectrum at RA={ra:.6f}, Dec={dec:.6f}")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_plotname)
    plt.close(fig)


def plot_spectrum_psf(photometry_df: pd.DataFrame, ra: float, dec: float,
                      output_plotname: str):
    """PSF-fit spectrum (flux_psf_jy); overlays the aperture background-subtracted
    flux when the table also has it. Flagged PSF points are red crosses."""
    flag_column = "flagged_psf" if "flagged_psf" in photometry_df else "flagged"
    flagged_mask = photometry_df[flag_column].fillna(True).astype(bool)
    unflagged = photometry_df[~flagged_mask]
    flagged = photometry_df[flagged_mask]

    fig = plt.figure(figsize=(8, 5))
    if "flux_bkgsub_jy" in photometry_df:
        plt.errorbar(photometry_df["wavelength_um"], photometry_df["flux_bkgsub_jy"],
                     yerr=photometry_df["flux_bkgsub_err_jy"], fmt='.', capsize=0,
                     color='green', alpha=0.35, label="Aperture (bkg sub)")
    plt.errorbar(unflagged["wavelength_um"], unflagged["flux_psf_jy"],
                 yerr=unflagged["flux_psf_err_jy"], fmt='.', capsize=3,
                 color='black', label="PSF fit")
    plt.scatter(flagged["wavelength_um"], flagged["flux_psf_jy"],
                color='red', marker='x', s=40, label="PSF fit (flagged)")

    if (photometry_df["flux_psf_jy"] > 0).any():
        plt.yscale("log")
    else:
        logger.warning("No positive PSF flux values to plot; using a linear y-axis instead of log.")

    plt.xlabel("Wavelength (µm)")
    plt.ylabel("Flux (Jy)")
    plt.title(f"SPHEREx PSF-fit spectrum at RA={ra:.6f}, Dec={dec:.6f}")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_plotname)
    plt.close(fig)
