import argparse
import logging
from spherex.tables import ImagesTable, LATEST_QR_VERSION
from spherex.database.transactions import select_from_table
from spherex.database.constraints import DBQueryConstraints
from spherex.log import get_logger


logger = logging.getLogger(__name__)

def get_images_within_coordinates(ra: float,
                                  dec: float,
                                  qr_version: int = LATEST_QR_VERSION,
                                  mjd_min: float = None,
                                  mjd_max: float = None
                                  ):
    """
    Retrieve files within a certain radius of given coordinates from the database.

    :param ra: Right Ascension in degrees
    :param dec: Declination in degrees
    :param qr_version: QR version to filter on
    :param mjd_min: Minimum MJD to filter on
    :param mjd_max: Maximum MJD to filter on
    :return: List of file paths
    """
    constraints = DBQueryConstraints()
    if ra>355.0 or ra<5.0:
        # Only do q3c as postgis does not handle wrap around
        constraints.add_q3c_constraint(ra=ra, dec=dec,
                                       crossmatch_radius_arcsec=6 * 3600.0,
                                       ra_field_name="crval1",
                                       dec_field_name="crval2"
                                       )

    else:
        constraints.add_postgis_within_constraint(ra=ra,
                                                  dec=dec,
                                                  footprint_column_name='footprint')

        # Need q3c to get rid of bad wrap-arounds
        constraints.add_q3c_constraint(ra=ra,dec=dec,
                                       crossmatch_radius_arcsec=6*3600.0,
                                       ra_field_name="crval1",
                                       dec_field_name="crval2"
                                       )

    if mjd_min is not None:
        constraints.add_constraint('mjd_obs', '>=', mjd_min)

    if mjd_max is not None:
        constraints.add_constraint('mjd_obs', '<=', mjd_max)

    constraints.add_constraint('qr_version', qr_version)

    results = select_from_table(sql_table=ImagesTable,
                                db_constraints=constraints,
                                output_columns=['savepath']
                                )

    # replace 'kde10' with '' in savepaths
    results['savepath'] = results['savepath'].str.replace('/mnt/home/kde10/ceph/spherex',
                                                          '/mnt/home/spherex/ceph/', regex=False)
    print(f"Found {len(results)} files containing RA={ra}, Dec={dec}.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieve files within a certain radius of given coordinates.")
    parser.add_argument("--ra", type=float, required=True, help="Right Ascension in degrees")
    parser.add_argument("--dec", type=float, required=True, help="Declination in degrees")
    args = parser.parse_args()

    results = get_images_within_coordinates(ra=args.ra, dec=args.dec)
    logger = get_logger()
    logger.info(f"Found {len(results)} files containing RA={args.ra}, Dec={args.dec}.")