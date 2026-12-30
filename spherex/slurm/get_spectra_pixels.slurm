#!/bin/bash
# Talltable (pixel-table) photometry for every source in a CSV, spread over MPI ranks.
# Edit TARGETS, OUTPUT_DIR and PSF_DIR below. Resubmitting the same job resumes it:
# --skip_existing skips sources whose spectrum CSV is already in OUTPUT_DIR.
#SBATCH --job-name=spherex_pixel_spectra
#SBATCH --output=logs/spherex_pixel_spectra_%j.out
#SBATCH --error=logs/spherex_pixel_spectra_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=10
#SBATCH --partition=cca

source /mnt/home/vkarambelkar/.bashrc
module load openmpi python-mpi
source /mnt/home/vkarambelkar/spherex/.venv/bin/activate

TARGETS=/mnt/home/vkarambelkar/spherex_targets/neowise_fritz_sources_20260626.csv    # columns: name, ra, dec
OUTPUT_DIR=/mnt/home/vkarambelkar/ceph/spherex_spectra/neowise_fritz_20261230_talltable
PSF_DIR=/mnt/home/vkarambelkar/spherex_psfs                     # epsf_det{1..6}.fits
TALLTABLE_DB_DIR=/mnt/sdceph/users/spherex/talltable

# talltable's local database: needs TALLTABLE_DB_DIR set (e.g. in .bashrc or a .env file)
echo "Starting talltable photometry on $SLURM_NTASKS ranks"
mpirun -np $SLURM_NTASKS python -m spherex.pixel_photometry_mpi \
    --filename "$TARGETS" \
    --output_dir "$OUTPUT_DIR" \
    --method both --psf_dir "$PSF_DIR" \
    --skip_existing --no_plots
echo "Talltable photometry finished"
