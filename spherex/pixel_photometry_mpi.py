"""MPI version of spherex.pixel_photometry --filename: talltable photometry for many sources.

Sources from --filename are dealt out round-robin across MPI ranks (source i goes to
rank i % size, as in main_mpi.py). Each rank queries talltable and runs photometry
for its own sources; rank 0 prints a combined summary at the end. Takes the same
options as spherex.pixel_photometry (except --ra/--dec/--parquet), e.g.

    mpirun -np $SLURM_NTASKS python -m spherex.pixel_photometry_mpi \\
        --filename sources.csv --method both --psf_dir /path/to/psfs \\
        --output_dir out/ --skip_existing --no_plots
"""
from __future__ import annotations

import time
from pathlib import Path

from mpi4py import MPI

from spherex.pixel_photometry import (build_parser, check_args, read_sources, run_sources,
                                      run_summary)

communicator = MPI.COMM_WORLD
rank = communicator.Get_rank()
n_ranks = communicator.Get_size()

if __name__ == "__main__":
    parser = build_parser()
    parser.description = __doc__.splitlines()[0]
    args = parser.parse_args()
    check_args(parser, args, require_filename=True)

    sources = read_sources(args)
    if rank == 0:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        print(f"{len(sources)} sources from {args.filename} across {n_ranks} MPI ranks", flush=True)
    communicator.Barrier()

    my_source_numbers = [source_number for source_number in range(1, len(sources) + 1)
                         if (source_number - 1) % n_ranks == rank]
    my_sources = [sources[source_number - 1] for source_number in my_source_numbers]

    run_start_time = time.perf_counter()
    n_done, n_skipped, failed_sources = run_sources(
        args, my_sources, source_numbers=my_source_numbers, n_total=len(sources),
        label=f"rank {rank}: ")
    elapsed_seconds = time.perf_counter() - run_start_time
    print(f"\nrank {rank}: " + run_summary(len(my_sources), elapsed_seconds,
                                          n_done, n_skipped, failed_sources), flush=True)

    rank_results = communicator.gather((n_done, n_skipped, failed_sources, elapsed_seconds), root=0)
    if rank == 0:
        total_done = sum(result[0] for result in rank_results)
        total_skipped = sum(result[1] for result in rank_results)
        all_failed = [name for result in rank_results for name in result[2]]
        slowest_rank_seconds = max(result[3] for result in rank_results)
        print("\nALL RANKS: " + run_summary(len(sources), slowest_rank_seconds,
                                            total_done, total_skipped, all_failed), flush=True)
