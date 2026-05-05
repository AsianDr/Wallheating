import os
import sys
import time
from os.path import join
from multiprocessing import Pool
import numpy as np

LOAD_DIR = "/dtu/projects/02613_2025/data/modified_swiss_dwellings/"
SIZE = 512
MAX_ITER = 20_000
ATOL = 1e-4


def load_data(load_dir, bid):
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(bool)
    return u, interior_mask


def jacobi(u0, interior_mask, max_iter=MAX_ITER, atol=ATOL):
    u = u0.copy()
    for _ in range(max_iter):
        u_new = 0.25 * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
        new_vals = u_new[interior_mask]
        old_vals = u[1:-1, 1:-1][interior_mask]
        delta = np.max(np.abs(old_vals - new_vals))
        u[1:-1, 1:-1][interior_mask] = new_vals
        if delta < atol:
            break
    return u


def summary_stats(u, interior_mask):
    ui = u[1:-1, 1:-1][interior_mask]
    return float(ui.mean())


def worker(bid):
    u0, mask = load_data(LOAD_DIR, bid)
    u = jacobi(u0, mask)
    m = summary_stats(u, mask)
    return bid, m


def main():
    # Usage: python mp_dynamic.py N P CHUNKSIZE
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    P = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    chunksize = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    with open(join(LOAD_DIR, "building_ids.txt"), "r") as f:
        bids = f.read().splitlines()[:N]

    t0 = time.perf_counter()
    with Pool(processes=P) as pool:
        # dynamic scheduling: tasks are handed out as workers finish
        for _ in pool.imap_unordered(worker, bids, chunksize=chunksize):
            pass
    t1 = time.perf_counter()

    elapsed = t1 - t0
    print(
        f"DYNAMIC N={N}, P={P}, chunksize={chunksize}, "
        f"total_seconds={elapsed:.4f}, per_instance={elapsed/N:.4f}"
    )


if __name__ == "__main__":
    main()
