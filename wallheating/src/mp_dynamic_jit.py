import os
import sys
import time
from os.path import join
from multiprocessing import Pool
import numpy as np
from numba import njit

LOAD_DIR = "/dtu/projects/02613_2025/data/modified_swiss_dwellings/"
SIZE = 512
MAX_ITER = 20_000
ATOL = 1e-4


def load_data(load_dir, bid):
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(np.bool_)
    return u, interior_mask


@njit(cache=True)
def jacobi_jit(u0, interior_mask, max_iter, atol):
    u = u0.copy()
    u_new = u0.copy()

    # Precompute interior indices once
    rows, cols = np.where(interior_mask)

    for _ in range(max_iter):
        maxdiff = 0.0

        # Update only interior points (offset by +1 because of padding)
        for k in range(rows.size):
            i = rows[k] + 1
            j = cols[k] + 1

            val = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
            diff = abs(val - u[i, j])
            if diff > maxdiff:
                maxdiff = diff

            u_new[i, j] = val

        # Keep borders identical (cheap)
        u_new[0, :] = u[0, :]
        u_new[-1, :] = u[-1, :]
        u_new[:, 0] = u[:, 0]
        u_new[:, -1] = u[:, -1]

        # swap buffers
        u, u_new = u_new, u

        if maxdiff < atol:
            break

    return u


def worker(bid):
    u0, mask = load_data(LOAD_DIR, bid)
    u = jacobi_jit(u0, mask, MAX_ITER, ATOL)
    # stats not needed for timing, but keep one cheap reduction
    mean_temp = float(u[1:-1, 1:-1][mask].mean())
    return bid, mean_temp


def main():
    # Usage: python mp_dynamic_jit.py N P CHUNKSIZE
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    P = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    chunksize = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    with open(join(LOAD_DIR, "building_ids.txt"), "r") as f:
        bids = f.read().splitlines()[:N]

    t0 = time.perf_counter()
    with Pool(processes=P) as pool:
        for _ in pool.imap_unordered(worker, bids, chunksize=chunksize):
            pass
    t1 = time.perf_counter()

    elapsed = t1 - t0
    print(f"DYN+JIT N={N}, P={P}, chunksize={chunksize}, total_seconds={elapsed:.4f}, per_instance={elapsed/N:.4f}")


if __name__ == "__main__":
    main()
