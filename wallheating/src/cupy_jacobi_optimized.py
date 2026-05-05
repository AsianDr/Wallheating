import sys,time 
import numpy as np
import cupy as cp
from os.path import join

LOAD_DIR = "/dtu/projects/02613_2025/data/modified_swiss_dwellings/"
SIZE = 512
MAX_ITER = 20_000
ATOL = 1e-4

def load_data(load_dir, bid):
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(np.bool_)
    return u, interior_mask

def jacobi_cupy_optimized(u0, interior_mask, max_iter, atol):
    """Optimized CuPy Jacobi: cp.where instead of boolean mask indexing."""
    u = cp.asarray(u0)
    mask = cp.asarray(interior_mask)

    for _ in range(max_iter):
        u_new = 0.25 * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])

        # Use cp.where to update only interior points (single fused kernel)
        diff = cp.abs(u[1:-1, 1:-1] - u_new)
        masked_diff = cp.where(mask, diff, 0.0)
        delta = cp.max(masked_diff)

        u[1:-1, 1:-1] = cp.where(mask, u_new, u[1:-1, 1:-1])

        if delta < atol:
            break

    return cp.asnumpy(u)

def main():
    with open(join(LOAD_DIR, "building_ids.txt"), "r") as f:
        bids = f.read().splitlines()

    # Warmup
    u0, mask = load_data(LOAD_DIR, bids[0])
    _ = jacobi_cupy_optimized(u0, mask, 10, ATOL)

    for N in [10, 20, 30]:
        subset = bids[:N]
        t0 = time.perf_counter()
        for bid in subset:
            u0, mask = load_data(LOAD_DIR, bid)
            u = jacobi_cupy_optimized(u0, mask, MAX_ITER, ATOL)
        cp.cuda.Stream.null.synchronize()
        t1 = time.perf_counter()
        elapsed = t1 - t0
        print(f"CuPy-opt  N={N}, total_seconds={elapsed:.4f}, per_instance={elapsed/N:.4f}")

if __name__ == "__main__":
    main()up
    u0, mask = load_data(LOAD_DIR, bids[0])
    _ = jacobi_cupy_optimized(u0, mask, 10, ATOL)

    for N in [10, 20, 30]:
        subset = bids[:N]
        t0 = time.perf_counter()
        for bid in subset:
            u0, mask = load_data(LOAD_DIR, bid)
            u = jacobi_cupy_optimized(u0, mask, MAX_ITER, ATOL)
        cp.cuda.Stream.null.synchronize()
        t1 = time.perf_counter()
        elapsed = t1 - t0
        print(f"CuPy-opt  N={N}, total_seconds={elapsed:.4f}, per_instance={elapsed/N:.4f}")

if __name__ == "__main__":
    main()
