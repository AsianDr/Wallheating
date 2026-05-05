from os.path import join
import numpy as np

SIZE = 512
PAD = 2  # grid is 514x514 with padding

def load_data(load_dir: str, bid: str):
    u = np.zeros((SIZE + PAD, SIZE + PAD), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(bool)
    return u, interior_mask

def jacobi_numpy(u0: np.ndarray, interior_mask: np.ndarray, max_iter: int, atol: float):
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

def summary_stats(u: np.ndarray, interior_mask: np.ndarray):
    ui = u[1:-1, 1:-1][interior_mask]
    mean_temp = float(ui.mean())
    std_temp = float(ui.std())
    pct_above_18 = float((ui > 18).mean() * 100.0)
    pct_below_15 = float((ui < 15).mean() * 100.0)
    return mean_temp, std_temp, pct_above_18, pct_below_15