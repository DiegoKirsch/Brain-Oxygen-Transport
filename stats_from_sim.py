import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max
from scipy.signal import find_peaks

# ----------------------------
# Constants and global params
# ----------------------------
D = 4e-5             # Diffusion coefficient in cm^2/s
ALPHA = 1.39 / 1000  # Solubility coefficient in mLO2/mmHg/cm^3
SIGMA_SMOOTH = 6     # Gaussian smoothing sigma (pixels)
NOISE_STD = 2        # Additive Gaussian noise (mmHg)
SPACING = 1          # microns per pixel (assumed 1 throughout)
assert SPACING == 1, "This analysis assumes 1 µm per pixel."

# Radii grids used by the estimators
r_values_1 = np.arange(1, 27 + 2 + 2, 1)     # candidate radii for R_art (µm)
r_values_2 = np.arange(1 + 64, 125 + 5, 1)   # candidate radii for R_t (µm)

# Detection thresholds (tuned on simulations; adjust as needed)
SMOOTH_CORRECTION     = 6 - 1
DERIV_THRESH          = 1.1e-2               # |dp/dr| gate for R_t candidates
CLIP_THRESH_SINGLE    = 27                   # % in-bounds gate (single center)
CLIP_THRESH_MULTI     = 27                   # % in-bounds gate (multi center)
R_ART_MIN_PEAK        = 0.33                 # min peak height in -dp/dr for R_art
R_TISSUE_D2_THRESH    = 1.7e-2               # |d^2p/dr^2| gate for R_t
TOLERANCE_FRAC        = 0.10                 # half-sector tolerance for occupancy
R_ART_CONTAIN_TOL_FRAC= 0.10                 # containment tolerance for R_art

# ----------------------------
# Krogh–Erlang 2D model
# ----------------------------
def krogh_2d(x, y, source_params):
    """
    source_params: (x0, y0, CMRO2 [µmol/min], Rt_um, pO2_art [mmHg], R_art_um)
    Returns: (pO2 map, boundary value at r>Rt)
    """
    x0, y0, CMRO2, Rt_um, pO2_art, R_art_um = source_params
    CMRO2_sec = CMRO2 / 60.0
    r_um = np.sqrt((x - x0)**2 + (y - y0)**2)
    r_cm = r_um * 1e-4
    Rt_cm = Rt_um * 1e-4
    R_art_cm = R_art_um * 1e-4

    pO2 = np.full_like(r_cm, np.nan)
    inside = r_cm <= R_art_cm
    outside = r_cm > R_art_cm

    pO2[inside] = pO2_art
    pO2[outside] = pO2_art + (CMRO2_sec / (D * ALPHA)) * (
        (r_cm[outside]**2 - R_art_cm**2) / 4.0 -
        (Rt_cm**2 / 2.0) * np.log(r_cm[outside] / R_art_cm)
    )

    boundary_value = pO2_art + (CMRO2_sec / (D * ALPHA)) * (
        (Rt_cm**2 - R_art_cm**2) / 4.0 - (Rt_cm**2 / 2.0) * np.log(Rt_cm / R_art_cm)
    )
    pO2[r_um > Rt_um] = boundary_value
    return pO2, boundary_value

# ----------------------------
# Radial profiles (sampling along circles)
# ----------------------------
def circle_profile(P, X, Y, xc, yc, r_values):
    radii = np.array(r_values)
    means = np.full_like(radii, np.nan, dtype=float)
    for i, r in enumerate(radii):
        theta = np.linspace(0., 2*np.pi, 75*int(np.ceil(2*np.pi*r)), endpoint=False)
        x_idx = np.clip(np.round(xc + r*np.cos(theta)).astype(int), 0, X.shape[1]-1)
        y_idx = np.clip(np.round(yc + r*np.sin(theta)).astype(int), 0, Y.shape[0]-1)
        means[i] = np.nanmean(P[y_idx, x_idx])
    return radii, means

def half_circle_profile(P, X, Y, xc, yc, xc2, yc2, r_values):
    dx, dy = xc - xc2, yc - yc2
    theta0 = np.arctan2(dy, dx)
    radii = np.array(r_values)
    means = np.full_like(radii, np.nan, dtype=float)
    per_clip = np.zeros_like(radii, dtype=float)
    max_y, max_x = P.shape[0]-1, P.shape[1]-1

    for i, r in enumerate(radii):
        theta = np.linspace(0., 2*np.pi, 75*int(np.ceil(2*np.pi*r)), endpoint=False)
        x_circle = xc + r*np.cos(theta)
        y_circle = yc + r*np.sin(theta)
        angles = np.arctan2(y_circle - yc, x_circle - xc)
        mask = np.cos(angles - theta0) > 0

        x_sel = x_circle[mask]
        y_sel = y_circle[mask]
        x_idx_raw = np.round(x_sel).astype(int)
        y_idx_raw = np.round(y_sel).astype(int)

        oob_mask = (x_idx_raw < 0) | (x_idx_raw > max_x) | (y_idx_raw < 0) | (y_idx_raw > max_y)
        per_clip[i] = 100.0 * int(np.count_nonzero(oob_mask)) / max(1, x_sel.size)

        x_idx = np.clip(x_idx_raw, 0, max_x)
        y_idx = np.clip(y_idx_raw, 0, max_y)
        means[i] = np.nanmean(P[y_idx, x_idx])

    return radii, means, per_clip

def full_circle_profile_for_tissue(P, X, Y, xc, yc, r_values):
    radii = np.array(r_values)
    means = np.full_like(radii, np.nan, dtype=float)
    per_clip = np.zeros_like(radii, dtype=float)
    max_y, max_x = P.shape[0]-1, P.shape[1]-1

    for i, r in enumerate(radii):
        theta = np.linspace(0., 2*np.pi, 25*int(np.ceil(2*np.pi*r)), endpoint=False)
        x_circle = xc + r*np.cos(theta)
        y_circle = yc + r*np.sin(theta)
        x_idx_raw = np.round(x_circle).astype(int)
        y_idx_raw = np.round(y_circle).astype(int)

        oob_mask = (x_idx_raw < 0) | (x_idx_raw > max_x) | (y_idx_raw < 0) | (y_idx_raw > max_y)
        per_clip[i] = 100.0 * int(np.count_nonzero(oob_mask)) / max(1, theta.size)

        x_idx = np.clip(x_idx_raw, 0, max_x)
        y_idx = np.clip(y_idx_raw, 0, max_y)
        means[i] = np.nanmean(P[y_idx, x_idx])

    return radii, means, per_clip

def half_sector_contains_other_centers(coords, i, r_um, theta0, allowed_indices, tol_frac=TOLERANCE_FRAC, eps=0.0):
    xi, yi = coords[i]
    r_eff = float(r_um) * (1.0 + float(tol_frac))
    for k in allowed_indices:
        if k == i:
            continue
        xk, yk = coords[k]
        d = float(np.hypot(xk - xi, yk - yi))
        if d <= r_eff + eps:
            ang = np.arctan2(yk - yi, xk - xi)
            if np.cos(ang - theta0) > 0:
                return True, k
    return False, None

# ----------------------------
# R_art and R_t estimation on one image
# ----------------------------
def run_analysis(P, X, Y, peak_coords):
    """
    Returns:
      R_art_v    : list of [i, R_art_um or None]
      R_tissue_v : list of [(i, j or None), idx_in_r_values_2 or None]
    """
    n_all = len(peak_coords)
    R_art_v = []
    suppressed = np.zeros(n_all, dtype=bool)

    # ---- PASS 1: R_art (full-circle dp/dr minima) ----
    for i, (xc, yc) in enumerate(peak_coords):
        radii1, means1 = circle_profile(P, X, Y, xc, yc, r_values_1)
        d1 = np.diff(means1)
        inv = -d1
        peaks_all, _ = find_peaks(inv, prominence=0.002)

        r_art_radius = None
        if len(peaks_all) > 0:
            heights_all = inv[peaks_all]
            good = np.where(heights_all >= R_ART_MIN_PEAK)[0]
            if len(good) > 0:
                chosen_peak_idx = int(peaks_all[good[0]])
                corrected_idx = max(1, chosen_peak_idx - SMOOTH_CORRECTION)
                r_art_radius = float(radii1[corrected_idx])

        if r_art_radius is None:
            R_art_v.append([i, None])
            suppressed[i] = True
        else:
            R_art_v.append([i, r_art_radius])

    # ---- containment filter among retained ----
    r_art_lookup = {i: r for i, r in R_art_v}
    kept_indices = [i for i in range(n_all) if (not suppressed[i]) and (r_art_lookup.get(i) is not None)]
    if len(kept_indices) >= 2:
        for i in list(kept_indices):
            ri = r_art_lookup.get(i, None)
            if ri is None:
                continue
            xi, yi = peak_coords[i]
            ri_eff = float(ri) * (1.0 + float(R_ART_CONTAIN_TOL_FRAC))
            for j in kept_indices:
                if j == i:
                    continue
                xj, yj = peak_coords[j]
                d = float(np.hypot(xj - xi, yj - yi))
                if d <= ri_eff:
                    suppressed[i] = True
                    # remove R_art for i
                    for k in range(len(R_art_v)):
                        if R_art_v[k][0] == i:
                            R_art_v[k][1] = None
                            break
                    break

    kept_indices = [i for i in range(n_all) if (not suppressed[i]) and (r_art_lookup.get(i) is not None)]
    if len(kept_indices) == 0:
        return R_art_v, []

    # ---- PASS 2: R_t (full- or half-circles, derivatives + gates) ----
    R_tissue_v = []
    if len(kept_indices) == 1:
        i = kept_indices[0]
        xc, yc = peak_coords[i]
        radii2, means2, per_clip = full_circle_profile_for_tissue(P, X, Y, xc, yc, r_values_2)
        d = np.diff(means2)
        d2 = np.diff(d)
        candidates = np.where(np.abs(d) <= DERIV_THRESH)[0]
        R_t_idx = None
        for idx in candidates:
            clip_here = float(per_clip[int(idx)])
            if clip_here > CLIP_THRESH_SINGLE:
                continue
            idx2 = int(np.clip(int(idx) - 1, 0, len(d2) - 1))
            if len(d2) > 0 and abs(float(d2[idx2])) > R_TISSUE_D2_THRESH:
                continue
            R_t_idx = int(idx); break
        R_tissue_v.append([(i, None), R_t_idx])
    else:
        # Multi-center: half-circles facing away from neighbor j
        for i in kept_indices:
            xi, yi = peak_coords[i]
            for j in kept_indices:
                if j == i: continue
                xj, yj = peak_coords[j]
                radii2, means2, per_clip = half_circle_profile(P, X, Y, xi, yi, xj, yj, r_values_2)
                d = np.diff(means2)
                d2 = np.diff(d)
                candidates = np.where(np.abs(d) <= DERIV_THRESH)[0]
                R_t_idx = None
                allowed_for_sector = [k for k in kept_indices if k not in (i, j)]
                for idx in candidates:
                    clip_here = float(per_clip[int(idx)])
                    if clip_here > CLIP_THRESH_MULTI:
                        continue
                    idx2 = int(np.clip(int(idx) - 1, 0, len(d2) - 1))
                    if len(d2) > 0 and abs(float(d2[idx2])) > R_TISSUE_D2_THRESH:
                        continue
                    r_um = r_values_2[int(idx)]
                    theta0 = np.arctan2(yi - yj, xi - xj)
                    contains, _ = half_sector_contains_other_centers(peak_coords, i, r_um, theta0, allowed_for_sector)
                    if contains:
                        continue
                    R_t_idx = int(idx); break
                R_tissue_v.append([(i, j), R_t_idx])

    return R_art_v, R_tissue_v

# ----------------------------
# One simulation + estimation pass
# ----------------------------
def simulate_and_estimate(sources, grid_size=400, rng=None):
    """
    sources: list of tuples (x0, y0, CMRO2, Rt_um, pO2_art, R_art_um)
    Returns:
      gt:   dict with ground-truth arrays per source index
      est:  dict with estimates aligned to matched sources (None if missed)
    """
    if rng is None:
        rng = np.random.default_rng()

    # grid
    x = np.arange(0, grid_size, SPACING); y = np.arange(0, grid_size, SPACING)
    X, Y = np.meshgrid(x, y)

    # simulate + noise + smooth
    maps, boundaries = [], []
    for sp in sources:
        m, b = krogh_2d(X, Y, sp)
        m = m + rng.normal(0.0, NOISE_STD, m.shape)
        maps.append(m); boundaries.append(b)
    Z_total = np.sum(maps, axis=0)
    baseline = np.min(boundaries)
    Z_corrected = Z_total - baseline
    Z_smooth = gaussian_filter(Z_corrected, sigma=SIGMA_SMOOTH)

    # peak detection
    min_distance_px = int(10 / SPACING)
    threshold_abs = 0.5*(np.max(Z_smooth) + np.min(Z_smooth))
    coordinates = peak_local_max(
        Z_smooth, min_distance=min_distance_px, threshold_abs=threshold_abs, exclude_border=5
    )
    peak_coords = [(X[r, c], Y[r, c]) for r, c in coordinates]

    # analysis
    R_art_v, R_tissue_v = run_analysis(Z_smooth, X, Y, peak_coords)

    # aggregate Rt per detected arteriole i (average of all available estimates for i)
    Rt_per_i = {}
    for (i_j, idx) in R_tissue_v:
        i, _ = i_j
        if idx is None:
            continue
        Rt_per_i.setdefault(i, []).append(float(r_values_2[int(idx)]))
    Rt_avg = {i: (np.mean(v) if len(v) > 0 else None) for i, v in Rt_per_i.items()}

    # build detected dicts by index i (after R_art filtering)
    Rart_hat_by_i = {i: val for (i, val) in R_art_v if val is not None}
    Rt_hat_by_i   = {i: Rt_avg.get(i, None) for i in Rart_hat_by_i.keys()}

    # match detected centers to ground truth sources by nearest neighbor
    # (greedy; good enough when peaks are well separated)
    gt_centers = np.array([(sx, sy) for (sx, sy, *_rest) in sources], dtype=float)
    det_centers = np.array([peak_coords[i] for i in Rart_hat_by_i.keys()], dtype=float) if len(Rart_hat_by_i)>0 else np.zeros((0,2))
    gt2det = {k: None for k in range(len(sources))}
    if len(det_centers) > 0:
        remaining_det = list(Rart_hat_by_i.keys())
        for k, (sx, sy) in enumerate(gt_centers):
            dists = [np.hypot(peak_coords[i][0]-sx, peak_coords[i][1]-sy) for i in remaining_det]
            if len(dists) == 0:
                break
            jmin = int(np.argmin(dists))
            gt2det[k] = remaining_det[jmin]
            remaining_det.pop(jmin)

    # collect per-source estimates aligned to ground truth order
    Rart_gt = np.array([src[5] for src in sources], dtype=float)
    Rt_gt   = np.array([src[3] for src in sources], dtype=float)
    Rart_hat = np.array([Rart_hat_by_i.get(gt2det[k], None) for k in range(len(sources))], dtype=object)
    Rt_hat   = np.array([Rt_hat_by_i.get(gt2det[k], None)   for k in range(len(sources))], dtype=object)

    gt = {"Rart": Rart_gt, "Rt": Rt_gt}
    est = {"Rart": Rart_hat, "Rt": Rt_hat}
    return gt, est

# ----------------------------
# Statistics across many runs
# ----------------------------
def compute_stats(errors_list):
    """
    errors_list: list of numpy arrays (object or float) with possible None entries
    Returns: dict with mean_error, std_error, mean_abs_error computed over finite entries
    """
    # stack, mask None
    arr = np.array(errors_list, dtype=object)  # shape (N_iter, N_sources)
    # convert to float with NaN for None
    arr_float = np.full(arr.shape, np.nan, dtype=float)
    it = np.nditer(arr, flags=['multi_index', 'refs_ok'])
    for x in it:
        v = x.item()
        if v is None:
            continue
        arr_float[it.multi_index] = float(v)
    mean_error = np.nanmean(arr_float, axis=0)
    std_error  = np.nanstd(arr_float, axis=0, ddof=1)
    mean_abs_error = np.nanmean(np.abs(arr_float), axis=0)
    return {"mean_error": mean_error, "std_error": std_error, "mean_abs_error": mean_abs_error, "all": arr_float}

def multi_run_statistics(sources, N_iter=100, grid_size=400, seed=None):
    """
    Runs N_iter simulations and estimations.
    Returns:
      summary: dict with per-source stats for R_art and R_t
    """
    rng = np.random.default_rng(seed)
    Rart_errs = []
    Rt_errs = []

    # fixed ground truth arrays for shape reference
    gt_ref = None

    for it in range(N_iter):
        print("it:", it)
        gt, est = simulate_and_estimate(sources, grid_size=grid_size, rng=rng)
        if gt_ref is None:
            gt_ref = gt
        # signed errors (estimate - truth); keep None if estimate missing
        e_Rart = []
        e_Rt   = []
        for k in range(len(sources)):
            rart_hat = est["Rart"][k]
            rt_hat   = est["Rt"][k]
            rart_err = (None if rart_hat is None else float(rart_hat - gt["Rart"][k]))
            rt_err   = (None if rt_hat   is None else float(rt_hat   - gt["Rt"][k]))
            e_Rart.append(rart_err)
            e_Rt.append(rt_err)
        Rart_errs.append(np.array(e_Rart, dtype=object))
        Rt_errs.append(np.array(e_Rt, dtype=object))

    stats_Rart = compute_stats(Rart_errs)
    stats_Rt   = compute_stats(Rt_errs)

    summary = {
        "gt_Rart": gt_ref["Rart"],
        "gt_Rt": gt_ref["Rt"],
        "Rart": stats_Rart,
        "Rt":   stats_Rt,
        "notes": "Errors are signed (estimate - truth); mean_abs_error is also reported. Missing detections are ignored in the averages."
    }
    return summary

# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    # Define any number of sources: (x0, y0, CMRO2 [µmol/min], Rt_um, pO2_art [mmHg], R_art_um)
    sources = [
        (160, 150, 1.5, 106.0, 70.0, 6.0),
        (245, 238, 2.1,  80.0, 50.0, 10.0),
        (115, 260, 2.0,  90.0, 60.0, 8.0)
    ]

    summary = multi_run_statistics(sources, N_iter=50, grid_size=400, seed=123)

    # Print concise per-source results
    print("Ground truth R_art (µm):", summary["gt_Rart"])
    print("Ground truth R_t   (µm):", summary["gt_Rt"])
    print("\nR_art error stats per source (µm):")
    print("  mean_error     :", np.round(summary["Rart"]["mean_error"], 2))
    print("  std_error      :", np.round(summary["Rart"]["std_error"], 2))
    print("  mean_abs_error :", np.round(summary["Rart"]["mean_abs_error"], 2))
    print("\nR_t error stats per source (µm):")
    print("  mean_error     :", np.round(summary["Rt"]["mean_error"], 2))
    print("  std_error      :", np.round(summary["Rt"]["std_error"], 2))
    print("  mean_abs_error :", np.round(summary["Rt"]["mean_abs_error"], 2))
