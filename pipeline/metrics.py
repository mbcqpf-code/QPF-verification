"""Standard WPC QPF verification metrics restricted strictly to CONUS land."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

THRESHOLDS_IN = [0.01, 0.10, 0.25, 0.50, 1.00, 2.00, 3.00, 5.00]


def _fss(
    fcst_bin: np.ndarray,
    obs_bin: np.ndarray,
    valid_mask: np.ndarray,
    size: int = 5,
) -> float:
    """Compute Fractions Skill Score (~50 km box) evaluated strictly over valid_mask."""
    # Compute neighborhood fractions normalized by valid CONUS cells in each window
    valid_f = valid_mask.astype(np.float64)
    valid_frac = uniform_filter(valid_f, size=size, mode="constant")
    safe_denom = np.where(valid_frac > 0.0, valid_frac, 1.0)

    f_frac = uniform_filter(fcst_bin.astype(np.float64), size=size, mode="constant") / safe_denom
    o_frac = uniform_filter(obs_bin.astype(np.float64), size=size, mode="constant") / safe_denom

    f_v = f_frac[valid_mask]
    o_v = o_frac[valid_mask]
    denom = float(np.mean(f_v**2 + o_v**2))
    if denom == 0.0:
        return 1.0
    return float(1.0 - np.mean((f_v - o_v) ** 2) / denom)


def compute_verification(
    fcst_in: np.ndarray,
    obs_in: np.ndarray,
    domain_mask: np.ndarray | None = None,
    domain_name: str = "conus_land",
    min_pts: int = 100,
) -> dict:
    """Compute continuous and categorical verification scores strictly inside domain_mask.

    Crops arrays to the tight bounding box of domain_mask before computing neighborhood
    FSS so scoring all 10 WPC regions stays fast and excludes water, Canada, and Mexico.
    """
    if domain_mask is not None:
        dm = domain_mask.astype(bool)
        rows = np.any(dm, axis=1)
        cols = np.any(dm, axis=0)
        if not np.any(rows) or not np.any(cols):
            return {}
        r0, r1 = int(np.argmax(rows)), int(len(rows) - np.argmax(rows[::-1]))
        c0, c1 = int(np.argmax(cols)), int(len(cols) - np.argmax(cols[::-1]))
        fcst_sub = fcst_in[r0:r1, c0:c1]
        obs_sub = obs_in[r0:r1, c0:c1]
        mask_sub = dm[r0:r1, c0:c1]
        valid = np.isfinite(fcst_sub) & np.isfinite(obs_sub) & mask_sub
    else:
        fcst_sub = fcst_in
        obs_sub = obs_in
        valid = np.isfinite(fcst_sub) & np.isfinite(obs_sub)

    n = int(np.sum(valid))
    if n < min_pts:
        return {}

    f = fcst_sub[valid]
    o = obs_sub[valid]
    diff = f - o

    # Zero out non-valid / outside-domain cells for neighborhood FSS filtering
    f_clean = np.where(valid, fcst_sub, 0.0)
    o_clean = np.where(valid, obs_sub, 0.0)

    by_thresh: dict[str, dict] = {}
    for t in THRESHOLDS_IN:
        fb = f >= t
        ob = o >= t
        hits = int(np.sum(fb & ob))
        misses = int(np.sum((~fb) & ob))
        fa = int(np.sum(fb & (~ob)))

        hits_rand = ((hits + misses) * (hits + fa)) / n if n > 0 else 0.0
        ets_denom = hits + misses + fa - hits_rand
        ets = (hits - hits_rand) / ets_denom if ets_denom > 0 else None
        fbias = (hits + fa) / (hits + misses) if (hits + misses) > 0 else None
        pod = hits / (hits + misses) if (hits + misses) > 0 else None
        far = fa / (hits + fa) if (hits + fa) > 0 else None
        fss = _fss((f_clean >= t) & valid, (o_clean >= t) & valid, valid, size=5)

        by_thresh[f"{t:.2f}"] = {
            "ets": round(ets, 4) if ets is not None else None,
            "fbias": round(fbias, 4) if fbias is not None else None,
            "pod": round(pod, 4) if pod is not None else None,
            "far": round(far, 4) if far is not None else None,
            "fss": round(fss, 4),
            "obs_pts": hits + misses,
            "h": hits,
            "m": misses,
            "fa": fa,
            "n": n,
        }

    return {
        "domain": domain_name if domain_mask is not None else "full_grid",
        "conus_masked": bool(domain_mask is not None),
        "n_pts": n,
        "valid_pts": n,
        "mae": round(float(np.mean(np.abs(diff))), 4),
        "bias": round(float(np.mean(diff)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff**2))), 4),
        "max_fcst": round(float(np.max(f)), 2),
        "max_obs": round(float(np.max(o)), 2),
        "thresholds": by_thresh,
    }
