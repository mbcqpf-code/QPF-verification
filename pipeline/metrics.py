import numpy as np
from scipy.ndimage import uniform_filter

THRESHOLDS_IN = [0.01, 0.10, 0.25, 0.50, 1.00, 2.00, 3.00, 5.00]


def _fss_masked(fcst_bin: np.ndarray, obs_bin: np.ndarray, valid: np.ndarray, size: int = 5) -> float:
    """Compute Fractions Skill Score strictly over valid CONUS land cells."""
    v = valid.astype(np.float64)
    w = uniform_filter(v, size=size, mode="constant")
    f_frac = np.divide(
        uniform_filter((fcst_bin & valid).astype(np.float64), size=size, mode="constant"),
        w,
        out=np.zeros_like(w),
        where=w > 0,
    )
    o_frac = np.divide(
        uniform_filter((obs_bin & valid).astype(np.float64), size=size, mode="constant"),
        w,
        out=np.zeros_like(w),
        where=w > 0,
    )
    fv = f_frac[valid]
    ov = o_frac[valid]
    denom = float(np.mean(fv**2 + ov**2))
    if denom == 0.0:
        return 1.0
    return float(1.0 - np.mean((fv - ov) ** 2) / denom)


def compute_verification(
    fcst_in: np.ndarray,
    obs_in: np.ndarray,
    domain_mask: np.ndarray | None = None,
) -> dict:
    """Compute continuous and categorical verification scores over CONUS land overlap."""
    valid = np.isfinite(fcst_in) & np.isfinite(obs_in)
    if domain_mask is not None:
        valid &= domain_mask

    n_pts = int(np.sum(valid))
    if n_pts < 500:
        return {}

    f = fcst_in[valid]
    o = obs_in[valid]
    diff = f - o

    f_clean = np.where(valid, fcst_in, 0.0)
    o_clean = np.where(valid, obs_in, 0.0)

    by_thresh = {}
    for t in THRESHOLDS_IN:
        fb = f >= t
        ob = o >= t
        hits = int(np.sum(fb & ob))
        misses = int(np.sum((~fb) & ob))
        fa = int(np.sum(fb & (~ob)))

        hits_rand = ((hits + misses) * (hits + fa)) / n_pts if n_pts > 0 else 0.0
        ets_denom = hits + misses + fa - hits_rand
        ets = (hits - hits_rand) / ets_denom if ets_denom > 0 else None
        fbias = (hits + fa) / (hits + misses) if (hits + misses) > 0 else None
        pod = hits / (hits + misses) if (hits + misses) > 0 else None
        far = fa / (hits + fa) if (hits + fa) > 0 else None
        fss = _fss_masked(f_clean >= t, o_clean >= t, valid, size=5)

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
            "n": n_pts,
        }

    return {
        "domain": "conus_land" if domain_mask is not None else "full_grid",
        "n_pts": n_pts,
        "mae": round(float(np.mean(np.abs(diff))), 4),
        "bias": round(float(np.mean(diff)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff**2))), 4),
        "max_fcst": round(float(np.max(f)), 2),
        "max_obs": round(float(np.max(o)), 2),
        "thresholds": by_thresh,
    }
