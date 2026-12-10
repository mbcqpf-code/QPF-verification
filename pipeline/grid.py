import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

LON_MIN, LON_MAX = -126.0, -66.0
LAT_MIN, LAT_MAX = 23.0, 50.0
GRID_W, GRID_H = 640, 400  # ~9–10 km spacing, matches 16:10 canvas

# Target 2D lon/lat arrays (row 0 = north for direct PNG/canvas alignment)
TARGET_LONS = np.linspace(LON_MIN, LON_MAX, GRID_W)
TARGET_LATS = np.linspace(LAT_MAX, LAT_MIN, GRID_H)
TARGET_LON2D, TARGET_LAT2D = np.meshgrid(TARGET_LONS, TARGET_LATS)

LOG_MIN_IN = 0.01
LOG_MAX_IN = 15.00
LOG_RATIO = np.log(LOG_MAX_IN / LOG_MIN_IN)


def normalize_lon(lon: np.ndarray) -> np.ndarray:
    """Convert 0..360 longitudes to -180..180."""
    return ((lon + 180.0) % 360.0) - 180.0


def regrid_to_conus(
    values: np.ndarray,
    src_lon: np.ndarray,
    src_lat: np.ndarray,
    max_dist_deg: float = 0.5,
) -> np.ndarray:
    """Fast nearest-neighbor regrid onto the fixed CONUS canvas grid."""
    if src_lon.ndim == 1 and src_lat.ndim == 1:
        src_lon, src_lat = np.meshgrid(src_lon, src_lat)

    lon = normalize_lon(src_lon)
    # Trim source points to CONUS + small buffer for speed
    mask = (
        (lon >= LON_MIN - 1.5) & (lon <= LON_MAX + 1.5) &
        (src_lat >= LAT_MIN - 1.5) & (src_lat <= LAT_MAX + 1.5) &
        np.isfinite(values)
    )
    if not np.any(mask):
        return np.full((GRID_H, GRID_W), np.nan, dtype=np.float32)

    cos_lat = np.cos(np.deg2rad(38.0))
    pts = np.column_stack((lon[mask] * cos_lat, src_lat[mask]))
    vals = values[mask].astype(np.float32)

    tree = cKDTree(pts)
    query = np.column_stack((TARGET_LON2D.ravel() * cos_lat, TARGET_LAT2D.ravel()))
    dists, idx = tree.query(query, distance_upper_bound=max_dist_deg)

    out = np.full(query.shape[0], np.nan, dtype=np.float32)
    valid = np.isfinite(dists)
    out[valid] = np.clip(vals[idx[valid]], 0.0, None)
    return out.reshape((GRID_H, GRID_W))


def save_data_png(inches_2d: np.ndarray, path: str) -> None:
    """Encode 2D rainfall (inches) to an 8-bit grayscale Data-PNG."""
    encoded = np.zeros(inches_2d.shape, dtype=np.uint8)
    nan_mask = ~np.isfinite(inches_2d)
    wet_mask = (~nan_mask) & (inches_2d >= 0.005)

    clamped = np.clip(inches_2d[wet_mask], LOG_MIN_IN, LOG_MAX_IN)
    codes = np.round(1.0 + 253.0 * np.log(clamped / LOG_MIN_IN) / LOG_RATIO)
    encoded[wet_mask] = np.clip(codes, 1, 254).astype(np.uint8)
    encoded[nan_mask] = 255

    Image.fromarray(encoded, mode="L").save(path, optimize=True)


def load_data_png(path: str) -> np.ndarray:
    """Decode an 8-bit Data-PNG back into float32 inches."""
    arr = np.array(Image.open(path), dtype=np.uint8)
    out = np.zeros(arr.shape, dtype=np.float32)
    out[arr == 255] = np.nan
    wet = (arr >= 1) & (arr <= 254)
    out[wet] = LOG_MIN_IN * np.exp(((arr[wet] - 1.0) / 253.0) * LOG_RATIO)
    return out
