import json
from pathlib import Path
import threading
import numpy as np
from PIL import Image, ImageDraw
import requests
from scipy.spatial import cKDTree

LON_MIN, LON_MAX = -126.0, -66.0
LAT_MIN, LAT_MAX = 23.0, 50.0
GRID_W, GRID_H = 640, 400  # ~9-10 km spacing, matches 16:10 canvas

TARGET_LONS = np.linspace(LON_MIN, LON_MAX, GRID_W)
TARGET_LATS = np.linspace(LAT_MAX, LAT_MIN, GRID_H)
TARGET_LON2D, TARGET_LAT2D = np.meshgrid(TARGET_LONS, TARGET_LATS)
_COS_LAT = np.cos(np.deg2rad(38.0))
_TARGET_QUERY = np.column_stack((TARGET_LON2D.ravel() * _COS_LAT, TARGET_LAT2D.ravel()))

LOG_MIN_IN = 0.01
LOG_MAX_IN = 25.00
LOG_RATIO = np.log(LOG_MAX_IN / LOG_MIN_IN)

CONUS_FIPS = {
    "01", "04", "05", "06", "08", "09", "10", "11", "12", "13", "16", "17",
    "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29",
    "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "40", "41",
    "42", "44", "45", "46", "47", "48", "49", "50", "51", "53", "54", "55", "56",
}
US_ATLAS_URLS = [
    "https://cdn.jsdelivr.net/npm/us-atlas@3/states-10m.json",
    "https://unpkg.com/us-atlas@3/states-10m.json",
]

_REGRID_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_CACHE_LOCK = threading.Lock()


def normalize_lon(lon: np.ndarray) -> np.ndarray:
    """Convert 0..360 longitudes to -180..180."""
    return ((lon + 180.0) % 360.0) - 180.0


def _get_regrid_index(
    src_lon: np.ndarray,
    src_lat: np.ndarray,
    max_dist_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build or reuse a geographic nearest-neighbor lookup table for a model grid."""
    key = (
        src_lon.shape,
        round(float(src_lon.flat[0]), 4),
        round(float(src_lat.flat[0]), 4),
        round(float(src_lon.flat[-1]), 4),
        round(float(src_lat.flat[-1]), 4),
        round(float(max_dist_deg), 4),
    )
    with _CACHE_LOCK:
        cached = _REGRID_CACHE.get(key)
    if cached is not None:
        return cached

    lon = normalize_lon(src_lon)
    geo_mask = (
        (lon >= LON_MIN - 1.5) & (lon <= LON_MAX + 1.5) &
        (src_lat >= LAT_MIN - 1.5) & (src_lat <= LAT_MAX + 1.5)
    )
    if not np.any(geo_mask):
        result = (geo_mask, np.zeros(_TARGET_QUERY.shape[0], dtype=bool), np.zeros(0, dtype=np.int64))
    else:
        pts = np.column_stack((lon[geo_mask] * _COS_LAT, src_lat[geo_mask]))
        tree = cKDTree(pts)
        dists, idx = tree.query(_TARGET_QUERY, distance_upper_bound=max_dist_deg)
        valid_q = np.isfinite(dists)
        result = (geo_mask, valid_q, idx[valid_q].astype(np.int64))

    with _CACHE_LOCK:
        _REGRID_CACHE[key] = result
    return result


def regrid_to_conus(
    values: np.ndarray,
    src_lon: np.ndarray,
    src_lat: np.ndarray,
    max_dist_deg: float = 0.5,
) -> np.ndarray:
    """Fast cached nearest-neighbor regrid onto the fixed CONUS canvas grid."""
    if values.ndim == 2 and src_lon.ndim == 1 and src_lat.ndim == 1:
        src_lon, src_lat = np.meshgrid(src_lon, src_lat)

    geo_mask, valid_q, idx_valid = _get_regrid_index(src_lon, src_lat, max_dist_deg)
    if idx_valid.size == 0:
        return np.full((GRID_H, GRID_W), np.nan, dtype=np.float32)

    vals = values[geo_mask].astype(np.float32)
    sampled = vals[idx_valid]

    out = np.full(GRID_H * GRID_W, np.nan, dtype=np.float32)
    out[valid_q] = np.where(np.isfinite(sampled), np.clip(sampled, 0.0, None), np.nan)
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


def _decode_topojson_arcs(topo: dict) -> list[list[tuple[float, float]]]:
    sx, sy = topo["transform"]["scale"]
    tx, ty = topo["transform"]["translate"]
    decoded = []
    for arc in topo["arcs"]:
        x = y = 0
        pts = []
        for dx, dy in arc:
            x += dx
            y += dy
            pts.append((x * sx + tx, y * sy + ty))
        decoded.append(pts)
    return decoded


def _ring_to_pixels(ring_arc_ids: list[int], arcs: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    coords = []
    for arc_id in ring_arc_ids:
        pts = arcs[arc_id] if arc_id >= 0 else list(reversed(arcs[~arc_id]))
        coords.extend(pts if not coords else pts[1:])
    return [
        (
            ((lon - LON_MIN) / (LON_MAX - LON_MIN)) * (GRID_W - 1),
            ((LAT_MAX - lat) / (LAT_MAX - LAT_MIN)) * (GRID_H - 1),
        )
        for lon, lat in coords
    ]


def get_conus_mask(cache_dir: Path) -> np.ndarray:
    """Return a (GRID_H, GRID_W) boolean mask of CONUS land (excluding water, Canada, Mexico)."""
    mask_path = cache_dir / "conus_mask.png"
    if mask_path.exists():
        arr = np.array(Image.open(mask_path), dtype=np.uint8)
        if arr.shape == (GRID_H, GRID_W):
            return arr > 127

    topo = None
    last_err = None
    for url in US_ATLAS_URLS:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            topo = r.json()
            break
        except Exception as exc:
            last_err = exc
    if topo is None:
        raise RuntimeError(f"Failed to download us-atlas CONUS boundaries: {last_err}")

    arcs = _decode_topojson_arcs(topo)
    img = Image.new("L", (GRID_W, GRID_H), 0)
    draw = ImageDraw.Draw(img)

    for geom in topo["objects"]["states"]["geometries"]:
        fips = str(geom.get("id", "")).zfill(2)
        if fips not in CONUS_FIPS:
            continue
        polygons = [geom["arcs"]] if geom["type"] == "Polygon" else geom["arcs"]
        for poly in polygons:
            outer = _ring_to_pixels(poly[0], arcs)
            if len(outer) >= 3:
                draw.polygon(outer, fill=255)
            for hole_arc in poly[1:]:
                hole = _ring_to_pixels(hole_arc, arcs)
                if len(hole) >= 3:
                    draw.polygon(hole, fill=0)

    mask_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(mask_path, optimize=True)
    return np.array(img, dtype=np.uint8) > 127
