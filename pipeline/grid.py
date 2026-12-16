"""Fixed CONUS verification grid, WPC regional land masks, cached regridding, and Data-PNG codec."""

from __future__ import annotations

from pathlib import Path
import threading
import numpy as np
from PIL import Image, ImageDraw
import requests
from scipy.spatial import cKDTree

LON_MIN, LON_MAX = -126.0, -66.0
LAT_MIN, LAT_MAX = 23.0, 50.0
GRID_W, GRID_H = 640, 400  # ~9-10 km spacing, matches 16:10 canvas

# Target 2D lon/lat arrays (row 0 = north for direct PNG/canvas alignment)
TARGET_LONS = np.linspace(LON_MIN, LON_MAX, GRID_W)
TARGET_LATS = np.linspace(LAT_MAX, LAT_MIN, GRID_H)
TARGET_LON2D, TARGET_LAT2D = np.meshgrid(TARGET_LONS, TARGET_LATS)
_COS_LAT = np.cos(np.deg2rad(38.0))
_TARGET_QUERY = np.column_stack((TARGET_LON2D.ravel() * _COS_LAT, TARGET_LAT2D.ravel()))

# Log-scaled 8-bit encoding bounds (supports up to 25.00" for the 20"+ WPC curve)
LOG_MIN_IN = 0.01
LOG_MAX_IN = 25.00
LOG_RATIO = np.log(LOG_MAX_IN / LOG_MIN_IN)

# Non-CONUS FIPS codes to exclude from us-atlas (AK, HI, AS, GU, MP, PR, VI)
NON_CONUS_FIPS = {"02", "15", "60", "66", "69", "72", "78"}
US_ATLAS_URLS = [
    "https://cdn.jsdelivr.net/npm/us-atlas@3/states-10m.json",
    "https://unpkg.com/us-atlas@3/states-10m.json",
]

# Official WPC verification regions + Grouped West (WC+SW+MW) & East (NP+SP+SE+NE)
# Each box is [lon_min, lon_max, lat_min, lat_max]
WPC_REGIONS: list[dict] = [
    {
        "id": "conus",
        "label": "CONUS (All Land)",
        "short": "CONUS",
        "group": "National",
        "scores_file": "scores.json",
        "boxes": [[-126.0, -66.0, 23.0, 50.0]],
    },
    {
        "id": "west",
        "label": "West (WC+SW+MW)",
        "short": "West",
        "group": "Grouped",
        "scores_file": "scores_west.json",
        "boxes": [[-125.0, -117.0, 32.0, 49.0], [-117.0, -104.0, 28.0, 49.0]],
    },
    {
        "id": "east",
        "label": "East (Plains+SE+NE)",
        "short": "East",
        "group": "Grouped",
        "scores_file": "scores_east.json",
        "boxes": [
            [-104.0, -85.0, 38.0, 49.0],
            [-104.0, -90.0, 24.0, 38.0],
            [-90.0, -75.0, 24.0, 38.0],
            [-85.0, -66.0, 38.0, 49.0],
        ],
    },
    {
        "id": "wc",
        "label": "West Coast (WC)",
        "short": "WC",
        "group": "WPC Regions",
        "scores_file": "scores_wc.json",
        "boxes": [[-125.0, -117.0, 32.0, 49.0]],
    },
    {
        "id": "sw",
        "label": "Southwest (SW)",
        "short": "SW",
        "group": "WPC Regions",
        "scores_file": "scores_sw.json",
        "boxes": [[-117.0, -104.0, 28.0, 42.0]],
    },
    {
        "id": "mw",
        "label": "Inter-Mountain West (MW)",
        "short": "MW",
        "group": "WPC Regions",
        "scores_file": "scores_mw.json",
        "boxes": [[-117.0, -104.0, 42.0, 49.0]],
    },
    {
        "id": "np",
        "label": "Northern Plains (NP)",
        "short": "NP",
        "group": "WPC Regions",
        "scores_file": "scores_np.json",
        "boxes": [[-104.0, -85.0, 38.0, 49.0]],
    },
    {
        "id": "sp",
        "label": "Southern Plains (SP)",
        "short": "SP",
        "group": "WPC Regions",
        "scores_file": "scores_sp.json",
        "boxes": [[-104.0, -90.0, 24.0, 38.0]],
    },
    {
        "id": "se",
        "label": "Southeast (SE)",
        "short": "SE",
        "group": "WPC Regions",
        "scores_file": "scores_se.json",
        "boxes": [[-90.0, -75.0, 24.0, 38.0]],
    },
    {
        "id": "ne",
        "label": "Northeast (NE)",
        "short": "NE",
        "group": "WPC Regions",
        "scores_file": "scores_ne.json",
        "boxes": [[-85.0, -66.0, 38.0, 49.0]],
    },
]

_CONUS_MASK_CACHE: np.ndarray | None = None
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


def _decode_topojson_arcs(topo: dict) -> list[list[tuple[float, float]]]:
    """Decode quantized or unquantized TopoJSON arcs into (lon, lat) point lists."""
    transform = topo.get("transform")
    decoded: list[list[tuple[float, float]]] = []
    if transform:
        sx, sy = transform["scale"]
        tx, ty = transform["translate"]
        for arc in topo["arcs"]:
            pts: list[tuple[float, float]] = []
            x = y = 0
            for dx, dy in arc:
                x += dx
                y += dy
                pts.append((x * sx + tx, y * sy + ty))
            decoded.append(pts)
    else:
        for arc in topo["arcs"]:
            decoded.append([(float(p[0]), float(p[1])) for p in arc])
    return decoded


def _stitch_ring(
    arc_indices: list[int],
    decoded_arcs: list[list[tuple[float, float]]],
) -> list[tuple[float, float]]:
    """Stitch TopoJSON arc indices (handling negative reversed indices) into a ring."""
    ring: list[tuple[float, float]] = []
    for idx in arc_indices:
        pts = decoded_arcs[idx] if idx >= 0 else decoded_arcs[~idx][::-1]
        if ring:
            ring.extend(pts[1:])
        else:
            ring.extend(pts)
    return ring


def _lonlat_ring_to_pixels(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Project (lon, lat) vertices onto exact (x, y) pixel indices of the CONUS grid."""
    x_scale = (GRID_W - 1) / (LON_MAX - LON_MIN)
    y_scale = (GRID_H - 1) / (LAT_MAX - LAT_MIN)
    return [((lon - LON_MIN) * x_scale, (LAT_MAX - lat) * y_scale) for lon, lat in ring]


def _rasterize_polygon_rings(
    rings: list[list[int]],
    decoded_arcs: list[list[tuple[float, float]]],
) -> np.ndarray:
    """Rasterize one polygon (exterior ring filled, interior hole rings cut out)."""
    img = Image.new("L", (GRID_W, GRID_H), 0)
    draw = ImageDraw.Draw(img)
    for ring_idx, arc_indices in enumerate(rings):
        pts = _lonlat_ring_to_pixels(_stitch_ring(arc_indices, decoded_arcs))
        if len(pts) < 3:
            continue
        draw.polygon(pts, fill=1 if ring_idx == 0 else 0)
    return np.array(img, dtype=bool)


def build_conus_mask_from_atlas() -> np.ndarray:
    """Build a strict CONUS-land boolean mask from Census/us-atlas 10m state boundaries."""
    topo = None
    last_err: Exception | None = None
    for url in US_ATLAS_URLS:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            topo = resp.json()
            break
        except Exception as exc:
            last_err = exc

    if topo is None:
        raise RuntimeError(f"Failed to download us-atlas CONUS geometry: {last_err}")

    decoded_arcs = _decode_topojson_arcs(topo)
    geometries = topo["objects"]["states"]["geometries"]
    mask = np.zeros((GRID_H, GRID_W), dtype=bool)

    for geom in geometries:
        fips = str(geom.get("id", "")).zfill(2)
        if fips in NON_CONUS_FIPS:
            continue
        gtype = geom.get("type")
        if gtype == "Polygon":
            mask |= _rasterize_polygon_rings(geom["arcs"], decoded_arcs)
        elif gtype == "MultiPolygon":
            for poly_rings in geom["arcs"]:
                mask |= _rasterize_polygon_rings(poly_rings, decoded_arcs)

    if int(np.sum(mask)) < 10_000:
        raise RuntimeError("Rasterized CONUS mask unexpectedly small; check projection bounds.")
    return mask


def get_conus_mask(cache_path: Path | str | None = None) -> np.ndarray:
    """Return cached (GRID_H, GRID_W) boolean CONUS-land mask (accepts dir or .png path)."""
    global _CONUS_MASK_CACHE
    if _CONUS_MASK_CACHE is not None:
        return _CONUS_MASK_CACHE

    cache_file: Path | None = None
    if cache_path is not None:
        p = Path(cache_path)
        cache_file = p / "conus_mask.png" if (p.is_dir() or p.suffix.lower() != ".png") else p

    if cache_file is not None and cache_file.exists():
        arr = np.array(Image.open(cache_file).convert("L"), dtype=np.uint8)
        if arr.shape == (GRID_H, GRID_W):
            _CONUS_MASK_CACHE = arr > 127
            return _CONUS_MASK_CACHE

    mask = build_conus_mask_from_atlas()
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(cache_file, optimize=True)

    _CONUS_MASK_CACHE = mask
    return mask


def get_region_masks(cache_path: Path | str | None = None) -> dict[str, np.ndarray]:
    """Return boolean land masks (GRID_H, GRID_W) for CONUS + all WPC regions & West/East."""
    conus_mask = get_conus_mask(cache_path)
    masks: dict[str, np.ndarray] = {}
    for reg in WPC_REGIONS:
        if reg["id"] == "conus":
            masks["conus"] = conus_mask
            continue
        box_union = np.zeros((GRID_H, GRID_W), dtype=bool)
        for lon_w, lon_e, lat_s, lat_n in reg["boxes"]:
            box_union |= (
                (TARGET_LON2D >= lon_w) & (TARGET_LON2D <= lon_e) &
                (TARGET_LAT2D >= lat_s) & (TARGET_LAT2D <= lat_n)
            )
        # Strictly intersect with CONUS land so water, Canada, and Mexico are always excluded
        masks[reg["id"]] = box_union & conus_mask
    return masks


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
