"""Fixed CONUS verification grid, strict CONUS-land mask, and 8-bit Data-PNG codec."""

from __future__ import annotations

from pathlib import Path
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

_CONUS_MASK_CACHE: np.ndarray | None = None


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
        # Ring 0 = exterior land boundary (fill=1); rings 1+ = holes/water (fill=0)
        draw.polygon(pts, fill=1 if ring_idx == 0 else 0)
    return np.array(img, dtype=bool)


def build_conus_mask_from_atlas() -> np.ndarray:
    """Build a strict CONUS-land boolean mask from Census/us-atlas 10m state boundaries.

    Excludes oceans, Great Lakes water, Alaska, Hawaii, territories, Canada, and Mexico.
    Uses the exact same us-atlas geometry rendered on the frontend canvas.
    """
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
    """Return cached (GRID_H, GRID_W) boolean CONUS-land mask, building & saving if needed."""
    global _CONUS_MASK_CACHE
    if _CONUS_MASK_CACHE is not None:
        return _CONUS_MASK_CACHE

    cache_file = Path(cache_path) if cache_path is not None else None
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
