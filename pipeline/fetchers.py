from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import tempfile
import threading
import eccodes
import numpy as np
import requests
import xarray as xr
from herbie import Herbie

from .grid import normalize_lon, regrid_to_conus

MM_TO_IN = 1.0 / 25.4
M_TO_IN = 39.3700787

_ENDPOINT_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, str]] = {}
_ENDPOINT_LOCK = threading.Lock()

_NDFD_LOCK = threading.Lock()
_NDFD_MESSAGES: dict[datetime, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
_NDFD_FETCH_TRIED = False
def clear_endpoint_cache() -> None:
    """Free raw GRIB endpoint arrays between cycles during multi-day backfills."""
    with _ENDPOINT_LOCK:
        _ENDPOINT_CACHE.clear()


def _scale_from_units(units: str, force_mm: bool = False) -> float:
    u = units.lower().strip()
    if force_mm or "kg" in u or "mm" in u:
        return MM_TO_IN
    if u in ("m", "m of water equivalent", "meter", "meters"):
        return M_TO_IN
    return MM_TO_IN


def _extract_precip_array(ds: xr.Dataset):
    """Grab the precipitation variable, lon/lat arrays, and units from a cfgrib Dataset."""
    if isinstance(ds, list):
        ds = ds[0]
    var_name = next(iter(ds.data_vars))
    da = ds[var_name].squeeze()
    lon = ds["longitude"].values
    lat = ds["latitude"].values
    units = str(da.attrs.get("units", "")).lower()
    return da.values.astype(np.float32), lon, lat, units

def _unscan_if_alternating(gid: int, vals: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Fix boustrophedon (alternativeRowScanning=1) row mirroring on NDFD/Lambert GRIB2 grids."""
    try:
        alt_scan = int(eccodes.codes_get(gid, "alternativeRowScanning"))
    except Exception:
        return vals
    if alt_scan != 1:
        return vals

    try:
        nx = int(eccodes.codes_get(gid, "Nx"))
        ny = int(eccodes.codes_get(gid, "Ny"))
    except Exception:
        nx = int(eccodes.codes_get(gid, "Ni"))
        ny = int(eccodes.codes_get(gid, "Nj"))

    if vals.size != nx * ny or lons.size != nx * ny or ny < 2:
        return vals

    lons_2d = normalize_lon(lons).reshape((ny, nx))
    row0_dir = np.sign(lons_2d[0, -1] - lons_2d[0, 0])
    row1_dir = np.sign(lons_2d[1, -1] - lons_2d[1, 0])
    # Only flip odd rows of vals if eccodes returned lons in standard (non-alternating) order
    if row0_dir != 0 and row0_dir == row1_dir:
        vals_2d = vals.reshape((ny, nx)).copy()
        vals_2d[1::2, :] = vals_2d[1::2, ::-1]
        return vals_2d.ravel()
    return vals

def _read_grib_eccodes_single(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Read the first GRIB message using eccodes (handles rotated grids & NDFD scanning)."""
    with open(path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            raise RuntimeError(f"Empty GRIB file: {path}")
        try:
            lats = eccodes.codes_get_double_array(gid, "latitudes")
            lons = eccodes.codes_get_double_array(gid, "longitudes")
            vals = eccodes.codes_get_values(gid).astype(np.float32)
            missing = float(eccodes.codes_get(gid, "missingValue"))
            units = str(eccodes.codes_get(gid, "units"))
            vals = np.where((vals == missing) | (vals >= 9998.0), np.nan, vals)
            return vals, lons, lats, units
        finally:
            eccodes.codes_release(gid)


def _download_grib_field(url: str, tmpdir: Path):
    r = requests.get(url, timeout=45)
    r.raise_for_status()
    p = tmpdir / Path(url).name
    p.write_bytes(r.content)
    ds = xr.open_dataset(p, engine="cfgrib", backend_kwargs={"indexpath": ""})
    return _extract_precip_array(ds)


# ---------------------------------------------------------------------------
# Stage IV (Observed Truth)
# ---------------------------------------------------------------------------
def fetch_stage4_24h(valid_end_utc: datetime) -> np.ndarray:
    """Sum four 6-hourly Stage IV CONUS GRIB2 files ending at valid_end_utc."""
    total = None
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for offset_h in (18, 12, 6, 0):
            dt = valid_end_utc - timedelta(hours=offset_h)
            ymd = dt.strftime("%Y%m%d")
            hh = dt.strftime("%H")
            urls = [
                f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/pcpanl/prod/pcpanl.{ymd}/st4_conus.{ymd}{hh}.06h.grb2",
                f"https://ftpprd.ncep.noaa.gov/data/nccf/com/pcpanl/prod/pcpanl.{ymd}/st4_conus.{ymd}{hh}.06h.grb2",
            ]
            p = tmpdir / f"st4_conus.{ymd}{hh}.06h.grb2"
            fetched = False
            last_err = None
            for url in urls:
                try:
                    r = requests.get(url, timeout=45)
                    r.raise_for_status()
                    if r.content[:4] != b"GRIB":
                        raise RuntimeError(f"Non-GRIB response ({len(r.content)} bytes) from {url}")
                    p.write_bytes(r.content)
                    fetched = True
                    break
                except Exception as exc:
                    last_err = exc
            if not fetched:
                raise RuntimeError(f"Stage IV {ymd}{hh} unavailable on NOMADS/ftpprd: {last_err}")

            vals, lon, lat, _ = _read_grib_eccodes_single(p)
            grid = regrid_to_conus(vals * MM_TO_IN, lon, lat, max_dist_deg=0.15)
            if total is None:
                total = grid
            else:
                both_nan = np.isnan(total) & np.isnan(grid)
                total = np.where(both_nan, np.nan, np.nan_to_num(total) + np.nan_to_num(grid))
    return total


# ---------------------------------------------------------------------------
# Official: WPC, NDFD, NBM
# ---------------------------------------------------------------------------
def fetch_wpc_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    """Sum four 6-hourly WPC p06m GRIB files for Days 1-7 with 5km and 06Z/18Z fallbacks."""
    primary_dt = init_utc + timedelta(hours=12)  # 12Z for 00Z cycle, 00Z for 12Z cycle
    prior_dt = init_utc + timedelta(hours=6)     # 06Z fallback for 12Z, 18Z fallback for 00Z
    primary_stamp = primary_dt.strftime("%Y%m%d%H")
    prior_stamp = prior_dt.strftime("%Y%m%d%H")
    start_f = (lead_day - 1) * 24 + 6

    total = None
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for fh in range(start_f, start_f + 24, 6):
            prior_fh = fh + 6
            candidates = [
                (
                    f"https://ftp-wpc.ncep.noaa.gov/2p5km_qpf/p06m_{primary_stamp}f{fh:03d}.grb",
                    0.10,
                    "2.5km primary",
                ),
                (
                    f"https://ftp-wpc.ncep.noaa.gov/5km_qpf/p06m_{primary_stamp}f{fh:03d}.grb",
                    0.15,
                    f"5km {primary_dt:%HZ} fallback",
                ),
                (
                    f"https://ftp-wpc.ncep.noaa.gov/2p5km_qpf/p06m_{prior_stamp}f{prior_fh:03d}.grb",
                    0.10,
                    f"2.5km {prior_dt:%HZ} fallback",
                ),
                (
                    f"https://ftp-wpc.ncep.noaa.gov/5km_qpf/p06m_{prior_stamp}f{prior_fh:03d}.grb",
                    0.15,
                    f"5km {prior_dt:%HZ} fallback",
                ),
            ]

            grid = None
            last_err = None
            for idx, (url, max_dist, label) in enumerate(candidates):
                try:
                    vals, lon, lat, _ = _download_grib_field(url, tmpdir)
                    grid = regrid_to_conus(vals * MM_TO_IN, lon, lat, max_dist_deg=max_dist)
                    if idx > 0:
                        print(
                            f"    [WPC fallback] D{lead_day} {primary_stamp}f{fh:03d} missing -> "
                            f"used {label} ({Path(url).name})",
                            flush=True,
                        )
                    break
                except Exception as exc:
                    last_err = exc

            if grid is None:
                raise RuntimeError(f"All WPC QPF sources failed for {primary_stamp}f{fh:03d}: {last_err}")

            if total is None:
                total = grid
            else:
                both_nan = np.isnan(total) & np.isnan(grid)
                total = np.where(both_nan, np.nan, np.nan_to_num(total) + np.nan_to_num(grid))
    return total


def _load_ndfd_snapshot() -> dict[datetime, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Download and decode the live CONUS NDFD 1-3 day 6-hourly QPF mosaic once per run."""
    global _NDFD_MESSAGES, _NDFD_FETCH_TRIED
    with _NDFD_LOCK:
        if _NDFD_FETCH_TRIED:
            return _NDFD_MESSAGES or {}
        _NDFD_FETCH_TRIED = True

        url = "https://tgftp.nws.noaa.gov/SL.us008001/ST.opnl/DF.gr2/DC.ndfd/AR.conus/VP.001-003/ds.qpf.bin"
        r = requests.get(url, timeout=60)
        r.raise_for_status()

        msgs: dict[datetime, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ds.qpf.bin"
            p.write_bytes(r.content)
            with open(p, "rb") as f:
                while True:
                    gid = eccodes.codes_grib_new_from_file(f)
                    if gid is None:
                        break
                    try:
                        vdate = int(eccodes.codes_get(gid, "validityDate"))
                        vtime = int(eccodes.codes_get(gid, "validityTime"))
                        valid_dt = datetime.strptime(f"{vdate:08d}{vtime:04d}", "%Y%m%d%H%M")
                        try:
                            dur = int(eccodes.codes_get(gid, "lengthOfTimeRange"))
                            if dur != 6:
                                continue
                        except Exception:
                            pass
                        lats = eccodes.codes_get_double_array(gid, "latitudes")
                        lons = eccodes.codes_get_double_array(gid, "longitudes")
                        vals = eccodes.codes_get_values(gid).astype(np.float32)
                        missing = float(eccodes.codes_get(gid, "missingValue"))
                        vals = np.where((vals == missing) | (vals >= 9998.0), np.nan, vals)
                        vals = _unscan_if_alternating(gid, vals, lons)
                        msgs[valid_dt] = (vals, lons, lats)
                    finally:
                        eccodes.codes_release(gid)
        _NDFD_MESSAGES = msgs
        return _NDFD_MESSAGES


def fetch_ndfd_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    """Sum four 6-hourly NDFD CONUS QPF grids (live current cycle only, Days 1-3)."""
    if lead_day > 3:
        raise ValueError("NDFD QPF only covers Days 1-3")
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    if abs((now_utc - init_utc).total_seconds()) > 15 * 3600:
        raise RuntimeError("Skipping real-time NDFD snapshot for older cycle")

    msgs = _load_ndfd_snapshot()
    valid_end = init_utc + timedelta(hours=12 + 24 * lead_day)
    raw_total, lon, lat = None, None, None
    for offset_h in (18, 12, 6, 0):
        target_dt = valid_end - timedelta(hours=offset_h)
        if target_dt not in msgs:
            raise RuntimeError(f"NDFD 6h grid ending {target_dt:%Y-%m-%d %HZ} not in live ds.qpf.bin")
        vals, lon, lat = msgs[target_dt]
        if raw_total is None:
            raw_total = vals.copy()
        else:
            both_nan = np.isnan(raw_total) & np.isnan(vals)
            raw_total = np.where(both_nan, np.nan, np.nan_to_num(raw_total) + np.nan_to_num(vals))
    return regrid_to_conus(raw_total * MM_TO_IN, lon, lat, max_dist_deg=0.1)


# ---------------------------------------------------------------------------
# Generic Smart NOAA Herbie APCP Helper (cumulative, 24h, or 6h/3h/1h buckets)
# ---------------------------------------------------------------------------
def _herbie_cached_apcp(
    cache_tag: str,
    init_utc: datetime,
    fxx: int,
    search: str,
    herbie_kwargs: dict,
):
    key = (cache_tag, init_utc, fxx, search)
    with _ENDPOINT_LOCK:
        if key in _ENDPOINT_CACHE:
            return _ENDPOINT_CACHE[key]

    H = Herbie(init_utc, fxx=fxx, **herbie_kwargs)
    ds = H.xarray(search, remove_grib=True)
    res = _extract_precip_array(ds)
    with _ENDPOINT_LOCK:
        _ENDPOINT_CACHE[key] = res
    return res


def _filter_det_apcp_lines(inv) -> list[str]:
    if inv is None or len(inv) == 0:
        return []
    lines = inv["search_this"].astype(str).tolist()
    return [
        ln for ln in lines
        if ":APCP:surface:" in ln and ":prob" not in ln.lower() and "%" not in ln
    ]


def _fetch_herbie_24h_apcp(
    cache_tag: str,
    init_utc: datetime,
    lead_day: int,
    herbie_kwargs: dict,
    max_dist_deg: float = 0.4,
    prefer_cumulative: bool = True,
    f_offset_h: int = 0,
) -> np.ndarray:
    """Auto-detect cumulative (F_end - F_start), 24h bucket, or 12h/6h/3h/1h APCP buckets."""
    f_start = 12 + (lead_day - 1) * 24 + f_offset_h
    f_end = f_start + 24

    H_end = Herbie(init_utc, fxx=f_end, **herbie_kwargs)
    apcp_lines = _filter_det_apcp_lines(H_end.inventory())

    # 1. Cumulative since F00 (fast: 2 files, endpoints cached across days)
    cum_pat_end = f":APCP:surface:0-{f_end} hour acc"
    if prefer_cumulative and any(cum_pat_end in ln for ln in apcp_lines):
        v1, lon, lat, units = _herbie_cached_apcp(
            cache_tag, init_utc, f_start, f":APCP:surface:0-{f_start} hour acc[^:]*:(?:$|[^p])", herbie_kwargs
        )
        v2, _, _, _ = _herbie_cached_apcp(
            cache_tag, init_utc, f_end, f":APCP:surface:0-{f_end} hour acc[^:]*:(?:$|[^p])", herbie_kwargs
        )
        scale = _scale_from_units(units)
        return regrid_to_conus(np.clip((v2 - v1) * scale, 0.0, None), lon, lat, max_dist_deg=max_dist_deg)

    # 2. Direct 24h bucket, else 12h / 6h / 3h / 1h buckets
    chosen_step = None
    for step in (24, 12, 6, 3, 1):
        pat = f":APCP:surface:{f_end - step}-{f_end} hour acc"
        if any(pat in ln for ln in apcp_lines):
            chosen_step = step
            break

    if chosen_step is None:
        raise RuntimeError(f"No deterministic APCP interval found for {cache_tag} f{f_end}: {apcp_lines[:6]}")

    raw_total, lon, lat, units = None, None, None, ""
    for fh in range(f_start + chosen_step, f_end + 1, chosen_step):
        search = f":APCP:surface:{fh - chosen_step}-{fh} hour acc[^:]*:(?:$|[^p])"
        vals, lon, lat, units = _herbie_cached_apcp(cache_tag, init_utc, fh, search, herbie_kwargs)
        raw_total = vals.copy() if raw_total is None else raw_total + vals

    scale = _scale_from_units(units)
    return regrid_to_conus(np.clip(raw_total * scale, 0.0, None), lon, lat, max_dist_deg=max_dist_deg)


# ---------------------------------------------------------------------------
# NOAA Models via Herbie: NBM, GFS, AIGFS, GEFS mean, HRRR, RRFS, RRFS1-5, REFSbm
# ---------------------------------------------------------------------------
def fetch_nbm_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    """Pull operational 01Z (night / 12Z-12Z) and 13Z (day / 00Z-00Z) NBM CONUS core QPF."""
    nbm_init = init_utc + timedelta(hours=1)
    return _fetch_herbie_24h_apcp(
        "nbm", nbm_init, lead_day,
        {"model": "nbm", "product": "co"},
        max_dist_deg=0.1,
        prefer_cumulative=False,
        f_offset_h=-1,
    )


def fetch_gfs_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    return _fetch_herbie_24h_apcp(
        "gfs", init_utc, lead_day,
        {"model": "gfs", "product": "pgrb2.0p25"},
        max_dist_deg=0.4,
        prefer_cumulative=False,
    )


def fetch_aigfs_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    return _fetch_herbie_24h_apcp(
        "aigfs", init_utc, lead_day,
        {"model": "aigfs", "product": "sfc"},
        max_dist_deg=0.4,
        prefer_cumulative=True,
    )


def fetch_gefs_mean_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    return _fetch_herbie_24h_apcp(
        "gefs_ens", init_utc, lead_day,
        {"model": "gefs", "product": "atmos.5", "member": "mean"},
        max_dist_deg=0.7,
        prefer_cumulative=False,
    )


def fetch_hrrr_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    if lead_day > 1:
        raise ValueError("HRRR 00Z/12Z only runs to F48 (Day 1)")
    return _fetch_herbie_24h_apcp(
        "hrrr", init_utc, lead_day,
        {"model": "hrrr", "product": "sfc"},
        max_dist_deg=0.1,
        prefer_cumulative=True,
    )


def fetch_rrfs_det_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    if lead_day > 3:
        raise ValueError("RRFS deterministic runs to F84 (Days 1-3)")
    return _fetch_herbie_24h_apcp(
        "rrfs", init_utc, lead_day,
        {"model": "rrfs", "product": "2dfld", "domain": "conus"},
        max_dist_deg=0.1,
        prefer_cumulative=True,
    )


def fetch_rrfs_member_24h(init_utc: datetime, lead_day: int, member: int) -> np.ndarray:
    if lead_day > 2:
        raise ValueError("RRFS ensemble members run to F60 (Days 1-2)")
    return _fetch_herbie_24h_apcp(
        f"rrfs{member}", init_utc, lead_day,
        {"model": "rrfs", "product": "2dfldnomads", "member": member},
        max_dist_deg=0.1,
        prefer_cumulative=True,
    )


def fetch_refsbm_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    if lead_day > 2:
        raise ValueError("REFSbm (avrg) only runs to F60 (Days 1-2)")
    return _fetch_herbie_24h_apcp(
        "refsbm", init_utc, lead_day,
        {"model": "refs", "product": "avrg", "domain": "conus"},
        max_dist_deg=0.1,
        prefer_cumulative=False,
    )


# ---------------------------------------------------------------------------
# ECMWF Open Data: IFS, AIFS, IFS Ensemble Mean, AIFS Ensemble Mean
# ---------------------------------------------------------------------------
def _fetch_ecmwf_oper_tp(init_utc: datetime, fxx: int, model: str):
    key = (f"ecmwf_{model}_oper", init_utc, fxx)
    with _ENDPOINT_LOCK:
        if key in _ENDPOINT_CACHE:
            return _ENDPOINT_CACHE[key]

    kwargs = {"model": model, "product": "oper"}
    if model == "ifs":
        kwargs["resolution"] = "0p25"
    H = Herbie(init_utc, fxx=fxx, **kwargs)
    res = _extract_precip_array(H.xarray(":tp:", remove_grib=True))
    with _ENDPOINT_LOCK:
        _ENDPOINT_CACHE[key] = res
    return res


def fetch_ecmwf_24h(init_utc: datetime, lead_day: int, model: str = "ifs") -> np.ndarray:
    """Subtract cumulative ECMWF Open Data tp at f_end - f_start (auto-detects m vs mm)."""
    f_start = 12 + (lead_day - 1) * 24
    f_end = f_start + 24
    v1, lon, lat, units = _fetch_ecmwf_oper_tp(init_utc, f_start, model)
    v2, _, _, _ = _fetch_ecmwf_oper_tp(init_utc, f_end, model)
    scale = _scale_from_units(units, force_mm=(model == "aifs"))
    return regrid_to_conus(np.clip((v2 - v1) * scale, 0.0, None), lon, lat, max_dist_deg=0.4)


def _fetch_ecmwf_ens_mean_tp(init_utc: datetime, fxx: int, model: str):
    """Download all 51 members (cf + 50 pf) of :tp: and average directly with eccodes."""
    key = (f"ecmwf_{model}_enfo_mean", init_utc, fxx)
    with _ENDPOINT_LOCK:
        if key in _ENDPOINT_CACHE:
            return _ENDPOINT_CACHE[key]

    kwargs = {"model": model, "product": "enfo"}
    if model == "ifs":
        kwargs["resolution"] = "0p25"
    H = Herbie(init_utc, fxx=fxx, **kwargs)
    local_grib = H.download(":tp:")

    running_sum = None
    lons = lats = None
    units = ""
    count = 0
    try:
        with open(local_grib, "rb") as f:
            while True:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    vals = eccodes.codes_get_values(gid).astype(np.float64)
                    if running_sum is None:
                        running_sum = vals
                        lats = eccodes.codes_get_double_array(gid, "latitudes")
                        lons = eccodes.codes_get_double_array(gid, "longitudes")
                        units = str(eccodes.codes_get(gid, "units"))
                    else:
                        running_sum += vals
                    count += 1
                finally:
                    eccodes.codes_release(gid)
    finally:
        Path(local_grib).unlink(missing_ok=True)

    if count == 0 or running_sum is None:
        raise RuntimeError(f"No :tp: messages decoded from {model} enfo f{fxx}")

    mean_vals = (running_sum / count).astype(np.float32)
    res = (mean_vals, lons, lats, units)
    with _ENDPOINT_LOCK:
        _ENDPOINT_CACHE[key] = res
    return res


def fetch_ecmwf_ens_mean_24h(init_utc: datetime, lead_day: int, model: str = "ifs") -> np.ndarray:
    """Compute 24h ECMWF/AIFS ensemble mean QPF from cumulative enfo tp endpoints."""
    f_start = 12 + (lead_day - 1) * 24
    f_end = f_start + 24
    v1, lon, lat, units = _fetch_ecmwf_ens_mean_tp(init_utc, f_start, model)
    v2, _, _, _ = _fetch_ecmwf_ens_mean_tp(init_utc, f_end, model)
    scale = _scale_from_units(units, force_mm=(model == "aifs"))
    return regrid_to_conus(np.clip((v2 - v1) * scale, 0.0, None), lon, lat, max_dist_deg=0.4)


# ---------------------------------------------------------------------------
# Environment Canada (MSC Datamart): CMC GDPS 15km & CMC reg RDPS 10km
# ---------------------------------------------------------------------------
_HREF_RE = re.compile(r'href="([^"]+\.grib2)"')
_MSC_EXCLUDE = (
    "rate", "prob", "type", "snow", "rain", "ice", "freez",
    "liquid", "solid", "conv", "cond", "pcpn", "graupel", "hail",
)


def _read_grib_eccodes_with_steps(path: Path):
    """Read first GRIB message + step interval and units using eccodes."""
    with open(path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            raise RuntimeError(f"Empty GRIB file: {path}")
        try:
            lats = eccodes.codes_get_double_array(gid, "latitudes")
            lons = eccodes.codes_get_double_array(gid, "longitudes")
            vals = eccodes.codes_get_values(gid).astype(np.float32)
            missing = float(eccodes.codes_get(gid, "missingValue"))
            units = str(eccodes.codes_get(gid, "units"))
            try:
                start_step = int(eccodes.codes_get(gid, "startStep"))
                end_step = int(eccodes.codes_get(gid, "endStep"))
            except Exception:
                start_step, end_step = 0, 0
            vals = np.where((vals == missing) | (vals >= 9998.0) | (vals < 0.0), np.nan, vals)
            return vals, lons, lats, units, start_step, end_step
        finally:
            eccodes.codes_release(gid)


def _pick_msc_precip_file(files: list[str], stamp_iso: str, stamp_old: str, fh3: str) -> str | None:
    """Rank MSC Datamart GRIB2 filenames to pick total accumulated surface precip."""
    candidates: list[tuple[int, str]] = []
    for fn in files:
        low = fn.lower()
        if (stamp_iso not in fn) and (stamp_old not in fn):
            continue
        if (f"pt{fh3}h" not in low) and (f"_p{fh3}" not in low):
            continue
        if any(bad in low for bad in _MSC_EXCLUDE):
            continue

        is_precip = (
            ("precip" in low and ("accum" in low or "total" in low or "_sfc_" in low))
            or "apcp" in low
            or "totalprecipitation" in low
        )
        if not is_precip:
            continue

        # Prefer total cumulative accumulation since F00; deprioritize 3h/6h sub-buckets
        score = 0
        if "accum24h" in low:
            score += 50
        elif "accum" in low and not any(k in low for k in ("accum1h", "accum3h", "accum6h", "accum12h")):
            score += 40
        elif "apcp" in low and not any(k in low for k in ("accum1h", "accum3h", "accum6h", "accum12h")):
            score += 35
        elif "totalprecip" in low:
            score += 30
        else:
            score += 10
        if "_sfc_" in low:
            score += 5
        candidates.append((score, fn))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _fetch_msc_endpoint(model_path: str, res_dir: str, init_utc: datetime, fxx: int):
    key = (f"msc_{model_path}", init_utc, fxx)
    with _ENDPOINT_LOCK:
        if key in _ENDPOINT_CACHE:
            return _ENDPOINT_CACHE[key]

    ymd = init_utc.strftime("%Y%m%d")
    hh = init_utc.strftime("%H")
    stamp_iso = f"{ymd}T{hh}Z"
    stamp_old = f"{ymd}{hh}"
    fh3 = f"{fxx:03d}"

    base_urls = [
        f"https://dd.weather.gc.ca/{ymd}/WXO-DD/{model_path}/{res_dir}/{hh}/{fh3}/",
        f"https://dd.weather.gc.ca/today/{model_path}/{res_dir}/{hh}/{fh3}/",
    ]

    chosen_url = None
    seen_precip_hints: list[str] = []
    for base in base_urls:
        try:
            r = requests.get(base, timeout=30)
            if r.status_code != 200:
                continue
            files = _HREF_RE.findall(r.text)
            picked = _pick_msc_precip_file(files, stamp_iso, stamp_old, fh3)
            if picked:
                chosen_url = base + picked
                break
            seen_precip_hints.extend(
                fn for fn in files if any(w in fn.lower() for w in ("precip", "apcp", "rain", "qpf"))
            )
        except Exception:
            continue

    if not chosen_url:
        raise RuntimeError(
            f"No MSC {model_path} precip GRIB2 for {stamp_iso} f{fh3}. "
            f"Precip-like files found: {seen_precip_hints[:8]}"
        )

    with tempfile.TemporaryDirectory() as tmp:
        r = requests.get(chosen_url, timeout=60)
        r.raise_for_status()
        p = Path(tmp) / Path(chosen_url).name
        p.write_bytes(r.content)
        vals, lons, lats, units, start_step, end_step = _read_grib_eccodes_with_steps(p)
        print(
            f"    [MSC] {Path(chosen_url).name} | units={units!r} "
            f"steps={start_step}-{end_step} max={float(np.nanmax(vals)):.3f}",
            flush=True,
        )

    res = (vals, lons, lats, units, start_step, end_step)
    with _ENDPOINT_LOCK:
        _ENDPOINT_CACHE[key] = res
    return res


def _fetch_msc_24h(model_path: str, res_dir: str, init_utc: datetime, lead_day: int, max_dist_deg: float) -> np.ndarray:
    f_start = 12 + (lead_day - 1) * 24
    f_end = f_start + 24

    v2, lon, lat, units, s2, e2 = _fetch_msc_endpoint(model_path, res_dir, init_utc, f_end)
    scale = _scale_from_units(units, force_mm=False)

    # If MSC served a direct 24-hour accumulation file, use it directly
    if (e2 - s2) == 24:
        diff_in = np.clip(v2 * scale, 0.0, None)
    else:
        v1, _, _, _, _, _ = _fetch_msc_endpoint(model_path, res_dir, init_utc, f_start)
        diff_in = np.clip((v2 - v1) * scale, 0.0, None)

    return regrid_to_conus(diff_in, lon, lat, max_dist_deg=max_dist_deg)


def fetch_cmc_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    """CMC Global (GDPS 15 km) 24-hr precipitation, Days 1-7."""
    return _fetch_msc_24h("model_gdps", "15km", init_utc, lead_day, max_dist_deg=0.35)


def fetch_cmc_reg_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    """CMC Regional (RDPS 10 km) 24-hr precipitation, Days 1-3."""
    if lead_day > 3:
        raise ValueError("CMC reg (RDPS) runs to F84 (Days 1-3)")
    return _fetch_msc_24h("model_rdps", "10km", init_utc, lead_day, max_dist_deg=0.25)
