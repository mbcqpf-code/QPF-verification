from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import numpy as np
import requests
import xarray as xr
from herbie import Herbie

from .grid import regrid_to_conus

MM_TO_IN = 1.0 / 25.4
M_TO_IN = 39.3700787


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


def _download_grib_field(url: str, tmpdir: Path):
    r = requests.get(url, timeout=45)
    r.raise_for_status()
    p = tmpdir / Path(url).name
    p.write_bytes(r.content)
    ds = xr.open_dataset(p, engine="cfgrib", backend_kwargs={"indexpath": ""})
    return _extract_precip_array(ds)


def fetch_stage4_24h(valid_end_utc: datetime) -> np.ndarray:
    """Sum four 6-hourly Stage IV CONUS GRIB2 files ending at valid_end_utc."""
    total = None
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for offset_h in (18, 12, 6, 0):
            dt = valid_end_utc - timedelta(hours=offset_h)
            ymd = dt.strftime("%Y%m%d")
            hh = dt.strftime("%H")
            url = (
                f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/pcpanl/prod/"
                f"pcpanl.{ymd}/st4_conus.{ymd}{hh}.06h.grb2"
            )
            vals, lon, lat, _ = _download_grib_field(url, tmpdir)
            grid = regrid_to_conus(vals * MM_TO_IN, lon, lat, max_dist_deg=0.15)
            total = grid if total is None else np.nansum([total, grid], axis=0)
    return total


def fetch_wpc_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    """Sum four 6-hourly WPC 2.5km p06m GRIB files for Days 1–7."""
    wpc_stamp = (init_utc + timedelta(hours=12)).strftime("%Y%m%d%H")
    start_f = (lead_day - 1) * 24 + 6
    total = None
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for fh in range(start_f, start_f + 24, 6):
            url = f"https://ftp-wpc.ncep.noaa.gov/2p5km_qpf/p06m_{wpc_stamp}f{fh:03d}.grb"
            vals, lon, lat, _ = _download_grib_field(url, tmpdir)
            grid = regrid_to_conus(vals * MM_TO_IN, lon, lat, max_dist_deg=0.1)
            total = grid if total is None else np.nansum([total, grid], axis=0)
    return total


def fetch_gfs_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    """Sum four 6-hour GFS 0.25-deg APCP buckets (F12-36 for Day 1, etc.)."""
    f_start = 12 + (lead_day - 1) * 24
    raw_total, lon, lat = None, None, None
    for fh in range(f_start + 6, f_start + 25, 6):
        H = Herbie(init_utc, model="gfs", product="pgrb2.0p25", fxx=fh)
        ds = H.xarray(f":APCP:surface:{fh-6}-{fh} hour acc")
        vals, lon, lat, _ = _extract_precip_array(ds)
        raw_total = vals if raw_total is None else raw_total + vals
    return regrid_to_conus(raw_total * MM_TO_IN, lon, lat, max_dist_deg=0.4)


def fetch_ecmwf_24h(init_utc: datetime, lead_day: int, model: str = "ifs") -> np.ndarray:
    """Subtract cumulative ECMWF Open Data tp at f_end - f_start (auto-detects m vs kg/m2)."""
    f_start = 12 + (lead_day - 1) * 24
    f_end = f_start + 24
    kwargs = {"model": model, "product": "oper"}
    if model == "ifs":
        kwargs["resolution"] = "0p25"

    H1 = Herbie(init_utc, fxx=f_start, **kwargs)
    H2 = Herbie(init_utc, fxx=f_end, **kwargs)
    v1, lon, lat, units = _extract_precip_array(H1.xarray(":tp:"))
    v2, _, _, _ = _extract_precip_array(H2.xarray(":tp:"))

    # IFS Open Data tp is in meters; AIFS Open Data tp is in kg m**-2 (mm)
    if "kg" in units or "mm" in units or model == "aifs":
        scale = MM_TO_IN
    else:
        scale = M_TO_IN

    diff_in = np.clip((v2 - v1) * scale, 0.0, None)
    return regrid_to_conus(diff_in, lon, lat, max_dist_deg=0.4)


def fetch_refsbm_24h(init_utc: datetime, lead_day: int) -> np.ndarray:
    """Pull operational REFS blended mean (avrg = average of mean & pmmn), Days 1–2."""
    if lead_day > 2:
        raise ValueError("REFSbm only runs to F60 (Days 1–2)")
    f_start = 12 + (lead_day - 1) * 24
    f_end = f_start + 24

    H_end = Herbie(init_utc, model="refs", product="avrg", domain="conus", fxx=f_end)
    inv = H_end.inventory()
    lines = inv["search_this"].astype(str).tolist() if inv is not None and len(inv) else []

    # Check for 24h directly, then fall back to summing 6h, 3h, or 1h buckets
    step = None
    for candidate in (24, 6, 3, 1):
        if any(f":APCP:surface:{f_end - candidate}-{f_end} hour acc" in line for line in lines):
            step = candidate
            break

    if step is None:
        raise RuntimeError(f"No matching APCP interval in REFS avrg f{f_end}: {lines}")

    raw_total, lon, lat = None, None, None
    for fh in range(f_start + step, f_end + 1, step):
        H = H_end if fh == f_end else Herbie(init_utc, model="refs", product="avrg", domain="conus", fxx=fh)
        ds = H.xarray(f":APCP:surface:{fh - step}-{fh} hour acc")
        vals, lon, lat, _ = _extract_precip_array(ds)
        raw_total = vals if raw_total is None else raw_total + vals

    return regrid_to_conus(raw_total * MM_TO_IN, lon, lat, max_dist_deg=0.1)
