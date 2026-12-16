"""Main orchestrator: ingest all 20 models, verify vs Stage IV across CONUS & WPC regions, prune PNGs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import time
import traceback
from typing import Callable

from herbie import config as herbie_config  # Ensures config.toml exists before threading
import numpy as np

from .fetchers import (
    clear_endpoint_cache,
    fetch_aigfs_24h,
    fetch_cmc_24h,
    fetch_cmc_reg_24h,
    fetch_ecmwf_24h,
    fetch_ecmwf_ens_mean_24h,
    fetch_gefs_mean_24h,
    fetch_gfs_24h,
    fetch_hrrr_24h,
    fetch_nbm_24h,
    fetch_ndfd_24h,
    fetch_refsbm_24h,
    fetch_rrfs_det_24h,
    fetch_rrfs_member_24h,
    fetch_stage4_24h,
    fetch_wpc_24h,
)
from .grid import (
    GRID_H,
    GRID_W,
    LAT_MAX,
    LAT_MIN,
    LOG_MAX_IN,
    LOG_MIN_IN,
    LON_MAX,
    LON_MIN,
    WPC_REGIONS,
    get_region_masks,
    load_data_png,
    save_data_png,
)
from .metrics import THRESHOLDS_IN, compute_verification

PERIOD_RE = re.compile(r"^(\d{8})_(00|12)Z$")
MODEL_PNG_RE = re.compile(r"^([a-z0-9_-]+)_d([1-7])\.png$")

# Full 20-model registry matching your WPC QPF verification lineup
MODEL_REGISTRY: list[dict] = [
    # Official
    {"id": "wpc", "label": "WPC", "group": "Official", "max_lead": 7, "fn": fetch_wpc_24h},
    {"id": "ndfd", "label": "NDFD", "group": "Official", "max_lead": 3, "fn": fetch_ndfd_24h},
    {"id": "nbm", "label": "NBM", "group": "Official", "max_lead": 7, "fn": fetch_nbm_24h},
    # Global
    {"id": "gfs", "label": "GFS", "group": "Global", "max_lead": 7, "fn": fetch_gfs_24h},
    {
        "id": "ecmwf",
        "label": "ECMWF",
        "group": "Global",
        "max_lead": 7,
        "fn": lambda init, lead: fetch_ecmwf_24h(init, lead, model="ifs"),
    },
    {"id": "cmc", "label": "CMC", "group": "Global", "max_lead": 7, "fn": fetch_cmc_24h},
    {"id": "cmc_reg", "label": "CMC reg", "group": "Global", "max_lead": 3, "fn": fetch_cmc_reg_24h},
    # AI
    {"id": "aigfs", "label": "AIGFS", "group": "AI", "max_lead": 7, "fn": fetch_aigfs_24h},
    {
        "id": "aifs",
        "label": "AIFS",
        "group": "AI",
        "max_lead": 7,
        "fn": lambda init, lead: fetch_ecmwf_24h(init, lead, model="aifs"),
    },
    # Ensemble Means
    {
        "id": "aifs_ens",
        "label": "AIFS ens mean",
        "group": "Ensemble",
        "max_lead": 7,
        "fn": lambda init, lead: fetch_ecmwf_ens_mean_24h(init, lead, model="aifs"),
    },
    {
        "id": "ifs_ens",
        "label": "IFS mean",
        "group": "Ensemble",
        "max_lead": 7,
        "fn": lambda init, lead: fetch_ecmwf_ens_mean_24h(init, lead, model="ifs"),
    },
    {"id": "gefs_ens", "label": "GEFS mean", "group": "Ensemble", "max_lead": 7, "fn": fetch_gefs_mean_24h},
    # CAMs & RRFS Members
    {"id": "refsbm", "label": "REFSbm", "group": "CAM", "max_lead": 2, "fn": fetch_refsbm_24h},
    {"id": "rrfs", "label": "RRFS", "group": "CAM", "max_lead": 3, "fn": fetch_rrfs_det_24h},
    {"id": "hrrr", "label": "HRRR", "group": "CAM", "max_lead": 1, "fn": fetch_hrrr_24h},
    *[
        {
            "id": f"rrfs{m}",
            "label": f"RRFS{m}",
            "group": "CAM",
            "max_lead": 2,
            "fn": (lambda mem: lambda init, lead: fetch_rrfs_member_24h(init, lead, member=mem))(m),
        }
        for m in range(1, 6)
    ],
]


def utc_now_naive() -> datetime:
    """Return current UTC time as a naive datetime (Herbie prefers naive UTC)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def period_id_from_dt(valid_end_utc: datetime) -> str:
    return valid_end_utc.strftime("%Y%m%d_%HZ")


def dt_from_period_id(period_id: str) -> datetime | None:
    m = PERIOD_RE.match(period_id)
    if not m:
        return None
    return datetime.strptime(f"{m.group(1)}{m.group(2)}", "%Y%m%d%H")


def determine_latest_init_cycle(now_utc: datetime) -> datetime:
    """Pick the most recent 00Z/12Z cycle at least 10 hours old (fully published)."""
    cutoff = now_utc - timedelta(hours=10)
    hour = 12 if cutoff.hour >= 12 else 0
    return cutoff.replace(hour=hour, minute=0, second=0, microsecond=0)


def determine_recent_valid_ends(now_utc: datetime, count: int = 4) -> list[datetime]:
    """Return the last `count` completed 00Z/12Z valid-end timestamps (>=6h past)."""
    cutoff = now_utc - timedelta(hours=6)
    hour = 12 if cutoff.hour >= 12 else 0
    latest = cutoff.replace(hour=hour, minute=0, second=0, microsecond=0)
    return [latest - timedelta(hours=12 * i) for i in range(count)]


def _ingest_single_model(
    cfg: dict,
    data_dir: Path,
    init_utc: datetime,
    leads_override: list[int] | None,
    force: bool,
) -> tuple[list[str], set[tuple[str, str, str]]]:
    model_id: str = cfg["id"]
    max_lead: int = cfg["max_lead"]
    fetcher: Callable[[datetime, int], object] = cfg["fn"]
    leads = leads_override if leads_override is not None else list(range(1, max_lead + 1))
    logs: list[str] = []
    written: set[tuple[str, str, str]] = set()

    for lead in leads:
        if lead > max_lead:
            continue
        valid_end = init_utc + timedelta(hours=12 + 24 * lead)
        p_id = period_id_from_dt(valid_end)
        out_dir = data_dir / p_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_png = out_dir / f"{model_id}_d{lead}.png"

        if out_png.exists() and not force:
            logs.append(f"  [SKIP] {p_id}/{out_png.name} already exists")
            continue

        try:
            grid_in = fetcher(init_utc, lead)
            save_data_png(grid_in, str(out_png))
            written.add((p_id, model_id, str(lead)))
            logs.append(f"  [OK]   {p_id}/{out_png.name} (init {init_utc:%Y%m%d %HZ})")
        except Exception as exc:
            msg = str(exc)
            if "Skipping real-time" in msg:
                logs.append(f"  [SKIP] {model_id} D{lead} ({p_id}): real-time only")
            else:
                logs.append(f"  [WARN] {model_id} D{lead} ({p_id}) failed: {msg}")
                traceback.print_exc(limit=1)
    return logs, written


def ingest_cycle(
    data_dir: Path,
    init_utc: datetime,
    leads_override: list[int] | None = None,
    force: bool = False,
    workers: int = 4,
    model_ids: set[str] | None = None,
) -> set[tuple[str, str, str]]:
    """Download forecasts for a single 00Z/12Z init cycle in parallel across models."""
    _ = herbie_config
    selected = [cfg for cfg in MODEL_REGISTRY if not model_ids or cfg["id"] in model_ids]
    t0 = time.monotonic()
    written_all: set[tuple[str, str, str]] = set()
    print(
        f"\n=== Ingesting {len(selected)} model(s) for cycle {init_utc:%Y-%m-%d %HZ} (workers={workers}) ===",
        flush=True,
    )
    try:
        if workers <= 1 or len(selected) <= 1:
            for cfg in selected:
                logs, written = _ingest_single_model(cfg, data_dir, init_utc, leads_override, force)
                written_all.update(written)
                for line in logs:
                    print(line, flush=True)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(_ingest_single_model, cfg, data_dir, init_utc, leads_override, force): cfg["id"]
                    for cfg in selected
                }
                for fut in as_completed(futs):
                    logs, written = fut.result()
                    written_all.update(written)
                    for line in logs:
                        print(line, flush=True)
    finally:
        clear_endpoint_cache()
        elapsed = time.monotonic() - t0
        print(f"--- Finished cycle {init_utc:%Y-%m-%d %HZ} in {elapsed:.1f}s ---", flush=True)
    return written_all


def _needs_upgrade(entry: dict | None, region_id: str) -> bool:
    """Re-verify entries missing regional/CONUS land mask, 3"/5" thresholds, or pooled counts."""
    if not entry:
        return True
    expected_domain = f"{region_id}_land"
    if entry.get("domain") != expected_domain and not (region_id == "conus" and entry.get("conus_masked")):
        return True
    th = entry.get("thresholds", {})
    if "3.00" not in th or "5.00" not in th:
        return True
    sample = th.get("0.25", {})
    return ("h" not in sample) or ("n" not in sample)


def update_stage4_and_verify(
    data_dir: Path,
    now_utc: datetime,
    region_masks: dict[str, np.ndarray],
    refresh_count: int = 6,
    rescore_keys: set[tuple[str, str, str]] | None = None,
) -> None:
    """Refresh Stage IV for recent periods and compute verification across CONUS + all WPC regions."""
    rescore_keys = rescore_keys or set()

    # Load all regional score files (scores.json for CONUS + scores_<reg>.json for WPC regions)
    scores_by_region: dict[str, dict] = {}
    for reg in WPC_REGIONS:
        p = data_dir / reg["scores_file"]
        scores_by_region[reg["id"]] = json.loads(p.read_text()) if p.exists() else {}

    recent_ends = determine_recent_valid_ends(now_utc, count=refresh_count)
    latest_completed = recent_ends[0]
    recent_refresh_ids = {period_id_from_dt(dt) for dt in recent_ends}
    nomads_cutoff = now_utc - timedelta(days=10)

    # Pull Stage IV for recent periods (late QC) + any missing completed period <=10d old
    targets: list[datetime] = []
    for p_dir in sorted(data_dir.iterdir(), reverse=True):
        if not p_dir.is_dir():
            continue
        dt = dt_from_period_id(p_dir.name)
        if dt is None or dt > latest_completed or dt < nomads_cutoff:
            continue
        needs_stage4 = (p_dir.name in recent_refresh_ids) or not (p_dir / "stage4.png").exists()
        if needs_stage4:
            targets.append(dt)

    print(f"\n=== Fetching/refreshing Stage IV for {len(targets)} completed period(s) ===", flush=True)
    refreshed_ids: set[str] = set()
    for valid_end in targets:
        p_id = period_id_from_dt(valid_end)
        obs_png = data_dir / p_id / "stage4.png"
        try:
            obs_grid = fetch_stage4_24h(valid_end)
            save_data_png(obs_grid, str(obs_png))
            refreshed_ids.add(p_id)
            print(f"  [OK]   {p_id}/stage4.png updated", flush=True)
        except Exception as exc:
            print(f"  [WARN] Stage IV {p_id} failed: {exc}", flush=True)

    print(f"\n=== Computing verification scores across {len(WPC_REGIONS)} WPC land domains ===", flush=True)
    t_ver = time.monotonic()
    dirty_regions: set[str] = set()
    scored_pairs = 0

    for p_dir in sorted(data_dir.iterdir()):
        if not p_dir.is_dir() or not PERIOD_RE.match(p_dir.name):
            continue
        p_id = p_dir.name
        obs_png = p_dir / "stage4.png"
        if not obs_png.exists():
            continue

        obs_grid: np.ndarray | None = None

        for png in sorted(p_dir.glob("*.png")):
            m = MODEL_PNG_RE.match(png.name)
            if not m:
                continue
            model_id, lead_str = m.group(1), m.group(2)
            was_overwritten = (p_id, model_id, lead_str) in rescore_keys

            # Determine which regions need scoring for this (period, model, lead)
            regions_needed: list[dict] = []
            for reg in WPC_REGIONS:
                r_id = reg["id"]
                existing = scores_by_region[r_id].get(p_id, {}).get(model_id, {}).get(lead_str)
                if was_overwritten or (p_id in refreshed_ids) or _needs_upgrade(existing, r_id):
                    regions_needed.append(reg)

            if not regions_needed:
                continue

            if obs_grid is None:
                obs_grid = load_data_png(str(obs_png))
            fcst_grid = load_data_png(str(png))

            conus_summary = None
            for reg in regions_needed:
                r_id = reg["id"]
                metrics = compute_verification(
                    fcst_grid,
                    obs_grid,
                    domain_mask=region_masks[r_id],
                    domain_name=f"{r_id}_land",
                )
                if metrics:
                    scores_by_region[r_id].setdefault(p_id, {}).setdefault(model_id, {})[lead_str] = metrics
                    dirty_regions.add(r_id)
                    if r_id == "conus":
                        conus_summary = metrics

            scored_pairs += 1
            if conus_summary is not None:
                ets_025 = conus_summary["thresholds"].get("0.25", {}).get("ets")
                print(
                    f"  [VER]  {p_id} {model_id} D{lead_str} ({len(regions_needed)} regions) | "
                    f"CONUS MAE={conus_summary['mae']:.3f}\" ETS(0.25)={ets_025}",
                    flush=True,
                )

    for reg in WPC_REGIONS:
        r_id = reg["id"]
        out_path = data_dir / reg["scores_file"]
        if r_id in dirty_regions or not out_path.exists():
            out_path.write_text(json.dumps(scores_by_region[r_id], separators=(",", ":")))

    print(
        f"--- Scored {scored_pairs} forecast grid(s) across {len(dirty_regions)} updated region file(s) "
        f"in {time.monotonic() - t_ver:.1f}s ---",
        flush=True,
    )


def purge_model_data(data_dir: Path, model_id: str) -> None:
    """Remove all saved PNGs and all regional scores.json entries for a single model."""
    removed_pngs = 0
    for p_dir in sorted(data_dir.iterdir()):
        if not p_dir.is_dir() or not PERIOD_RE.match(p_dir.name):
            continue
        for png in p_dir.glob(f"{model_id}_d*.png"):
            png.unlink()
            removed_pngs += 1

    removed_scores = 0
    for reg in WPC_REGIONS:
        scores_path = data_dir / reg["scores_file"]
        if not scores_path.exists():
            continue
        scores = json.loads(scores_path.read_text())
        changed = False
        for p_id in list(scores.keys()):
            if model_id in scores[p_id]:
                del scores[p_id][model_id]
                removed_scores += 1
                changed = True
        if changed:
            scores_path.write_text(json.dumps(scores, separators=(",", ":")))

    print(
        f"\n=== Purged '{model_id}': {removed_pngs} PNG(s) and {removed_scores} regional score block(s) ===",
        flush=True,
    )


def prune_old_periods(data_dir: Path, now_utc: datetime, retain_days: int) -> None:
    """Remove Data-PNG folders older than `retain_days` while preserving long-term score JSONs."""
    cutoff = now_utc - timedelta(days=retain_days)
    removed: list[str] = []

    for p_dir in sorted(data_dir.iterdir()):
        if not p_dir.is_dir():
            continue
        dt = dt_from_period_id(p_dir.name)
        if dt is not None and dt < cutoff:
            shutil.rmtree(p_dir)
            removed.append(p_dir.name)

    if removed:
        print(
            f"\n=== Pruned {len(removed)} expired image folder(s) (all regional score histories preserved): "
            f"{', '.join(removed)} ==="
        )


def build_manifest(data_dir: Path, now_utc: datetime, region_masks: dict[str, np.ndarray]) -> None:
    """Scan `data_dir` and write manifest.json (including WPC regional metadata) for the web UI."""
    verified_periods: list[dict] = []
    upcoming_periods: list[dict] = []

    for p_dir in sorted(data_dir.iterdir()):
        if not p_dir.is_dir():
            continue
        dt = dt_from_period_id(p_dir.name)
        if dt is None:
            continue

        available: dict[str, list[int]] = {}
        for png in sorted(p_dir.glob("*.png")):
            m = MODEL_PNG_RE.match(png.name)
            if m:
                available.setdefault(m.group(1), []).append(int(m.group(2)))
        for leads in available.values():
            leads.sort()

        has_stage4 = (p_dir / "stage4.png").exists()
        if not available and not has_stage4:
            continue

        is_12z = dt.hour == 12
        date_str = dt.strftime("%Y-%m-%d")
        entry = {
            "id": p_dir.name,
            "date": date_str,
            "valid_date": date_str,
            "label": f"{dt.strftime('%b %d')} ({'12Z' if is_12z else '00Z'})",
            "valid_end_utc": dt.strftime("%Y-%m-%dT%H:00:00Z"),
            "shift": "12Z-12Z" if is_12z else "00Z-00Z",
            "init_cycle": "00Z" if is_12z else "12Z",
            "has_stage4": has_stage4,
            "available": available,
        }
        if has_stage4:
            verified_periods.append(entry)
        else:
            upcoming_periods.append(entry)

    verified_periods.sort(key=lambda p: p["id"], reverse=True)
    upcoming_periods.sort(key=lambda p: p["id"])
    periods = verified_periods + upcoming_periods

    manifest = {
        "generated_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_domain": "CONUS & WPC Regions (Land Only)",
        "thresholds": [f"{t:.2f}" for t in THRESHOLDS_IN],
        "grid": {
            "width": GRID_W,
            "height": GRID_H,
            "lon_min": LON_MIN,
            "lon_max": LON_MAX,
            "lat_min": LAT_MIN,
            "lat_max": LAT_MAX,
            "log_min_in": LOG_MIN_IN,
            "log_max_in": LOG_MAX_IN,
        },
        "regions": [
            {
                "id": reg["id"],
                "label": reg["label"],
                "short": reg["short"],
                "group": reg["group"],
                "scores_file": reg["scores_file"],
                "boxes": reg["boxes"],
                "n_pts": int(np.sum(region_masks[reg["id"]])),
            }
            for reg in WPC_REGIONS
        ],
        "models": [
            {
                "id": m["id"],
                "label": m["label"],
                "group": m["group"],
                "max_lead": m["max_lead"],
            }
            for m in MODEL_REGISTRY
        ],
        "periods": periods,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"\n=== Wrote manifest.json ({len(periods)} period(s), {len(MODEL_REGISTRY)} models, "
        f"{len(WPC_REGIONS)} regions) ==="
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QPF ingest, WPC regional verification, and prune.")
    parser.add_argument("--data-dir", type=Path, default=Path("site/data"))
    parser.add_argument("--retain-days", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--lookback-cycles",
        type=int,
        default=4,
        help="On normal runs, check this many recent 12-hr cycles (default 4 = 48h) to fill missed runs",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Optional comma-separated model IDs to ingest (e.g. 'nbm'); empty = all",
    )
    parser.add_argument(
        "--purge-model",
        type=str,
        default="",
        help="Optional single model ID to wipe PNGs & regional scores before ingesting",
    )
    parser.add_argument(
        "--backfill-days",
        type=int,
        default=0,
        help="Number of past days of 00Z/12Z init cycles to backfill (e.g. 5 or 7)",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=0.0,
        help="Soft ingestion time budget in minutes (0 = unlimited); stops cleanly before timeout",
    )
    parser.add_argument(
        "--init",
        type=str,
        default=None,
        help="Optional explicit init cycle YYYYMMDDHH (e.g. 2026121600)",
    )
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    known = {m["id"] for m in MODEL_REGISTRY}
    model_ids = {m.strip().lower() for m in args.models.split(",") if m.strip()} or None
    if model_ids:
        unknown = model_ids - known
        if unknown:
            raise ValueError(f"Unknown model ID(s): {', '.join(sorted(unknown))}")

    purge_id = args.purge_model.strip().lower()
    if purge_id and purge_id not in known:
        raise ValueError(f"Unknown --purge-model ID: {purge_id}")

    run_start = time.monotonic()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    now_utc = utc_now_naive()
    latest_init = (
        datetime.strptime(args.init, "%Y%m%d%H")
        if args.init
        else determine_latest_init_cycle(now_utc)
    )

    # Build strict CONUS-land mask + all 9 WPC regional land masks
    region_masks = get_region_masks(args.data_dir)
    mask_summary = ", ".join(f"{r['id']}={int(np.sum(region_masks[r['id']])):,}" for r in WPC_REGIONS)
    print(f"=== WPC Regional Land Masks ready: {mask_summary} ===", flush=True)

    if purge_id:
        purge_model_data(args.data_dir, purge_id)

    written_keys: set[tuple[str, str, str]] = set()
    if args.backfill_days > 0:
        total_steps = args.backfill_days * 2 + 1
        cycles = [latest_init - timedelta(hours=12 * i) for i in range(total_steps)]
    else:
        has_existing_stage4 = any(args.data_dir.glob("*/stage4.png"))
        if not has_existing_stage4 and not args.skip_bootstrap:
            latest_completed = determine_recent_valid_ends(now_utc, count=1)[0]
            bootstrap_init = latest_completed - timedelta(hours=36)
            print(f"Fresh archive detected — bootstrapping Day 1 for {period_id_from_dt(latest_completed)}")
            written_keys.update(
                ingest_cycle(
                    args.data_dir, bootstrap_init, leads_override=[1], force=args.force,
                    workers=args.workers, model_ids=model_ids,
                )
            )
        n_cycles = max(1, args.lookback_cycles)
        cycles = [latest_init - timedelta(hours=12 * i) for i in range(n_cycles)]

    print(
        f"=== Checking {len(cycles)} cycle(s) from {cycles[0]:%Y-%m-%d %HZ} "
        f"back to {cycles[-1]:%Y-%m-%d %HZ} (budget={args.max_minutes or 'unlimited'} min) ===",
        flush=True,
    )
    for idx, cycle_dt in enumerate(cycles, start=1):
        elapsed_min = (time.monotonic() - run_start) / 60.0
        if args.max_minutes > 0 and idx > 1 and elapsed_min >= args.max_minutes:
            print(
                f"\n=== Time budget reached ({elapsed_min:.1f} / {args.max_minutes:.0f} min) "
                f"after {idx - 1}/{len(cycles)} cycles. ===",
                flush=True,
            )
            break
        written_keys.update(
            ingest_cycle(args.data_dir, cycle_dt, force=args.force, workers=args.workers, model_ids=model_ids)
        )

    update_stage4_and_verify(
        args.data_dir, now_utc, region_masks=region_masks, refresh_count=6, rescore_keys=written_keys
    )
    prune_old_periods(args.data_dir, now_utc, retain_days=args.retain_days)
    build_manifest(args.data_dir, now_utc, region_masks=region_masks)


if __name__ == "__main__":
    main()
