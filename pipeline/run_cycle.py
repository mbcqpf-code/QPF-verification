"""Main twice-daily orchestrator: ingest forecasts, verify vs Stage IV over CONUS, prune PNGs."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import traceback
from typing import Callable

import numpy as np

from .fetchers import (
    fetch_ecmwf_24h,
    fetch_gfs_24h,
    fetch_refsbm_24h,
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
    get_conus_mask,
    load_data_png,
    save_data_png,
)
from .metrics import compute_verification

PERIOD_RE = re.compile(r"^(\d{8})_(00|12)Z$")
MODEL_PNG_RE = re.compile(r"^([a-z0-9_-]+)_d([1-7])\.png$")

# Phase 1 active models (expand this registry as you add the remaining adapters)
MODEL_REGISTRY: list[dict] = [
    {"id": "wpc", "label": "WPC", "group": "Official", "max_lead": 7, "fn": fetch_wpc_24h},
    {"id": "gfs", "label": "GFS", "group": "Global", "max_lead": 7, "fn": fetch_gfs_24h},
    {
        "id": "ecmwf",
        "label": "ECMWF",
        "group": "Global",
        "max_lead": 7,
        "fn": lambda init, lead: fetch_ecmwf_24h(init, lead, model="ifs"),
    },
    {
        "id": "aifs",
        "label": "AIFS",
        "group": "AI",
        "max_lead": 7,
        "fn": lambda init, lead: fetch_ecmwf_24h(init, lead, model="aifs"),
    },
    {"id": "refsbm", "label": "REFSbm", "group": "CAM", "max_lead": 2, "fn": fetch_refsbm_24h},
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


def ingest_cycle(
    data_dir: Path,
    init_utc: datetime,
    leads_override: list[int] | None = None,
    force: bool = False,
) -> None:
    """Download forecasts for a single 00Z/12Z init cycle and write Data-PNGs."""
    print(f"\n=== Ingesting model cycle {init_utc:%Y-%m-%d %HZ} ===")
    for cfg in MODEL_REGISTRY:
        model_id: str = cfg["id"]
        max_lead: int = cfg["max_lead"]
        fetcher: Callable[[datetime, int], object] = cfg["fn"]
        leads = leads_override if leads_override is not None else list(range(1, max_lead + 1))

        for lead in leads:
            if lead > max_lead:
                continue
            # Both 00Z and 12Z cycles map lead_day 1 -> F12-36 (valid_end = init + 36h)
            valid_end = init_utc + timedelta(hours=12 + 24 * lead)
            p_id = period_id_from_dt(valid_end)
            out_dir = data_dir / p_id
            out_dir.mkdir(parents=True, exist_ok=True)
            out_png = out_dir / f"{model_id}_d{lead}.png"

            if out_png.exists() and not force:
                print(f"  [SKIP] {p_id}/{out_png.name} already exists")
                continue

            try:
                grid_in = fetcher(init_utc, lead)
                save_data_png(grid_in, str(out_png))
                print(f"  [OK]   {p_id}/{out_png.name} (init {init_utc:%Y%m%d %HZ})")
            except Exception as exc:
                print(f"  [WARN] {model_id} D{lead} ({p_id}) failed: {exc}")
                traceback.print_exc(limit=2)


def _record_needs_upgrade(record: dict | None) -> bool:
    """Return True if an existing score entry lacks CONUS masking, 5" thresh, or h/m/fa/n."""
    if not record or not record.get("conus_masked"):
        return True
    thresholds = record.get("thresholds", {})
    if "3.00" not in thresholds or "5.00" not in thresholds:
        return True
    sample = thresholds.get("0.25", {})
    return "h" not in sample or "n" not in sample


def update_stage4_and_verify(
    data_dir: Path,
    now_utc: datetime,
    conus_mask: np.ndarray,
    refresh_count: int = 4,
) -> None:
    """Refresh Stage IV for recent valid periods and recompute CONUS-only verification."""
    scores_path = data_dir / "scores.json"
    scores: dict = json.loads(scores_path.read_text()) if scores_path.exists() else {}

    recent_ends = determine_recent_valid_ends(now_utc, count=refresh_count)
    print(f"\n=== Refreshing Stage IV for last {len(recent_ends)} valid periods ===")

    refreshed_ids: set[str] = set()
    for valid_end in recent_ends:
        p_id = period_id_from_dt(valid_end)
        p_dir = data_dir / p_id
        # Only pull Stage IV if we have at least one forecast folder waiting for it
        if not p_dir.exists():
            continue
        obs_png = p_dir / "stage4.png"
        try:
            obs_grid = fetch_stage4_24h(valid_end)
            save_data_png(obs_grid, str(obs_png))
            refreshed_ids.add(p_id)
            print(f"  [OK]   {p_id}/stage4.png updated")
        except Exception as exc:
            print(f"  [WARN] Stage IV {p_id} failed: {exc}")

    # Verify any period that has stage4.png and was refreshed or needs schema/mask upgrade
    print("\n=== Computing CONUS-land-only verification scores ===")
    for p_dir in sorted(data_dir.iterdir()):
        if not p_dir.is_dir() or not PERIOD_RE.match(p_dir.name):
            continue
        p_id = p_dir.name
        obs_png = p_dir / "stage4.png"
        if not obs_png.exists():
            continue

        obs_grid = None
        p_scores = scores.setdefault(p_id, {})

        for png in sorted(p_dir.glob("*.png")):
            m = MODEL_PNG_RE.match(png.name)
            if not m:
                continue
            model_id, lead_str = m.group(1), m.group(2)
            existing = p_scores.get(model_id, {}).get(lead_str)
            if not _record_needs_upgrade(existing) and p_id not in refreshed_ids:
                continue

            if obs_grid is None:
                obs_grid = load_data_png(str(obs_png))

            fcst_grid = load_data_png(str(png))
            metrics = compute_verification(fcst_grid, obs_grid, domain_mask=conus_mask)
            if metrics:
                p_scores.setdefault(model_id, {})[lead_str] = metrics
                ets_025 = metrics["thresholds"].get("0.25", {}).get("ets")
                print(
                    f"  [VER]  {p_id} {model_id} D{lead_str} | "
                    f"CONUS pts={metrics['valid_pts']} MAE={metrics['mae']:.3f}\" ETS(0.25)={ets_025}"
                )

    scores_path.write_text(json.dumps(scores, separators=(",", ":")))


def prune_old_periods(data_dir: Path, now_utc: datetime, retain_days: int) -> None:
    """Remove Data-PNG folders older than `retain_days` while preserving long-term scores.json."""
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
            f"\n=== Pruned {len(removed)} expired PNG folder(s) "
            f"(kept historical stats in scores.json): {', '.join(removed)} ==="
        )


def build_manifest(data_dir: Path, now_utc: datetime) -> None:
    """Scan `data_dir` and write manifest.json for the web UI."""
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

    # Newest verified Stage IV period first, then upcoming forecasts (nearest first)
    verified_periods.sort(key=lambda p: p["id"], reverse=True)
    upcoming_periods.sort(key=lambda p: p["id"])
    periods = verified_periods + upcoming_periods

    manifest = {
        "generated_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_domain": "CONUS_LAND",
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
    print(f"\n=== Wrote manifest.json ({len(periods)} period(s)) ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QPF ingest, Stage IV verification, and prune.")
    parser.add_argument("--data-dir", type=Path, default=Path("site/data"))
    parser.add_argument("--retain-days", type=int, default=30)
    parser.add_argument(
        "--init",
        type=str,
        default=None,
        help="Optional explicit init cycle YYYYMMDDHH (e.g. 2026120912)",
    )
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    now_utc = utc_now_naive()
    init_utc = (
        datetime.strptime(args.init, "%Y%m%d%H")
        if args.init
        else determine_latest_init_cycle(now_utc)
    )

    # Load or build the strict CONUS-land mask (cached at data/conus_mask.png, ~3 KB)
    conus_mask = get_conus_mask(args.data_dir / "conus_mask.png")
    conus_pts = int(np.sum(conus_mask))
    print(
        f"=== CONUS land mask ready: {conus_pts:,} / {GRID_W * GRID_H:,} "
        f"grid cells ({100.0 * conus_pts / (GRID_W * GRID_H):.1f}%) ==="
    )

    # First-run bootstrap: pull 1 recent verified Day-1 case so the UI has scores immediately
    has_existing_stage4 = any(args.data_dir.glob("*/stage4.png"))
    if not has_existing_stage4 and not args.skip_bootstrap:
        latest_completed = determine_recent_valid_ends(now_utc, count=1)[0]
        bootstrap_init = latest_completed - timedelta(hours=36)
        print(f"Fresh archive detected — bootstrapping Day 1 for {period_id_from_dt(latest_completed)}")
        ingest_cycle(args.data_dir, bootstrap_init, leads_override=[1], force=args.force)

    # Normal run: ingest latest full cycle, verify strictly over CONUS land, prune PNGs, build manifest
    ingest_cycle(args.data_dir, init_utc, force=args.force)
    update_stage4_and_verify(args.data_dir, now_utc, conus_mask=conus_mask, refresh_count=4)
    prune_old_periods(args.data_dir, now_utc, retain_days=args.retain_days)
    build_manifest(args.data_dir, now_utc)


if __name__ == "__main__":
    main()
