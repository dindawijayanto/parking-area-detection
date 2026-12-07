"""Export a standalone, zero-backend static bundle of ParkirVision with real pre-rendered
predictions for Vercel and Hugging Face Static Spaces.

Usage:
    python deploy/static_export.py
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import stage2_hybrid as S2
from app import video_parking_web as V

OUT_DIR = ROOT / "deploy" / "static_site"
DATA_DIR = OUT_DIR / "static_data"
IMG_DIR = DATA_DIR / "img"

SHOWCASE_SOURCES = {
    "mp4:05-11-afternoon",
    "mp4:09-11-morning",
    "rec:20261104_evening_keiza",
    "rec:20261106_afternoon_keiza",
    "rec:20261110_afternoonrain_tobi",
}

ALL_FRAMES_MODELS = ["dl_pcd_dinda", "dl_ensemble", "dl_segformer", "dl_lraspp", "pcd"]
SHOWCASE_FULL_MODELS = ["xgb_v4", "dl_deeplab", "dl_pcd_segformer", "dl_pcd_lraspp", "xgb", "rf"]
SNAPSHOT_MODELS: list[str] = []


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", s).strip("_")


def save_webp(bgr: np.ndarray, out_path: Path, max_w: int = 1280, quality: int = 82) -> None:
    h, w = bgr.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
        bgr = cv2.resize(bgr, (max_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed encoding WebP: {out_path}")
    out_path.write_bytes(buf.tobytes())


def save_data_uri_as_webp(data_uri: str | None, out_path: Path, quality: int = 84) -> str | None:
    if not data_uri or "," not in data_uri:
        return None
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    save_webp(bgr, out_path, max_w=720, quality=quality)
    return f"./static_data/img/{out_path.relative_to(IMG_DIR).as_posix()}"


def build_render_plan(sources: list[dict]) -> list[tuple[str, str, int]]:
    plan: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str, int]] = set()

    def add(sid: str, mid: str, fidx: int) -> None:
        key = (sid, mid, fidx)
        if key not in seen:
            seen.add(key)
            plan.append(key)

    for s in sources:
        sid = s["id"]
        n = int(s["frameCount"])
        is_showcase = sid in SHOWCASE_SOURCES

        for mid in ALL_FRAMES_MODELS:
            for fidx in range(n):
                add(sid, mid, fidx)

        for mid in SHOWCASE_FULL_MODELS:
            if is_showcase:
                for fidx in range(n):
                    add(sid, mid, fidx)
            else:
                add(sid, mid, 0)

        if is_showcase:
            for mid in SNAPSHOT_MODELS:
                add(sid, mid, 0)
                if sid == "rec:20261104_evening_keiza" and n > 7:
                    add(sid, mid, 7)

    return plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--incremental", action="store_true", help="Keep existing static_data and only re-render matching entries.")
    parser.add_argument("--only-models", nargs="*", default=None)
    parser.add_argument("--only-sources", nargs="*", default=None)
    args = parser.parse_args()

    t_start = time.perf_counter()
    if not args.incremental and OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # Copy UI assets
    ui_dir = ROOT / "app" / "video_parking_ui"
    for fname in ("index.html", "style.css", "app.js"):
        shutil.copy2(ui_dir / fname, OUT_DIR / fname)

    # Vercel config for clean caching
    vercel_cfg = {
        "headers": [
            {
                "source": "/static_data/img/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}],
            },
            {
                "source": "/(.*)\\.(css|js)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=3600"}],
            },
        ]
    }
    (OUT_DIR / "vercel.json").write_text(json.dumps(vercel_cfg, indent=2), encoding="utf-8")

    # Warm up backend resources
    V.load_pcd_resources()
    V.load_ml_bundle("xgb_v4")
    S2.load_stage2_ml_bundle()

    catalog = V.build_catalog()
    (DATA_DIR / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    plan = build_render_plan(catalog["sources"])
    if args.only_models or args.only_sources:
        mset = set(args.only_models or [])
        sset = set(args.only_sources or [])
        plan = [
            (sid, mid, fidx)
            for (sid, mid, fidx) in plan
            if (mid in mset) or (sid in sset)
        ]

    manifest_path = DATA_DIR / "manifest.json"
    manifest_frames: dict[str, dict] = {}
    if args.incremental and manifest_path.exists():
        manifest_frames = json.loads(manifest_path.read_text(encoding="utf-8")).get("frames", {})

    print(f"Exporting {len(plan)} (source, model, frame) entries to {OUT_DIR}...", flush=True)
    for idx, (sid, mid, fidx) in enumerate(plan, start=1):
        res = V.run_detection_cached(sid, fidx, mid)

        vis_overlay = V.render_camera_overlay(
            res,
            view_mode="overlay",
            show_free=True,
            show_motor=True,
            show_roi=True,
            show_badges=True,
            separate_road=True,
            show_white_lines=True,
            opacity=0.48,
        )
        vis_orig = V.render_camera_overlay(
            res,
            view_mode="original",
            show_free=True,
            show_motor=True,
            show_roi=True,
            show_badges=True,
            separate_road=True,
            show_white_lines=True,
            opacity=0.48,
        )

        sub = IMG_DIR / slug(sid) / mid
        ov_path = sub / f"f{fidx:03d}_ov.webp"
        or_path = sub / f"f{fidx:03d}_or.webp"
        bev_path = sub / f"f{fidx:03d}_bev.webp"
        bev_raw_path = sub / f"f{fidx:03d}_bev_raw.webp"

        save_webp(vis_overlay, ov_path, max_w=1280, quality=82)
        save_webp(vis_orig, or_path, max_w=1280, quality=84)
        bev_url = save_data_uri_as_webp(res.get("bev_b64"), bev_path, quality=84)
        bev_raw_url = save_data_uri_as_webp(res.get("bev_b64_raw"), bev_raw_path, quality=82)

        key = f"{sid}|{mid}|{fidx}"
        manifest_frames[key] = {
            "overlayImg": f"./static_data/img/{ov_path.relative_to(IMG_DIR).as_posix()}",
            "origImg": f"./static_data/img/{or_path.relative_to(IMG_DIR).as_posix()}",
            "bevImg": bev_url,
            "bevRawImg": bev_raw_url,
            "freeSpaces": res["free_spaces"],
            "freeSpacesRaw": res["free_spaces_raw"],
            "motorCount": res["motor_count"],
            "occupiedPercent": res["occupied_pct"],
            "occupiedPercentRaw": res["occupied_pct_raw"],
            "roadPercent": res["road_pct"],
            "whiteLineCount": res["white_line_count"],
            "floorEquiv": res["floor_equiv"],
            "floorEquivRaw": res["floor_equiv_raw"],
            "roiEquiv": res["roi_equiv"],
            "roiEquivRaw": res["roi_equiv_raw"],
            "latencyMs": res["latency_ms"],
            "gtFreeSpaces": res["gt_free"],
            "liveMiou": res["live_miou"],
            "frameLabel": res["label"],
            "stage2Model": res.get("stage2_model", "none"),
            "temporalFrames": res.get("temporal_frames", 1),
        }

        if idx % 40 == 0 or idx == len(plan):
            elapsed = time.perf_counter() - t_start
            print(f"  [{idx}/{len(plan)}] {sid} · {mid} · f{fidx} ({elapsed:.1f}s)", flush=True)

    manifest = {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "entryCount": len(manifest_frames),
        "frames": manifest_frames,
    }
    (DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    total_files = sum(1 for p in OUT_DIR.rglob("*") if p.is_file())
    total_mb = sum(p.stat().st_size for p in OUT_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"DONE in {time.perf_counter() - t_start:.1f}s -> {total_files} files, {total_mb:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
