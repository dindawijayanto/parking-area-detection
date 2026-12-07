"""Sync exported PNG masks from Masking Parkir back into data/annotations/masks/ (960x540 aligned).

Scans %USERPROFILE%\\Downloads (and any --extra-dir) for exported
`<rec_id>_<MM-SS>_(crop|full)_mask*.png` files newer than preloaded-masks,
updates masking-parkir/public/dataset/preloaded-masks/ + index.json,
projects them onto data/raw/frames/<vid>_t<SSS>.jpg (960x540) via SIFT+RANSAC
homography, and writes the final ground-truth PNG into data/annotations/masks/.

Run after relabeling & clicking 'Ekspor mask' in Masking Parkir:
    python scripts/sync_relabel_masks.py
    python scripts/sync_relabel_masks.py --rec 08-10-11-2026-afternoon-rainy-top-tobi
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "pcd"))
import pipeline as P  # noqa: E402

MP_ROOT = ROOT / "masking-parkir"
DS_DIR = MP_ROOT / "public" / "dataset"
PRE_DIR = DS_DIR / "preloaded-masks"
PRE_INDEX = PRE_DIR / "index.json"
FRAMES_DIR = ROOT / "data" / "raw" / "frames"
MASK_DIR = ROOT / "data" / "annotations" / "masks"
DL_DIR = Path(os.path.expandvars(r"%USERPROFILE%\Downloads"))

REC_TO_VID = {
    "01-03-11-2026-afternoon-top-keiza": "20261103_afternoon_keiza",
    "02-03-11-2026-morning-top-keiza": "20261103_morning_keiza",
    "03-04-11-2026-afternoon-top-dinda": "20261104_afternoon_dinda",
    "04-04-11-2026-evening-top-keiza": "20261104_evening_keiza",
    "05-05-11-2026-afternoon-top-dinda": "20261105_afternoon_dinda",
    "06-06-11-2026-afternoon-top-keiza": "20261106_afternoon_keiza",
    "07-06-11-2026-afternoonrain-top-keiza": "20261106_afternoonrain_keiza",
    "08-10-11-2026-afternoon-rainy-top-tobi": "20261110_afternoonrain_tobi",
    "09-12-11-2026-morning-top-keiza": "20261112_morning_keiza",
    "11-9-11-2026-afternoon-rainy-top-tobi": "20261109_afternoonrain_tobi",
    "12-9-11-2026-morning-top-dinda": "20261109_morning_dinda",
    "13-9-11-2026-morning-top-tobi": "20261109_morning_tobi",
}

PAT = re.compile(r"^(?P<rec>.+?)_(?P<ts>\d{2}-\d{2})_(?P<kind>crop|full)_mask(?:\s*\(\d+\))?\.png$", re.I)


def ts_to_sec(ts: str) -> int:
    mm, ss = ts.split("-")
    return int(mm) * 60 + int(ss)


def align_mask_to_frame(src_img: np.ndarray, src_mask: np.ndarray, dst_frame_960: np.ndarray, roi_mask_960: np.ndarray) -> tuple[np.ndarray, int]:
    """Warp src_mask (in src_img coords) to match aligned 960x540 dataset frame via SIFT+RANSAC."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=4500)
    kp1, d1 = sift.detectAndCompute(clahe.apply(cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY)), None)
    kp2, d2 = sift.detectAndCompute(clahe.apply(cv2.cvtColor(dst_frame_960, cv2.COLOR_BGR2GRAY)), None)
    if d1 is None or d2 is None:
        raise RuntimeError("Tidak cukup fitur SIFT untuk menyelaraskan gambar.")

    pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        raise RuntimeError(f"Good SIFT matches terlalu sedikit: {len(good)}")

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(pts1, pts2, cv2.RANSAC, 4.0)
    n_inl = int(inl.sum()) if inl is not None else 0
    if H is None or n_inl < 30:
        raise RuntimeError(f"Homography gagal (inliers={n_inl})")

    # Keep track of valid source footprint so pixels outside crop/full border become IGNORE (255)
    valid_src = np.ones(src_img.shape[:2], dtype=np.uint8)
    valid_warped = cv2.warpPerspective(valid_src, H, (P.SEG_W, P.SEG_H), flags=cv2.INTER_NEAREST) > 0
    mask_clean = np.where((src_mask == P.FLOOR) | (src_mask == P.MOTOR), src_mask, P.IGNORE).astype(np.uint8)
    warped = cv2.warpPerspective(
        mask_clean, H, (P.SEG_W, P.SEG_H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=P.IGNORE
    )
    warped[~valid_warped] = P.IGNORE
    warped[roi_mask_960 == 0] = P.IGNORE
    warped[dst_frame_960.max(axis=2) == 0] = P.IGNORE
    return warped, n_inl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rec", default="08-10-11-2026-afternoon-rainy-top-tobi", help="Filter recording id (or 'all')")
    ap.add_argument("--from-preloaded", action="store_true", help="Also sync even if no newer Downloads file exists")
    ap.add_argument("--extra-dir", type=Path, help="Optional extra folder to scan for exported *_mask*.png")
    args = ap.parse_args()

    scan_dirs = [PRE_DIR]
    if DL_DIR.exists():
        scan_dirs.append(DL_DIR)
    if args.extra_dir and args.extra_dir.exists():
        scan_dirs.append(args.extra_dir)

    latest: dict[tuple[str, str], tuple[float, Path, str, Path]] = {}
    for sdir in scan_dirs:
        if not sdir.exists():
            continue
        is_dl = sdir != PRE_DIR
        for p in sdir.glob("*.png"):
            m = PAT.match(p.name)
            if not m:
                continue
            rec, ts, kind = m.group("rec"), m.group("ts"), m.group("kind").lower()
            if args.rec != "all" and rec != args.rec:
                continue
            if rec not in REC_TO_VID:
                continue
            key = (rec, ts)
            mt = p.stat().st_mtime
            if key not in latest or mt > latest[key][0] or (is_dl and not latest[key][3].parent.samefile(DL_DIR) and mt >= latest[key][0]):
                latest[key] = (mt, p, kind, sdir)

    if not latest:
        print("Belum ada file *_mask.png yang cocok di Downloads atau preloaded-masks.")
        return

    index_data = json.loads(PRE_INDEX.read_text(encoding="utf-8")) if PRE_INDEX.exists() else {"masks": {}}
    masks_map = index_data.setdefault("masks", {})
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    updated = 0

    for (rec, ts), (_, src_mask_path, kind, sdir) in sorted(latest.items()):
        if not args.from_preloaded and sdir == PRE_DIR:
            # Skip preloaded-masks unless explicitly requested or a Downloads export was found
            continue

        vid = REC_TO_VID[rec]
        t_sec = ts_to_sec(ts)
        frame_name = f"{vid}_t{t_sec:03d}.jpg"
        dst_frame_path = FRAMES_DIR / frame_name
        if not dst_frame_path.exists():
            print(f"[SKIP] Frame aligned tidak ditemukan: {dst_frame_path}")
            continue

        src_img_path = DS_DIR / rec / f"{rec}_{ts}_{kind}.jpg"
        src_img = cv2.imread(str(src_img_path))
        src_mask = cv2.imread(str(src_mask_path), cv2.IMREAD_GRAYSCALE)
        if src_img is None or src_mask is None:
            print(f"[SKIP] Gagal baca {src_img_path} atau {src_mask_path}")
            continue
        if src_mask.shape[:2] != src_img.shape[:2]:
            src_mask = cv2.resize(src_mask, (src_img.shape[1], src_img.shape[0]), interpolation=cv2.INTER_NEAREST)

        dst_frame = P.load_frame(dst_frame_path)
        roi_960 = P.roi_of(vid, dst_frame)
        warped_mask, n_inl = align_mask_to_frame(src_img, src_mask, dst_frame, roi_960)

        out_gt = MASK_DIR / f"{vid}_t{t_sec:03d}.png"
        cv2.imwrite(str(out_gt), warped_mask)

        # Also update Masking Parkir preloaded-masks so browser reload reflects the synced mask
        pre_name = f"{rec}_{ts}_{kind}_mask.png"
        pre_dst = PRE_DIR / pre_name
        if src_mask_path.resolve() != pre_dst.resolve():
            clean_src = np.where((src_mask == 0) | (src_mask == 1), src_mask, 255).astype(np.uint8)
            cv2.imwrite(str(pre_dst), clean_src)
        frame_url = f"/dataset/{rec}/{rec}_{ts}_{kind}.jpg"
        masks_map[frame_url] = {
            "url": f"/dataset/preloaded-masks/{pre_name}",
            "version": f"sync-{stamp}",
            "markIgnore": True,
        }
        updated += 1
        print(
            f"[SYNC] {src_mask_path.name} ({kind}) -> {out_gt.name} | inliers={n_inl} | "
            f"floor={(warped_mask==0).sum()} motor={(warped_mask==1).sum()} ign={(warped_mask==255).sum()}"
        )

    if updated:
        PRE_INDEX.write_text(json.dumps(index_data, indent=2) + "\n", encoding="utf-8")
        # Clear Stage 1 mask cache so Stage 2 re-evaluation / ParkirVision picks up updated GT
        s1_cache = ROOT / "results" / "stage2_hybrid" / "stage1_dl_masks_cache.npz"
        if s1_cache.exists():
            s1_cache.unlink()
        print(f"\nSelesai: {updated} mask disinkronkan ke {MASK_DIR}!")
    else:
        print("Tidak ada file *_mask.png baru di Downloads untuk disinkronkan.")


if __name__ == "__main__":
    main()
