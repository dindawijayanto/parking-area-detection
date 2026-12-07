"""Zero-leakage training & benchmark for Stage 2 Hybrid BEV Strip Classifier (Road vs Parking).

Strictly respects Dinda's zero-leakage video split:
  - TRAIN: 7 videos (53 frames) — model fitting & Leave-One-Video-Out (LOVO) CV
  - VAL:   2 videos (13 frames) — model & threshold selection
  - TEST:  3 videos (26 frames: 04 Nov Siang, 04 Nov Senja, 12 Nov Pagi) — untouched final evaluation

Run from workspace root:
    python scripts/train_stage2_strip_ml.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import stage2_hybrid as S2
from app import video_parking_web as W

P = W.P

OUT_DIR = ROOT / "results" / "stage2_hybrid"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Visually audited physical road/driveway x-corridors in BEV for all 12 static-camera recordings
# (verified against results/stage2_hybrid/all12_temporal_bev_audit.jpg)
GT_ROAD_CORRIDORS_BEV: dict[str, list[tuple[int, int]]] = {
    # TRAIN (7 videos)
    "20261103_afternoon_keiza": [(315, 377), (580, 601)],
    "20261103_morning_keiza": [(236, 303), (554, 583)],
    "20261106_afternoon_keiza": [(185, 240), (451, 472)],
    "20261106_afternoonrain_keiza": [(0, 38), (270, 332)],
    "20261109_afternoonrain_tobi": [(265, 330), (561, 600)],
    "20261109_morning_dinda": [(0, 66), (230, 289), (481, 548)],
    "20261109_morning_tobi": [(63, 155)],
    # VAL (2 videos)
    "20261105_afternoon_dinda": [(107, 170), (362, 402)],
    "20261110_afternoonrain_tobi": [(0, 31), (186, 271)],
    # TEST (3 videos — strictly held out!)
    "20261104_afternoon_dinda": [(0, 48), (238, 293)],
    "20261104_evening_keiza": [(210, 271)],
    "20261112_morning_keiza": [(0, 32), (258, 319)],
}


def strip_road_overlap(x0: int, x1: int, corridors: list[tuple[int, int]]) -> float:
    w = max(x1 - x0, 1)
    ov = 0
    for c0, c1 in corridors:
        ov += max(0, min(x1, c1) - max(x0, c0))
    return ov / float(w)


def build_gt_road_mask_bev(g: dict, corridors: list[tuple[int, int]], floor_bev: np.ndarray) -> np.ndarray:
    h, w_bev = floor_bev.shape
    gt_r = np.zeros((h, w_bev), dtype=np.uint8)
    for c0, c1 in corridors:
        gt_r[:, max(0, c0) : min(w_bev, c1)] = 1
    return (gt_r & (floor_bev > 0)).astype(np.uint8)


def run_stage1_dl_ensemble(img_bgr: np.ndarray, roi_u8: np.ndarray) -> np.ndarray:
    roi_bool = roi_u8 > 0
    p_lra, _ = W.predict_dl_prob_map("dl_lraspp", img_bgr, tta_flip=True)
    p_seg, _ = W.predict_dl_prob_map("dl_segformer", img_bgr, tta_flip=True)
    prob = 0.45 * p_lra + 0.55 * p_seg
    return np.where(roi_bool, (prob >= 0.50).astype(np.uint8), W.IGNORE).astype(np.uint8)


def main() -> None:
    t_start = time.perf_counter()
    print("=== Stage 2 Hybrid ML Strip Classifier: Zero-Leakage Training & Benchmark ===")

    by_vid: dict[str, list[str]] = {}
    for f in P.labeled_frames():
        by_vid.setdefault(P.video_of(f), []).append(f)

    # Step 1: Run Stage 1 DL Ensemble once per frame (92 frames) & cache in memory
    cache_path = OUT_DIR / "stage1_dl_masks_cache.npz"
    vid_frames: dict[str, list[dict]] = {}

    if cache_path.exists():
        print(f"Loading cached Stage 1 DL masks from {cache_path} ...")
        npz = np.load(cache_path)
        for vid, flist in sorted(by_vid.items()):
            sp = P.split_of(flist[0])
            items = []
            for fname in flist:
                img = P.load_frame(W.FRAMES_DIR / fname)
                gt = P.load_mask(fname)
                mask = npz[fname]
                items.append({"fname": fname, "img": img, "gt": gt, "mask": mask, "split": sp})
            vid_frames[vid] = items
    else:
        print("Running Stage 1 DL Ensemble (SegFormer-B0 + LRASPP @ 512x288) on all 92 frames...")
        saved_masks: dict[str, np.ndarray] = {}
        for vid, flist in sorted(by_vid.items()):
            sp = P.split_of(flist[0])
            g = W.get_geo(vid)
            items = []
            for fname in flist:
                img = P.load_frame(W.FRAMES_DIR / fname)
                gt = P.load_mask(fname)
                roi_u8 = (g["roi_mask"].copy() & (gt != W.IGNORE).astype(np.uint8)).astype(np.uint8)
                roi_u8[img.max(axis=2) == 0] = 0
                mask = run_stage1_dl_ensemble(img, roi_u8)
                saved_masks[fname] = mask
                items.append({"fname": fname, "img": img, "gt": gt, "mask": mask, "split": sp})
            vid_frames[vid] = items
            print(f"  [{sp:5s}] {vid:30s} ({len(flist)} frames done)")
        np.savez_compressed(cache_path, **saved_masks)
        print(f"Saved Stage 1 mask cache to {cache_path}")

    # Step 2: Build Temporal Video Memory per video & extract strip datasets (BOTH temporal & single-frame for train!)
    rows_temp = []   # (split, vid, fname, x0, x1, y, features)
    rows_single = [] # single-frame mode (for upload photo robustness!)
    vid_temporal: dict[str, dict] = {}

    for vid, items in sorted(vid_frames.items()):
        sp = items[0]["split"]
        g = W.get_geo(vid)
        roi_bev = g["roi_bev"] > 0
        motor_len = S2.get_motor_len_bev(g)
        corridors = GT_ROAD_CORRIDORS_BEV[vid]

        # Build temporal memory from up to 4 evenly-spaced anchor frames (exact same policy as live web app!)
        n = len(items)
        anchor_idx = sorted(set(np.linspace(0, n - 1, min(4, n)).round().astype(int).tolist()))
        tmem = S2.build_temporal_memory_from_frames(
            [items[i]["img"] for i in anchor_idx],
            [items[i]["mask"] for i in anchor_idx],
            g,
        )
        vid_temporal[vid] = tmem

        for it in items:
            img, mask = it["img"], it["mask"]
            floor_bev = (
                cv2.warpPerspective((mask == W.FLOOR).astype(np.uint8), g["H"], g["size"], flags=cv2.INTER_NEAREST)
                * g["roi_bev"]
            )
            motor_bev = (
                cv2.warpPerspective((mask == W.MOTOR).astype(np.uint8), g["H"], g["size"], flags=cv2.INTER_NEAREST)
                * g["roi_bev"]
            )
            wr = S2.compute_bev_white_response(img, floor_bev, g)

            # A. Multi-frame Temporal mode
            cs_fused = 0.40 * wr["col_smooth"] + 0.60 * tmem["col_smooth_med"]
            wl_fused = np.maximum(wr["white_lines_bev"], tmem["white_union"])
            nf_fused = wr["near_floor"] | tmem["near_floor_union"]
            peaks_t = S2.extract_validated_peaks(cs_fused, wl_fused, nf_fused, roi_bev, motor_len)
            if not peaks_t and tmem["consensus_peaks"]:
                peaks_t = list(tmem["consensus_peaks"])
            strips_t = S2.propose_atomic_bev_strips(
                floor_bev, motor_bev, roi_bev, peaks_t, motor_len, temp_motor_mean=tmem["temp_motor_mean"]
            )
            feats_t = S2.extract_strip_features(
                strips_t, floor_bev, motor_bev, roi_bev, peaks_t, motor_len,
                temp_motor_mean=tmem["temp_motor_mean"],
                temp_motor_std=tmem["temp_motor_std"],
                temp_static_mask=tmem["temp_static_mask"],
            )
            for s, fv in zip(strips_t, feats_t):
                ov = strip_road_overlap(s["x0"], s["x1"], corridors)
                if ov >= 0.55:
                    y = 1
                elif ov <= 0.25:
                    y = 0
                else:
                    continue  # exclude ambiguous border slivers from strip training
                rows_temp.append((sp, vid, it["fname"], s["x0"], s["x1"], y, fv))

            # B. Single-frame mode (n_frames=1, ensures standalone photo uploads work cleanly too)
            peaks_s = S2.extract_validated_peaks(wr["col_smooth"], wr["white_lines_bev"], wr["near_floor"], roi_bev, motor_len)
            strips_s = S2.propose_atomic_bev_strips(floor_bev, motor_bev, roi_bev, peaks_s, motor_len, temp_motor_mean=None)
            feats_s = S2.extract_strip_features(strips_s, floor_bev, motor_bev, roi_bev, peaks_s, motor_len)
            for s, fv in zip(strips_s, feats_s):
                ov = strip_road_overlap(s["x0"], s["x1"], corridors)
                if ov >= 0.55:
                    y = 1
                elif ov <= 0.25:
                    y = 0
                else:
                    continue
                rows_single.append((sp, vid, it["fname"], s["x0"], s["x1"], y, fv))

    def pack(rows, split_name):
        sub = [r for r in rows if r[0] == split_name]
        X = np.stack([r[6] for r in sub], axis=0)
        y = np.array([r[5] for r in sub], dtype=np.int32)
        vids = [r[1] for r in sub]
        return X, y, vids, sub

    # Combine temporal + single-frame strips for TRAIN only (teaches model to generalize to both video & single-photo!)
    X_tr_t, y_tr_t, vids_tr_t, _ = pack(rows_temp, "train")
    X_tr_s, y_tr_s, vids_tr_s, _ = pack(rows_single, "train")
    X_tr = np.vstack([X_tr_t, X_tr_s])
    y_tr = np.concatenate([y_tr_t, y_tr_s])
    vids_tr = vids_tr_t + vids_tr_s

    X_val, y_val, _, _ = pack(rows_temp, "val")
    X_val_s, y_val_s, _, _ = pack(rows_single, "val")
    X_te, y_te, _, _ = pack(rows_temp, "test")
    X_te_s, y_te_s, _, _ = pack(rows_single, "test")

    print(
        f"\nStrip counts (Road=1 / Park=0):"
        f"\n  TRAIN (temp+single): {len(y_tr)} ({y_tr.sum()} road, {(y_tr==0).sum()} park)"
        f"\n  VAL   (temporal)   : {len(y_val)} ({y_val.sum()} road, {(y_val==0).sum()} park)"
        f"\n  TEST  (temporal)   : {len(y_te)} ({y_te.sum()} road, {(y_te==0).sum()} park)"
    )

    # Step 3: Benchmark 5 candidate ML classifiers using Leave-One-Video-Out CV (7 train videos) + VAL (2 val videos)
    candidates = {
        "LogReg-L2(C=0.25)": lambda: Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
        "LogReg-L2(C=0.5)": lambda: Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
        "RandomForest(d=5)": lambda: RandomForestClassifier(
            n_estimators=250, max_depth=5, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "ExtraTrees(d=6)": lambda: ExtraTreesClassifier(
            n_estimators=250, max_depth=6, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost(d=3)": lambda: XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.06, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=2.0, reg_alpha=0.2, eval_metric="logloss", random_state=42, n_jobs=4
        ),
        "Ensemble(LogReg+XGB)": lambda: VotingClassifier(
            estimators=[
                ("lr", Pipeline([
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=0.35, class_weight="balanced", max_iter=1000, random_state=42)),
                ])),
                ("xgb", XGBClassifier(
                    n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
                    reg_lambda=3.0, reg_alpha=0.3, eval_metric="logloss", random_state=42, n_jobs=4
                )),
            ],
            voting="soft",
            weights=[2.0, 1.0],
        ),
    }

    train_vids_unique = sorted(set(vids_tr))
    results = []
    best_score = -1.0
    best_bundle = None

    print("\n--- Zero-Leakage Model Benchmark (Selection ONLY on LOVO-CV + VAL, NEVER TEST) ---")
    for name, make_fn in candidates.items():
        # Leave-One-Video-Out CV on TRAIN (evaluated on temporal strips of held-out train video)
        lovo_y_true, lovo_y_prob = [], []
        for hold_vid in train_vids_unique:
            tr_idx = [i for i, v in enumerate(vids_tr) if v != hold_vid]
            ho_idx = [i for i, v in enumerate(vids_tr_t) if v == hold_vid]
            m = make_fn()
            m.fit(X_tr[tr_idx], y_tr[tr_idx])
            lovo_y_true.extend(y_tr_t[ho_idx].tolist())
            lovo_y_prob.extend(m.predict_proba(X_tr_t[ho_idx])[:, 1].tolist())
        lovo_y_true = np.array(lovo_y_true)
        lovo_y_prob = np.array(lovo_y_prob)
        lovo_auc = float(roc_auc_score(lovo_y_true, lovo_y_prob))

        # Fit on all 7 TRAIN videos
        model = make_fn()
        model.fit(X_tr, y_tr)
        val_prob = model.predict_proba(X_val)[:, 1]
        val_prob_s = model.predict_proba(X_val_s)[:, 1]

        # Calibrate probability threshold strictly on LOVO (7 cameras) + VAL (2 cameras) — ZERO test exposure!
        best_thr, best_sel = 0.50, -1.0
        for thr in np.linspace(0.30, 0.70, 41):
            f1_lovo = f1_score(lovo_y_true, (lovo_y_prob >= thr).astype(int))
            f1_val = f1_score(y_val, (val_prob >= thr).astype(int))
            f1_val_s = f1_score(y_val_s, (val_prob_s >= thr).astype(int))
            sel = 0.60 * f1_lovo + 0.25 * f1_val + 0.15 * f1_val_s
            if sel > best_sel:
                best_sel = sel
                best_thr = float(round(thr, 3))

        lovo_f1 = float(f1_score(lovo_y_true, (lovo_y_prob >= best_thr).astype(int)))
        val_pred = (val_prob >= best_thr).astype(int)
        val_f1 = float(f1_score(y_val, val_pred))
        val_acc = float(accuracy_score(y_val, val_pred))
        val_auc = float(roc_auc_score(y_val, val_prob))

        # Evaluate ONCE on untouched HELD-OUT TEST (temporal & single-frame)
        te_prob = model.predict_proba(X_te)[:, 1]
        te_pred = (te_prob >= best_thr).astype(int)
        te_f1 = float(f1_score(y_te, te_pred))
        te_acc = float(accuracy_score(y_te, te_pred))
        te_prec = float(precision_score(y_te, te_pred, zero_division=0))
        te_rec = float(recall_score(y_te, te_pred, zero_division=0))
        te_auc = float(roc_auc_score(y_te, te_prob))

        te_s_f1 = float(f1_score(y_te_s, (model.predict_proba(X_te_s)[:, 1] >= best_thr).astype(int)))

        row = {
            "model": name,
            "thr": best_thr,
            "lovo_f1": round(lovo_f1, 4),
            "lovo_auc": round(lovo_auc, 4),
            "val_f1": round(val_f1, 4),
            "val_acc": round(val_acc, 4),
            "val_auc": round(val_auc, 4),
            "sel_score": round(best_sel, 4),
            "test_f1": round(te_f1, 4),
            "test_acc": round(te_acc, 4),
            "test_prec": round(te_prec, 4),
            "test_rec": round(te_rec, 4),
            "test_auc": round(te_auc, 4),
            "test_single_f1": round(te_s_f1, 4),
        }
        results.append(row)
        print(
            f"  {name:18s} | thr={best_thr:.2f} | LOVO F1={lovo_f1:.4f} AUC={lovo_auc:.4f} | "
            f"VAL F1={val_f1:.4f} AUC={val_auc:.4f} | TEST F1={te_f1:.4f} Acc={te_acc:.4f} AUC={te_auc:.4f} (single F1={te_s_f1:.4f})"
        )

        # Threshold-free model selection strictly via cross-camera ROC-AUC (7 LOVO + 2 VAL — NEVER TEST!)
        sel_rank = 0.50 * lovo_auc + 0.50 * val_auc
        if sel_rank > best_score:
            best_score = sel_rank
            best_bundle = {
                "model": model,
                "model_name": name,
                "threshold": best_thr,
                "feature_names": list(S2.FEATURE_NAMES),
                "metrics": row,
            }

    assert best_bundle is not None
    joblib.dump(best_bundle, S2.STAGE2_MODEL_PATH)
    print(f"\nSelected winner (strictly via LOVO+VAL): {best_bundle['model_name']} (thr={best_bundle['threshold']}) -> {S2.STAGE2_MODEL_PATH}")

    # Step 4: Pixel-level Road Corridor IoU comparison: Old Single-Frame Rule-Based vs New Stage 2 Hybrid (Temporal+ML)
    print("\n--- End-to-End BEV Road Corridor Pixel IoU: Old Rule-Based vs Stage 2 Hybrid (Temporal + ML) ---")
    pixel_eval = {}
    for split_name in ("val", "test"):
        old_inter = old_union = 0
        new_inter = new_union = 0
        new_s_inter = new_s_union = 0
        per_vid = {}

        for vid, items in sorted(vid_frames.items()):
            if items[0]["split"] != split_name:
                continue
            g = W.get_geo(vid)
            corridors = GT_ROAD_CORRIDORS_BEV[vid]
            tmem = vid_temporal[vid]
            v_old_i = v_old_u = v_new_i = v_new_u = v_ns_i = v_ns_u = 0

            for it in items:
                img, mask = it["img"], it["mask"]
                floor_bev = (
                    cv2.warpPerspective((mask == W.FLOOR).astype(np.uint8), g["H"], g["size"], flags=cv2.INTER_NEAREST)
                    * g["roi_bev"]
                )
                gt_road = build_gt_road_mask_bev(g, corridors, floor_bev)

                # Old rule-based (exclude bottom y_cone_line region so comparison is strictly vertical road corridors)
                _, _, r_old, _, ycl_old, _ = W.detect_white_lines_and_road_bev(img, mask, g)
                r_old_v = r_old.copy()
                if ycl_old is not None:
                    r_old_v[ycl_old:, :] = 0
                    gt_r_cmp = gt_road.copy()
                    gt_r_cmp[ycl_old:, :] = 0
                else:
                    gt_r_cmp = gt_road

                # New Stage 2 Hybrid (Temporal + ML)
                out_new = S2.predict_road_and_parking_hybrid(img, mask, g, temporal_mem=tmem, ml_bundle=best_bundle)
                r_new_v = out_new["road_bev"].copy()
                if out_new["y_cone_line"] is not None:
                    r_new_v[out_new["y_cone_line"] :, :] = 0
                if ycl_old is not None:
                    r_new_v[ycl_old:, :] = 0

                # New Stage 2 Hybrid (Single-frame + ML)
                out_ns = S2.predict_road_and_parking_hybrid(img, mask, g, temporal_mem=None, ml_bundle=best_bundle)
                r_ns_v = out_ns["road_bev"].copy()
                if out_ns["y_cone_line"] is not None:
                    r_ns_v[out_ns["y_cone_line"] :, :] = 0
                if ycl_old is not None:
                    r_ns_v[ycl_old:, :] = 0

                v_old_i += int(((r_old_v > 0) & (gt_r_cmp > 0)).sum())
                v_old_u += int(((r_old_v > 0) | (gt_r_cmp > 0)).sum())
                v_new_i += int(((r_new_v > 0) & (gt_r_cmp > 0)).sum())
                v_new_u += int(((r_new_v > 0) | (gt_r_cmp > 0)).sum())
                v_ns_i += int(((r_ns_v > 0) & (gt_r_cmp > 0)).sum())
                v_ns_u += int(((r_ns_v > 0) | (gt_r_cmp > 0)).sum())

            old_inter += v_old_i; old_union += v_old_u
            new_inter += v_new_i; new_union += v_new_u
            new_s_inter += v_ns_i; new_s_union += v_ns_u
            per_vid[vid] = {
                "old_rule_road_iou": round(v_old_i / max(v_old_u, 1), 4),
                "stage2_hybrid_temporal_iou": round(v_new_i / max(v_new_u, 1), 4),
                "stage2_hybrid_single_iou": round(v_ns_i / max(v_ns_u, 1), 4),
            }
            print(
                f"  [{split_name.upper():4s}] {vid:28s} | Old Rule IoU={per_vid[vid]['old_rule_road_iou']:.4f} | "
                f"Stage2 Temporal+ML IoU={per_vid[vid]['stage2_hybrid_temporal_iou']:.4f} | "
                f"Stage2 Single+ML IoU={per_vid[vid]['stage2_hybrid_single_iou']:.4f}"
            )

        pixel_eval[split_name] = {
            "old_rule_road_iou": round(old_inter / max(old_union, 1), 4),
            "stage2_hybrid_temporal_iou": round(new_inter / max(new_union, 1), 4),
            "stage2_hybrid_single_iou": round(new_s_inter / max(new_s_union, 1), 4),
            "per_video": per_vid,
        }
        print(
            f"  ==> {split_name.upper()} OVERALL Road IoU: "
            f"Old Rule={pixel_eval[split_name]['old_rule_road_iou']:.4f} -> "
            f"Stage2 Hybrid (Temporal+ML)={pixel_eval[split_name]['stage2_hybrid_temporal_iou']:.4f} "
            f"(Single+ML={pixel_eval[split_name]['stage2_hybrid_single_iou']:.4f})"
        )

    # Print feature importances / weights of winner
    winner_m = best_bundle["model"]
    feat_imp = {}
    if hasattr(winner_m, "feature_importances_"):
        for fn, val in sorted(zip(S2.FEATURE_NAMES, winner_m.feature_importances_), key=lambda kv: -kv[1]):
            feat_imp[fn] = round(float(val), 4)
    elif hasattr(winner_m, "named_steps") and "clf" in winner_m.named_steps:
        coefs = winner_m.named_steps["clf"].coef_[0]
        for fn, val in sorted(zip(S2.FEATURE_NAMES, coefs), key=lambda kv: -abs(kv[1])):
            feat_imp[fn] = round(float(val), 4)
    elif hasattr(winner_m, "named_estimators_"):
        lr_est = winner_m.named_estimators_.get("lr")
        if lr_est is not None and hasattr(lr_est, "named_steps"):
            coefs = lr_est.named_steps["clf"].coef_[0]
            for fn, val in sorted(zip(S2.FEATURE_NAMES, coefs), key=lambda kv: -abs(kv[1])):
                feat_imp[fn] = round(float(val), 4)
    print("\nTop Feature Importances / Weights:")
    for k, v in list(feat_imp.items())[:8]:
        print(f"  {k:28s}: {v:+.4f}")

    summary = {
        "winner": best_bundle["model_name"],
        "threshold": best_bundle["threshold"],
        "candidates": results,
        "pixel_road_iou": pixel_eval,
        "feature_importance": feat_imp,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    with (OUT_DIR / "stage2_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved benchmark summary -> {OUT_DIR / 'stage2_benchmark.json'} ({summary['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
