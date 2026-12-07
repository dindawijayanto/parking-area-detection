"""Train V4 Tuned Full-Frame XGBoost directly addressing forensic audit failures:
1. Fuses Dinda's proven PCD signals (V-S, Otsu margin, Canny density, smoothed pcd_mask)
   + 26 local features from run_pcd + 4 raw BGR illumination-invariant features (34 features total).
2. Adds physics-matched synthetic dusk augmentation on Dinda's 53 train frames
   (darkened BEFORE run_pcd so model learns exact real-dusk post-hist_match distribution).
3. Tunes XGBoost regularization + asymmetric morphology (open_k, close_k, blur_sigma, thr)
   strictly on Dinda's 13 val frames (+ synthetic dusk val) — ZERO test leakage.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import optuna
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "pcd"))
sys.path.insert(0, str(ROOT / "src" / "ml"))

import parking as pk
import pipeline as P
from train_rf_vs_xgb import predict_prob_map
from train_rf_vs_xgb_v2 import (
    FEATURE_NAMES_V2,
    compute_fast_metrics,
    extract_pcd_features_v2,
    sample_pixels,
    smooth_prob_roi,
    synthesize_dusk,
)

PKL_SEG = ROOT / "data" / "processed" / "dataset_seg.pkl"
PKL_PCD = ROOT / "data" / "processed" / "dataset_pcd.pkl"
OUT_DIR = ROOT / "results" / "v4_tuned_fullframe"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_NAMES_V4 = FEATURE_NAMES_V2 + [
    "pcd_v_minus_s",
    "pcd_otsu_margin",
    "pcd_mask_soft",
    "pcd_mask_blur15",
    "raw_r_minus_b",
    "raw_v_clahe",
    "raw_msr_v",
    "raw_std11_s",
]

CLAHE_RAW = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def local_std(arr: np.ndarray, k: int) -> np.ndarray:
    m = cv2.boxFilter(arr, -1, (k, k))
    m2 = cv2.boxFilter(arr * arr, -1, (k, k))
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def apply_asym_morphology(pred_bin: np.ndarray, roi_mask: np.ndarray, open_k: int, close_k: int) -> np.ndarray:
    """Asymmetric elliptical opening (drop tiny floor specks) + closing (fill motor interior)."""
    out = (pred_bin > 0).astype(np.uint8)
    if open_k > 1:
        ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, ko)
    if close_k > 1:
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kc)
    return (out & roi_mask.astype(np.uint8)).astype(np.uint8)


def extract_features_v4(
    img_raw_bgr: np.ndarray,
    roi_u8: np.ndarray,
    pcd_cfg: dict,
    seg_cfg: dict,
    t_val,
    lab_ref,
) -> np.ndarray:
    """Extract 34 fused features: 26 local on run_pcd + 4 Dinda PCD signals + 4 raw BGR invariants."""
    _, hsv_pcd = P.run_pcd(img_raw_bgr, roi_u8, pcd_cfg, lab_ref)
    bgr_pcd = cv2.cvtColor(hsv_pcd, cv2.COLOR_HSV2BGR)
    base26 = extract_pcd_features_v2(bgr_pcd)

    # 4 Dinda PCD signals (proven 0.801 mIoU on dusk!)
    v_f = hsv_pcd[:, :, 2].astype(np.float32) / 255.0
    s_f = hsv_pcd[:, :, 1].astype(np.float32) / 255.0
    v_minus_s = v_f - s_f

    # Exact Otsu margin on V - S inside ROI
    score_u8 = np.uint8(np.clip((v_minus_s + 1.0) * 127.5, 0, 255))
    roi_bool = roi_u8 > 0
    if roi_bool.any():
        otsu_t, _ = cv2.threshold(score_u8[roi_bool], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_margin = (score_u8.astype(np.float32) - float(otsu_t)) / 255.0
    else:
        otsu_margin = np.zeros_like(v_minus_s)

    pcd_mask = P.segment(hsv_pcd, roi_u8, seg_cfg, t_val)[0]
    pcd_motor_bin = ((pcd_mask == 1) & roi_bool).astype(np.float32)
    pcd_mask_soft = smooth_prob_roi(pcd_motor_bin, roi_bool, sigma=3.0)
    pcd_mask_blur15 = smooth_prob_roi(pcd_motor_bin, roi_bool, sigma=9.0)

    # 4 Raw BGR illumination-invariant features (no global hist_match distortion)
    bgr_f = img_raw_bgr.astype(np.float32)
    bgr_sum = bgr_f.sum(axis=2) + 1.0
    raw_r_minus_b = (bgr_f[:, :, 2] - bgr_f[:, :, 0]) / bgr_sum
    hsv_raw = cv2.cvtColor(img_raw_bgr, cv2.COLOR_BGR2HSV)
    raw_v_clahe = cv2.medianBlur(CLAHE_RAW.apply(hsv_raw[:, :, 2]), 5).astype(np.float32) / 255.0
    lv = np.log1p(hsv_raw[:, :, 2].astype(np.float32))
    raw_msr_v = lv - (
        cv2.GaussianBlur(lv, (0, 0), 7)
        + cv2.GaussianBlur(lv, (0, 0), 21)
        + cv2.GaussianBlur(lv, (0, 0), 45)
    ) / 3.0
    raw_std11_s = local_std(hsv_raw[:, :, 1].astype(np.float32) / 255.0, 11)

    extra8 = np.stack(
        [
            v_minus_s,
            otsu_margin,
            pcd_mask_soft,
            pcd_mask_blur15,
            raw_r_minus_b,
            raw_v_clahe,
            raw_msr_v,
            raw_std11_s,
        ],
        axis=-1,
    ).astype(np.float32)
    return np.concatenate([base26, extra8], axis=-1).astype(np.float32)


def main():
    assert PKL_SEG.exists() and PKL_PCD.exists()
    with open(PKL_SEG, "rb") as f:
        d_seg = pickle.load(f)
    with open(PKL_PCD, "rb") as f:
        d_pcd = pickle.load(f)

    meta = d_pcd["meta"].reset_index(drop=True)
    geo = d_pcd["geo"]
    pcd_cfg = d_pcd["pcd_config"]
    seg_cfg = {
        **d_pcd["pcd_seg"],
        "adaptive": d_pcd["pcd_seg"]["adaptive"] and tuple(d_pcd["pcd_seg"]["adaptive"]),
        "edge": d_pcd["pcd_seg"]["edge"] and tuple(d_pcd["pcd_seg"]["edge"]),
    }
    t_val = d_pcd["pcd_t"]
    lab_ref = d_pcd["lab_reference_cdf"]

    train_idx = meta.index[meta["split"] == "train"].tolist()
    val_idx = meta.index[meta["split"] == "val"].tolist()
    test_idx = meta.index[meta["split"] == "test"].tolist()
    print(f"Dinda full-frame split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}", flush=True)

    # 1. Extract 34 fused features on Train (+ physics-matched synthetic dusk) & Val (+ synthetic dusk)
    t0 = time.time()
    rng_tr = np.random.default_rng(42)
    X_tr, y_tr = [], []
    for i in train_idx:
        im = d_seg["X"][i]
        mk = d_seg["Y"][i]
        roi_u8 = (mk != 255).astype(np.uint8)
        f_orig = extract_features_v4(im, roi_u8, pcd_cfg, seg_cfg, t_val, lab_ref)
        xs, ys = sample_pixels(f_orig, mk, n_per_frame=6500, rng=rng_tr)
        X_tr.extend(xs)
        y_tr.extend(ys)

        im_dusk = synthesize_dusk(im, rng_tr)
        f_dusk = extract_features_v4(im_dusk, roi_u8, pcd_cfg, seg_cfg, t_val, lab_ref)
        xs_d, ys_d = sample_pixels(f_dusk, mk, n_per_frame=3500, rng=rng_tr)
        X_tr.extend(xs_d)
        y_tr.extend(ys_d)

    X_train = np.concatenate(X_tr, axis=0)
    y_train = np.concatenate(y_tr, axis=0)

    rng_va = np.random.default_rng(123)
    X_va_l, y_va_l = [], []
    val_orig_items, val_dusk_items = [], []
    for i in val_idx:
        im = d_seg["X"][i]
        mk = d_seg["Y"][i]
        roi_u8 = (mk != 255).astype(np.uint8)
        roi_b = roi_u8 > 0
        f_o = extract_features_v4(im, roi_u8, pcd_cfg, seg_cfg, t_val, lab_ref)
        val_orig_items.append((f_o, mk, roi_b))
        xs, ys = sample_pixels(f_o, mk, n_per_frame=6000, rng=rng_va)
        X_va_l.extend(xs)
        y_va_l.extend(ys)

        im_d = synthesize_dusk(im, rng_va)
        f_d = extract_features_v4(im_d, roi_u8, pcd_cfg, seg_cfg, t_val, lab_ref)
        val_dusk_items.append((f_d, mk, roi_b))
        xs_d, ys_d = sample_pixels(f_d, mk, n_per_frame=3000, rng=rng_va)
        X_va_l.extend(xs_d)
        y_va_l.extend(ys_d)

    X_val = np.concatenate(X_va_l, axis=0)
    y_val = np.concatenate(y_va_l, axis=0)
    print(f"Extracted 34 features: X_train={X_train.shape}, X_val={X_val.shape} in {time.time()-t0:.1f}s", flush=True)

    # 2. Optuna tuning strictly on Val (0.5 * Val Orig mIoU + 0.5 * Val Dusk mIoU)
    print("\n--- Optuna Tuning V4 XGBoost (24 trials, strictly on Val) ---", flush=True)

    def eval_val_bal(model, thr=0.45):
        def score_items(items):
            yt, yp = [], []
            for f, mk, r in items:
                p = predict_prob_map(model, f, r)
                sp = smooth_prob_roi(p, r, 1.5)
                pb = apply_asym_morphology(sp >= thr, r, open_k=9, close_k=13)
                yt.append(mk[r])
                yp.append(pb[r])
            return compute_fast_metrics(yt, yp)["mIoU"]

        m_o = score_items(val_orig_items)
        m_d = score_items(val_dusk_items)
        return 0.5 * (m_o + m_d), m_o, m_d

    def objective(trial: optuna.Trial):
        params = {
            "n_estimators": 900,
            "max_depth": trial.suggest_int("max_depth", 5, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.08, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 8.0, 35.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.68, 0.92),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.2, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.5, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.05, 1.0),
            "tree_method": "hist",
            "eval_metric": "logloss",
            "early_stopping_rounds": 35,
            "n_jobs": -1,
            "random_state": 42,
        }
        m = XGBClassifier(**params)
        m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        bal, m_o, m_d = eval_val_bal(m)
        trial.set_user_attr("val_orig", m_o)
        trial.set_user_attr("val_dusk", m_d)
        trial.set_user_attr("best_iter", int(m.best_iteration))
        return bal

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=24)
    bp = study.best_params
    print(
        f"Best Optuna trial #{study.best_trial.number}: bal_val_mIoU={study.best_value:.4f} "
        f"(orig={study.best_trial.user_attrs['val_orig']:.4f}, dusk={study.best_trial.user_attrs['val_dusk']:.4f})",
        flush=True,
    )
    print(f"Best params: {bp}", flush=True)

    # Retrain final V4 model with best params
    t_fit = time.time()
    final_xgb = XGBClassifier(
        n_estimators=1000,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=40,
        n_jobs=-1,
        random_state=42,
        **bp,
    )
    final_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    train_sec = time.time() - t_fit
    print(f"Final V4 XGBoost trained in {train_sec:.1f}s (best_iter={final_xgb.best_iteration})", flush=True)

    # 3. Tune asymmetric morphology + blur_sigma + thr strictly on Val (orig + dusk)
    print("\n--- Tuning Asymmetric Post-Processing on Val ---", flush=True)
    probs_o = [predict_prob_map(final_xgb, f, r) for f, _, r in val_orig_items]
    probs_d = [predict_prob_map(final_xgb, f, r) for f, _, r in val_dusk_items]

    best_pp_score = -1.0
    best_pp = {"blur_sigma": 1.5, "thr": 0.45, "open_k": 9, "close_k": 13}
    for sigma in (1.0, 1.5, 2.5):
        sm_o = [smooth_prob_roi(p, it[2], sigma) for p, it in zip(probs_o, val_orig_items)]
        sm_d = [smooth_prob_roi(p, it[2], sigma) for p, it in zip(probs_d, val_dusk_items)]
        for thr in (0.36, 0.40, 0.44, 0.48, 0.52):
            for ok in (5, 9, 13):
                for ck in (9, 13, 17):
                    yt_o, yp_o, yt_d, yp_d = [], [], [], []
                    for sp, (_, mk, r) in zip(sm_o, val_orig_items):
                        pb = apply_asym_morphology(sp >= thr, r, ok, ck)
                        yt_o.append(mk[r])
                        yp_o.append(pb[r])
                    for sp, (_, mk, r) in zip(sm_d, val_dusk_items):
                        pb = apply_asym_morphology(sp >= thr, r, ok, ck)
                        yt_d.append(mk[r])
                        yp_d.append(pb[r])
                    sc = 0.5 * (compute_fast_metrics(yt_o, yp_o)["mIoU"] + compute_fast_metrics(yt_d, yp_d)["mIoU"])
                    if sc > best_pp_score:
                        best_pp_score = sc
                        best_pp = {"blur_sigma": sigma, "thr": thr, "open_k": ok, "close_k": ck}
    print(f"Best Val Post-Proc: {best_pp} (bal val mIoU={best_pp_score:.4f})", flush=True)

    # 4. Held-out Evaluation on Dinda's EXACT 26-frame test set
    print("\n=== HELD-OUT TEST EVALUATION (DINDA 26 FRAMES) ===", flush=True)
    yt_all, yp_all = [], []
    bev_abs, bev_sq = [], []
    per_vid = {}
    t_inf0 = time.time()
    for i in test_idx:
        im = d_seg["X"][i]
        mk = d_seg["Y"][i]
        roi_u8 = (mk != 255).astype(np.uint8)
        roi_b = roi_u8 > 0
        vid = meta.iloc[i]["video_id"]
        gt_free = int(meta.iloc[i]["free spaces"])

        f4 = extract_features_v4(im, roi_u8, pcd_cfg, seg_cfg, t_val, lab_ref)
        prob = predict_prob_map(final_xgb, f4, roi_b)
        sp = smooth_prob_roi(prob, roi_b, best_pp["blur_sigma"])
        pred_bin = apply_asym_morphology(sp >= best_pp["thr"], roi_b, best_pp["open_k"], best_pp["close_k"])
        pred = np.where(roi_b, pred_bin, 255).astype(np.uint8)

        pred_free = int(pk.free_spaces(pred, geo[vid])["free"])
        err = pred_free - gt_free
        bev_abs.append(abs(err))
        bev_sq.append(err * err)
        yt_all.append(mk[roi_b])
        yp_all.append(pred[roi_b])

        b = per_vid.setdefault(vid, {"yt": [], "yp": [], "abs": [], "sq": [], "gt_f": [], "pr_f": []})
        b["yt"].append(mk[roi_b])
        b["yp"].append(pred[roi_b])
        b["abs"].append(abs(err))
        b["sq"].append(err * err)
        b["gt_f"].append(gt_free)
        b["pr_f"].append(pred_free)

    infer_ms = (time.time() - t_inf0) * 1000.0 / len(test_idx)
    overall = compute_fast_metrics(yt_all, yp_all)
    pv_summary = {}
    for vid, b in per_vid.items():
        vm = compute_fast_metrics(b["yt"], b["yp"])
        vm["bev_mae"] = float(np.mean(b["abs"]))
        vm["bev_rmse"] = float(np.sqrt(np.mean(b["sq"])))
        vm["gt_free_mean"] = float(np.mean(b["gt_f"]))
        vm["pred_free_mean"] = float(np.mean(b["pr_f"]))
        pv_summary[vid] = vm
        print(
            f"  {vid:28s}: mIoU={vm['mIoU']:.4f} | Floor={vm['IoU_Floor']:.4f} | Motor={vm['IoU_Motor']:.4f} | "
            f"BEV MAE={vm['bev_mae']:.2f} (GT {vm['gt_free_mean']:.1f} vs Pred {vm['pred_free_mean']:.1f})",
            flush=True,
        )

    model_path = OUT_DIR / "v4_tuned_xgb.joblib"
    joblib.dump(
        {
            "model": final_xgb,
            "features": FEATURE_NAMES_V4,
            "cfg": best_pp,
            "best_params": bp,
            "version": "v4_fused_34feat",
        },
        model_path,
        compress=3,
    )
    size_mb = model_path.stat().st_size / (1024 * 1024)

    summary = {
        "model": "V4_Tuned_XGB_Fused34",
        "overall": overall,
        "dusk_mIoU": pv_summary["20261104_evening_keiza"]["mIoU"],
        "bev_mae": float(np.mean(bev_abs)),
        "bev_rmse": float(np.sqrt(np.mean(bev_sq))),
        "train_sec": float(train_sec),
        "infer_ms": float(infer_ms),
        "size_mb": float(size_mb),
        "postproc": best_pp,
        "best_params": bp,
        "per_video": pv_summary,
    }
    (OUT_DIR / "v4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n[V4_Tuned_XGB_Fused34] OVERALL mIoU={overall['mIoU']:.4f} | Floor={overall['IoU_Floor']:.4f} | "
        f"Motor={overall['IoU_Motor']:.4f} | Dusk={summary['dusk_mIoU']:.4f} | "
        f"BEV MAE={summary['bev_mae']:.2f} | RMSE={summary['bev_rmse']:.2f} | "
        f"Size={size_mb:.2f} MB | Infer={infer_ms:.1f} ms/frame",
        flush=True,
    )
    print(f"[+] Saved {model_path}", flush=True)


if __name__ == "__main__":
    main()
