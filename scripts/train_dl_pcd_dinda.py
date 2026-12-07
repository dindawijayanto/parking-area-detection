"""Fine-tune & tune Deep Learning models (LRASPP-MobileNetV3 + SegFormer-B0) on Dinda's PCD
preprocessed images (Gray-World + Lab histogram matching + Median + V-Closing) using a strict
zero-leakage split (53 train / 13 val / 26 held-out test).

Usage:
    python scripts/train_dl_pcd_dinda.py
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.segmentation as tv_seg
from transformers import SegformerConfig, SegformerForSemanticSegmentation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "pcd"))
sys.path.insert(0, str(ROOT / "src" / "ml"))

import parking as pk
import pipeline as P

DL_DIR = ROOT / "results" / "dl_kaggle"
OUT_DIR = ROOT / "results" / "dl_pcd_dinda"

IMG_W, IMG_H = 384, 224
EVAL_W, EVAL_H = 512, 288
SEG_W, SEG_H = 960, 540
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_pcd_dataset() -> tuple[dict[str, list[dict]], dict]:
    best = P.load_best()
    assert best is not None, "Missing results/pcd_eval/best_config.json"
    pcd_cfg = best["pcd"]
    lab_ref = P.lab_reference(bool(pcd_cfg.get("gray_world")), pcd_cfg.get("p", 6))

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for fname in P.labeled_frames():
        vid = P.video_of(fname)
        sp = P.split_of(fname)
        img = P.load_frame(P.FRAMES_DIR / fname)
        gt = P.load_mask(fname)
        roi = P.roi_of(vid, img)
        _, hsv = P.run_pcd(img, roi, pcd_cfg, lab_ref)
        pcd_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        splits[sp].append({
            "fname": fname,
            "vid": vid,
            "img": pcd_bgr,
            "gt": gt,
            "roi": roi,
        })
    return splits, pcd_cfg


def to_tensor(bgr: np.ndarray, w: int, h: int) -> torch.Tensor:
    im = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    rgb = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(rgb.transpose(2, 0, 1)).float()


def forward_logits(model: nn.Module, x: torch.Tensor, is_hf: bool) -> torch.Tensor:
    return model(pixel_values=x).logits if is_hf else model(x)["out"]


def dice_ce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits, target, ignore_index=255)
    valid = target != 255
    if not valid.any():
        return ce
    prob_m = F.softmax(logits, dim=1)[:, 1][valid]
    tgt_m = (target[valid] == 1).float()
    inter = (prob_m * tgt_m).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (prob_m.sum() + tgt_m.sum() + 1.0)
    return ce + 0.5 * dice


def predict_prob_map(model: nn.Module, bgr: np.ndarray, is_hf: bool, tta: bool = True) -> np.ndarray:
    x = to_tensor(bgr, EVAL_W, EVAL_H).unsqueeze(0)
    with torch.no_grad():
        out = forward_logits(model, x, is_hf)
        up = F.interpolate(out, size=(SEG_H, SEG_W), mode="bilinear", align_corners=False)
        p = F.softmax(up, dim=1)[0, 1]
        if tta:
            xf = torch.flip(x, dims=[3])
            outf = forward_logits(model, xf, is_hf)
            upf = F.interpolate(outf, size=(SEG_H, SEG_W), mode="bilinear", align_corners=False)
            p = 0.5 * (p + torch.flip(F.softmax(upf, dim=1)[0, 1], dims=[1]))
    return p.numpy()


def compute_miou(probs: list[np.ndarray], items: list[dict], thr: float) -> dict:
    tp = fp = fn = tn = 0
    for p, it in zip(probs, items):
        gt = it["gt"]
        valid = gt != 255
        pred = (p >= thr) & valid
        g1 = (gt == 1) & valid
        g0 = (gt == 0) & valid
        tp += int((pred & g1).sum())
        fp += int((pred & g0).sum())
        fn += int((~pred & g1).sum())
        tn += int((~pred & g0).sum())
    iou_m = tp / max(tp + fp + fn, 1)
    iou_f = tn / max(tn + fp + fn, 1)
    return {
        "mIoU": 0.5 * (iou_m + iou_f),
        "IoU_Floor": iou_f,
        "IoU_Motor": iou_m,
    }


def eval_split_full(probs: list[np.ndarray], items: list[dict], thr: float, infer_ms: float) -> dict:
    overall = compute_miou(probs, items, thr)
    by_vid: dict[str, list[tuple[np.ndarray, dict]]] = {}
    for p, it in zip(probs, items):
        by_vid.setdefault(it["vid"], []).append((p, it))

    per_vid = {}
    bev_errs = []
    dusk_errs = []
    for vid, pairs in sorted(by_vid.items()):
        v_probs = [x[0] for x in pairs]
        v_items = [x[1] for x in pairs]
        m = compute_miou(v_probs, v_items, thr)
        g = pk.prepare_video(pk.load_roi(P.ROI_DIR / f"{vid}.json"))
        v_errs = []
        for p, it in pairs:
            gt = it["gt"]
            pred_mask = np.where(gt != 255, (p >= thr).astype(np.uint8), 255).astype(np.uint8)
            gt_free = int(pk.count_free_spaces(gt, g))
            pr_free = int(pk.count_free_spaces(pred_mask, g))
            err = abs(pr_free - gt_free)
            v_errs.append(err)
            bev_errs.append(err)
            if "evening" in vid:
                dusk_errs.append(err)
        per_vid[vid] = {
            **{k: round(v, 4) for k, v in m.items()},
            "BEV_MAE": round(float(np.mean(v_errs)), 2),
        }

    return {
        "mIoU": round(overall["mIoU"], 4),
        "IoU_Floor": round(overall["IoU_Floor"], 4),
        "IoU_Motor": round(overall["IoU_Motor"], 4),
        "Afternoon_mIoU": per_vid.get("20261104_afternoon_dinda", {}).get("mIoU"),
        "Dusk_mIoU": per_vid.get("20261104_evening_keiza", {}).get("mIoU"),
        "Morning_mIoU": per_vid.get("20261112_morning_keiza", {}).get("mIoU"),
        "BEV_MAE": round(float(np.mean(bev_errs)), 2) if bev_errs else None,
        "Dusk_BEV_MAE": round(float(np.mean(dusk_errs)), 2) if dusk_errs else None,
        "Infer_ms": round(infer_ms, 1),
        "thr": round(thr, 2),
        "per_video": per_vid,
    }


def finetune_model(
    name: str,
    model: nn.Module,
    is_hf: bool,
    splits: dict[str, list[dict]],
    epochs: int,
    lr: float,
    save_path: Path,
) -> tuple[dict, list[np.ndarray], list[np.ndarray]]:
    t0 = time.perf_counter()
    train_items = splits["train"]
    val_items = splits["val"]
    test_items = splits["test"]

    # Precompute resized train tensors & masks
    train_data = []
    for it in train_items:
        x = to_tensor(it["img"], IMG_W, IMG_H)
        y = cv2.resize(it["gt"], (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
        train_data.append((x, torch.from_numpy(y).long()))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_miou = -1.0
    best_state = None
    best_thr = 0.50

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_data)))
        random.shuffle(order)
        ep_loss = 0.0
        n_batches = 0
        for b0 in range(0, len(order), 8):
            idxs = order[b0 : b0 + 8]
            if len(idxs) < 2:
                continue
            xs, ys = [], []
            for idx in idxs:
                x, y = train_data[idx]
                if random.random() < 0.5:
                    x = torch.flip(x, dims=[2])
                    y = torch.flip(y, dims=[1])
                xs.append(x)
                ys.append(y)
            xb = torch.stack(xs)
            yb = torch.stack(ys)
            opt.zero_grad(set_to_none=True)
            logits = forward_logits(model, xb, is_hf)
            logits = F.interpolate(logits, size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)
            loss = dice_ce_loss(logits, yb)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        if ep in (3, 6, epochs):
            model.eval()
            val_probs = [predict_prob_map(model, it["img"], is_hf, tta=False) for it in val_items]
            for thr_c in (0.42, 0.46, 0.50, 0.54, 0.58):
                sc = compute_miou(val_probs, val_items, thr_c)["mIoU"]
                if sc > best_val_miou:
                    best_val_miou = sc
                    best_thr = thr_c
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [{name}] ep {ep:02d}/{epochs} loss={ep_loss/max(n_batches,1):.4f} "
                f"best_val_mIoU={best_val_miou:.4f} (thr={best_thr:.2f})",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Final threshold tune on val with TTA
    val_probs_tta = [predict_prob_map(model, it["img"], is_hf, tta=True) for it in val_items]
    best_thr_tta = best_thr
    best_val_tta = -1.0
    for thr_c in np.arange(0.38, 0.65, 0.02):
        sc = compute_miou(val_probs_tta, val_items, float(thr_c))["mIoU"]
        if sc > best_val_tta:
            best_val_tta = sc
            best_thr_tta = float(thr_c)

    # Evaluate on 26 held-out test frames
    t_inf = time.perf_counter()
    test_probs_tta = [predict_prob_map(model, it["img"], is_hf, tta=True) for it in test_items]
    infer_ms = (time.perf_counter() - t_inf) * 1000.0 / len(test_items)

    metrics = eval_split_full(test_probs_tta, test_items, best_thr_tta, infer_ms)
    metrics["Model"] = name
    metrics["Val_mIoU"] = round(best_val_tta, 4)
    metrics["Train_s"] = round(time.perf_counter() - t0, 1)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "thr": best_thr_tta,
            "img_size": (IMG_W, IMG_H),
            "val_miou": best_val_tta,
            "pcd_dinda": True,
        },
        save_path,
    )
    metrics["Size_MB"] = round(save_path.stat().st_size / (1024 * 1024), 2)
    print(f"  => {name} TEST mIoU={metrics['mIoU']} Dusk={metrics['Dusk_mIoU']} BEV_MAE={metrics['BEV_MAE']}", flush=True)
    return metrics, val_probs_tta, test_probs_tta


def main() -> None:
    seed_everything(42)
    torch.set_num_threads(max(4, torch.get_num_threads()))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Preprocessing 92 frames with Dinda PCD (Gray-World + Lab HistMatch + Median + Close)...", flush=True)
    splits, pcd_cfg = load_pcd_dataset()
    print({k: len(v) for k, v in splits.items()}, flush=True)

    # 1. LRASPP-MobileNetV3 + PCD Dinda
    lra = tv_seg.lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)
    lra.classifier.low_classifier = nn.Conv2d(40, 2, kernel_size=1)
    lra.classifier.high_classifier = nn.Conv2d(128, 2, kernel_size=1)
    lra.load_state_dict(torch.load(DL_DIR / "lraspp_mobilenetv3_best.pth", map_location="cpu")["state_dict"])
    m_lra, val_lra, test_lra = finetune_model(
        "DL+PCD Dinda: LRASPP-MobileNetV3",
        lra,
        is_hf=False,
        splits=splits,
        epochs=10,
        lr=3e-4,
        save_path=OUT_DIR / "lraspp_pcd_dinda_best.pth",
    )

    # 2. SegFormer-B0 + PCD Dinda
    sf_cfg = SegformerConfig.from_json_file(str(DL_DIR / "mit_b0_config.json"))
    sf = SegformerForSemanticSegmentation(sf_cfg)
    sf.load_state_dict(torch.load(DL_DIR / "segformer_b0_best.pth", map_location="cpu")["state_dict"])
    m_sf, val_sf, test_sf = finetune_model(
        "DL+PCD Dinda: SegFormer-B0",
        sf,
        is_hf=True,
        splits=splits,
        epochs=8,
        lr=2e-4,
        save_path=OUT_DIR / "segformer_pcd_dinda_best.pth",
    )

    # 3. Tune Ensemble weight & threshold on VAL only
    best_w, best_thr, best_val_ens = 0.55, 0.50, -1.0
    for w_sf in (0.45, 0.55, 0.65):
        v_ens = [(1.0 - w_sf) * pl + w_sf * ps for pl, ps in zip(val_lra, val_sf)]
        for thr_c in np.arange(0.40, 0.62, 0.02):
            sc = compute_miou(v_ens, splits["val"], float(thr_c))["mIoU"]
            if sc > best_val_ens:
                best_val_ens = sc
                best_w = w_sf
                best_thr = float(thr_c)

    t_ens = [(1.0 - best_w) * pl + best_w * ps for pl, ps in zip(test_lra, test_sf)]
    m_ens = eval_split_full(t_ens, splits["test"], best_thr, m_lra["Infer_ms"] + m_sf["Infer_ms"])
    m_ens["Model"] = "DL+PCD Dinda: Ensemble (SegFormer + LRASPP)"
    m_ens["Val_mIoU"] = round(best_val_ens, 4)
    m_ens["w_segformer"] = best_w
    m_ens["Size_MB"] = round(m_lra["Size_MB"] + m_sf["Size_MB"], 2)
    print(f"  => {m_ens['Model']} TEST mIoU={m_ens['mIoU']} Dusk={m_ens['Dusk_mIoU']} BEV_MAE={m_ens['BEV_MAE']}", flush=True)

    summary = {
        "pcd_config": pcd_cfg,
        "models": [m_ens, m_sf, m_lra],
    }
    (OUT_DIR / "dl_pcd_dinda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved results/dl_pcd_dinda/dl_pcd_dinda_summary.json", flush=True)


if __name__ == "__main__":
    main()
