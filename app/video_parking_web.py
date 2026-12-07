"""Standalone web server for video-based motorcycle & free parking area detection.

Run from workspace root:
    python app/video_parking_web.py --port 8768
"""

from __future__ import annotations

import argparse
import ast
import base64
from collections import OrderedDict
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
from threading import Lock
import time
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

import cv2
import joblib
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "pcd"))
sys.path.insert(0, str(ROOT / "src" / "ml"))

import parking as pk
import pipeline as P
from app import stage2_hybrid as S2
from train_rf_vs_xgb import apply_morphology, predict_prob_map
from train_rf_vs_xgb_v2 import compute_fast_metrics, extract_pcd_features_v2, smooth_prob_roi
from train_v4_tuned_fullframe import apply_asym_morphology, extract_features_v4

STATIC_DIR = Path(__file__).with_name("video_parking_ui")
RAW_DIR = ROOT / "data" / "raw"
FRAMES_DIR = RAW_DIR / "frames"
ORIG_FULL_DIR = RAW_DIR / "orig_full"
MASKING_DS_DIR = ROOT / "masking-parkir" / "public" / "dataset"
PKL_PCD = ROOT / "data" / "processed" / "dataset_pcd.pkl"
DINDA_MODELS_DIR = ROOT / "results" / "dinda_vs_ours"
V4_MODEL_PATH = ROOT / "results" / "v4_tuned_fullframe" / "v4_tuned_xgb.joblib"
DL_MODELS_DIR = ROOT / "results" / "dl_kaggle"
DL_PCD_MODELS_DIR = ROOT / "results" / "dl_pcd_dinda"
_DEFAULT_YOLO_ONNX = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "MaskingParkir" / "models" / "yolo11n-seg.onnx"
_REPO_YOLO_ONNX = ROOT / "models" / "yolo11n-seg.onnx"
YOLO_ONNX_PATH = (
    Path(os.environ["PARKIR_YOLO_ONNX"])
    if os.environ.get("PARKIR_YOLO_ONNX")
    else (_REPO_YOLO_ONNX if _REPO_YOLO_ONNX.exists() else _DEFAULT_YOLO_ONNX)
)

DL_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DL_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SEG_W, SEG_H = 960, 540
FLOOR, MOTOR, IGNORE = 0, 1, 255
VIDEO_STEP_SEC = 2.0

MP4_PRESETS = [
    {
        "id": "mp4:05-11-afternoon",
        "title": "Video MP4 Asli — 05 Nov Siang (4K 60fps)",
        "file": RAW_DIR / "raw_05-11-2026_afternoon_top_Dinda.mp4",
        "roi_id": "20261105_afternoon_dinda",
        "badge": "MP4 ASLI",
        "weather": "Cerah",
        "time_label": "Siang",
    },
    {
        "id": "mp4:09-11-morning",
        "title": "Video MP4 Asli — 09 Nov Pagi (4K 56fps)",
        "file": RAW_DIR / "raw_09-11-2026_morning_top_Dinda.mp4",
        "roi_id": "20261109_morning_dinda",
        "badge": "MP4 ASLI",
        "weather": "Cerah",
        "time_label": "Pagi",
    },
]

MODELS_INFO = [
    {
        "id": "dl_pcd_dinda",
        "group": "Deep Learning + PCD Dinda (512+TTA)",
        "inputTag": "PCD Dinda",
        "name": "DL + PCD Dinda: SegFormer-B0 + LRASPP (Ensemble)",
        "desc": "mIoU 0.8504 · Siang 0.8702 · Pagi 0.8463 · Senja 0.8187 · BEV MAE 3.08 · Input PCD Dinda",
    },
    {
        "id": "dl_pcd_segformer",
        "group": "Deep Learning + PCD Dinda (512+TTA)",
        "inputTag": "PCD Dinda",
        "name": "DL + PCD Dinda: SegFormer-B0",
        "desc": "mIoU 0.8438 · Siang 0.8586 · Pagi 0.8435 · Senja 0.8154 · BEV MAE 3.31 · 14.2 MB",
    },
    {
        "id": "dl_pcd_lraspp",
        "group": "Deep Learning + PCD Dinda (512+TTA)",
        "inputTag": "PCD Dinda",
        "name": "DL + PCD Dinda: LRASPP-MobileNetV3",
        "desc": "mIoU 0.8359 · Siang 0.8661 · Pagi 0.8198 · Senja 0.8042 · BEV MAE 3.00 · 12.5 MB",
    },
    {
        "id": "dl_ensemble",
        "group": "Deep Learning — RAW RGB (Tanpa PCD)",
        "inputTag": "RAW RGB",
        "name": "DL Ensemble RAW: SegFormer-B0 + LRASPP (Pareto)",
        "desc": "mIoU 0.8582 · Siang 0.8736 · Pagi 0.8467 · Senja 0.8451 · BEV MAE 2.62 · 414 ms CPU",
    },
    {
        "id": "dl_segformer",
        "group": "Deep Learning — RAW RGB (Tanpa PCD)",
        "inputTag": "RAW RGB",
        "name": "DL RAW: SegFormer-B0 (Vision Transformer)",
        "desc": "mIoU 0.8598 · Siang 0.8647 · Pagi 0.8539 · Senja 0.8571 · BEV MAE 3.42 · 14.9 MB",
    },
    {
        "id": "dl_lraspp",
        "group": "Deep Learning — RAW RGB (Tanpa PCD)",
        "inputTag": "RAW RGB",
        "name": "DL RAW: LRASPP-MobileNetV3 (Ringan)",
        "desc": "mIoU 0.8423 · Siang 0.8767 · Pagi 0.8248 · Senja 0.8052 · BEV MAE 2.15 · 122 ms CPU",
    },
    {
        "id": "dl_deeplab",
        "group": "Deep Learning — RAW RGB (Tanpa PCD)",
        "inputTag": "RAW RGB",
        "name": "DL RAW: DeepLabV3-ResNet50 (ASPP)",
        "desc": "mIoU 0.8361 · Siang 0.8637 · Pagi 0.8038 · Senja 0.8356 · BEV MAE 3.19 · 158.9 MB",
    },
    {
        "id": "xgb_v4",
        "group": "ML Klasik & Baseline PCD (Input PCD Dinda)",
        "inputTag": "RAW + PCD",
        "name": "XGBoost V4 Tuned (ML Klasik 34 Fitur Fused)",
        "desc": "mIoU 0.8007 · Siang 0.8116 · Pagi 0.8252 · Senja 0.7398 · BEV MAE 7.35 · 0.41 MB",
    },
    {
        "id": "xgb",
        "group": "ML Klasik & Baseline PCD (Input PCD Dinda)",
        "inputTag": "PCD Dinda",
        "name": "XGBoost V1 (ML Klasik 26 Fitur PCD)",
        "desc": "mIoU 0.7906 · Siang 0.8154 · Pagi 0.8179 · Senja 0.7027 · BEV MAE 4.35 · 1.0 MB",
    },
    {
        "id": "rf",
        "group": "ML Klasik & Baseline PCD (Input PCD Dinda)",
        "inputTag": "PCD Dinda",
        "name": "Random Forest V1 (ML Klasik 26 Fitur PCD)",
        "desc": "mIoU 0.7820 · Siang 0.8070 · Pagi 0.8207 · Senja 0.6779 · BEV MAE 3.65 · 225 MB",
    },
    {
        "id": "pcd",
        "group": "ML Klasik & Baseline PCD (Input PCD Dinda)",
        "inputTag": "PCD Klasik",
        "name": "PCD Murni Dinda (Baseline Tanpa ML)",
        "desc": "mIoU 0.7458 · Siang 0.7446 · Pagi 0.7116 · Senja 0.8008 · BEV MAE 3.46 · 21 ms CPU",
    },
]

TIME_ID = {"morning": "Pagi", "afternoon": "Siang", "evening": "Senja", "afternoonrain": "Sore Hujan"}
WEATHER_ID = {"sunny": "Cerah", "cloudy": "Mendung", "rain": "Hujan", "dusk": "Senja", "unknown": "Umum"}

INFER_LOCK = Lock()
UPLOAD_LOCK = Lock()
CACHE_LOCK = Lock()
TEMPORAL_LOCK = Lock()
UPLOADED_SOURCES: dict[str, dict] = {}
MASK_CACHE: OrderedDict[tuple, dict] = OrderedDict()
STAGE1_CACHE: OrderedDict[tuple, dict] = OrderedDict()
TEMPORAL_MEM_CACHE: OrderedDict[tuple, dict] = OrderedDict()
MP4_FRAME_CACHE: dict[str, list[dict]] = {}
MAX_CACHE_ITEMS = 120
MAX_STAGE1_ITEMS = 160
MAX_TEMPORAL_SESSIONS = 24


class StandaloneYoloSeg:
    """Self-contained YOLOv11n-seg ONNX inference on CPU (no external server needed)."""

    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.session = None
        self.lock = Lock()

    def _ensure_loaded(self):
        if self.session is not None:
            return
        if not self.model_path.exists():
            raise RuntimeError(f"Model YOLOv11 ONNX tidak ditemukan di {self.model_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(6, os.cpu_count() or 1)
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.in_h, self.in_w = int(inp.shape[2]), int(inp.shape[3])
        names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])
        self.motor_cls = next(i for i, n in names.items() if n == "motorcycle")
        self.cls_end = 4 + len(names)

    def _keep_boxes(self, boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.50):
        area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        order = np.argsort(-scores, kind="stable")
        kept = []
        while order.size:
            best, rem = order[0], order[1:]
            kept.append(int(best))
            inter = np.maximum(
                0.0,
                np.minimum(boxes[best, 2:], boxes[rem, 2:]) - np.maximum(boxes[best, :2], boxes[rem, :2]),
            ).prod(axis=1)
            union = area[best] + area[rem] - inter
            order = rem[inter <= iou_thr * union]
        return kept

    def _segment_crop(self, rgb: np.ndarray, conf_thr: float = 0.18):
        h, w = rgb.shape[:2]
        scale = min(self.in_w / w, self.in_h / h)
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (self.in_w - sw) // 2, (self.in_h - sh) // 2
        resized = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        canvas[top : top + sh, left : left + sw] = resized
        tensor = (canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
        with self.lock:
            raw, proto_tensor = self.session.run(None, {self.input_name: tensor})

        det = raw[0].T
        classes = det[:, 4 : self.cls_end]
        scores = classes[:, self.motor_cls]
        cand = (scores >= conf_thr) & (classes.argmax(axis=1) == self.motor_cls)
        if not cand.any():
            return np.zeros((h, w), dtype=bool), np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        det = det[cand]
        sc = scores[cand]
        centers, half = det[:, :2], det[:, 2:4] / 2.0
        boxes = np.column_stack((centers - half, centers + half))
        protos = proto_tensor[0]
        _, mh, mw = protos.shape
        rx, ry = mw / self.in_w, mh / self.in_h
        xs = (np.arange(mw) + 0.5) / rx
        ys = (np.arange(mh) + 0.5) / ry
        motor_small = np.zeros((mh, mw), dtype=bool)

        kept = self._keep_boxes(boxes, sc)
        out_boxes = []
        out_scores = []
        for idx in kept:
            x1, y1, x2, y2 = boxes[idx]
            inside = ((xs >= x1) & (xs < x2))[None, :] & ((ys >= y1) & (ys < y2))[:, None]
            logits = np.einsum("c,chw->hw", det[idx, self.cls_end :], protos)
            motor_small |= inside & (logits > 0)
            # Map box back to crop coordinates
            bx1 = np.clip((x1 - left) / scale, 0, w)
            by1 = np.clip((y1 - top) / scale, 0, h)
            bx2 = np.clip((x2 - left) / scale, 0, w)
            by2 = np.clip((y2 - top) / scale, 0, h)
            out_boxes.append([bx1, by1, bx2, by2])
            out_scores.append(float(sc[idx]))

        unpad = (left * rx, top * ry, (left + sw) * rx, (top + sh) * ry)
        pil_m = Image.fromarray(motor_small.astype(np.uint8) * 255).resize(
            (w, h), Image.Resampling.BILINEAR, box=unpad
        )
        return (
            np.asarray(pil_m) >= 128,
            np.asarray(out_boxes, dtype=np.float32),
            np.asarray(out_scores, dtype=np.float32),
        )

    def predict(self, img_bgr: np.ndarray, roi_u8: np.ndarray | None = None):
        """Run full-frame + overlapping 2x2 tiles for dense motorcycle detection."""
        self._ensure_loaded()
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        mask, all_boxes, all_scores = self._segment_crop(rgb, conf_thr=0.18)

        # 2x2 overlapping tiles to catch small tightly parked motorcycles
        tw, th = round(w * 0.62), round(h * 0.62)
        box_list = [all_boxes] if len(all_boxes) else []
        score_list = [all_scores] if len(all_scores) else []
        for ty in (0, h - th):
            for tx in (0, w - tw):
                tm, tb, ts = self._segment_crop(rgb[ty : ty + th, tx : tx + tw], conf_thr=0.20)
                mask[ty : ty + th, tx : tx + tw] |= tm
                if len(tb):
                    tb[:, [0, 2]] += tx
                    tb[:, [1, 3]] += ty
                    box_list.append(tb)
                    score_list.append(ts)

        if box_list:
            cat_b = np.vstack(box_list)
            cat_s = np.concatenate(score_list)
            keep = self._keep_boxes(cat_b, cat_s, iou_thr=0.45)
            final_boxes = cat_b[keep]
            final_scores = cat_s[keep]
        else:
            final_boxes = np.empty((0, 4), dtype=np.float32)
            final_scores = np.empty((0,), dtype=np.float32)

        # Count boxes whose center lies inside ROI (if ROI given)
        if roi_u8 is not None and len(final_boxes):
            cx = np.clip(np.round((final_boxes[:, 0] + final_boxes[:, 2]) * 0.5).astype(int), 0, w - 1)
            cy = np.clip(np.round((final_boxes[:, 1] + final_boxes[:, 3]) * 0.5).astype(int), 0, h - 1)
            in_roi = roi_u8[cy, cx] > 0
            final_boxes = final_boxes[in_roi]
            final_scores = final_scores[in_roi]
        return mask, final_boxes, final_scores


YOLO_ENGINE = StandaloneYoloSeg(YOLO_ONNX_PATH)


@lru_cache(maxsize=1)
def load_pcd_resources():
    best = P.load_best()
    assert best is not None, "Missing results/pcd_eval/best_config.json"
    cfg = best["pcd"]
    seg = {
        **best["seg"],
        "adaptive": best["seg"]["adaptive"] and tuple(best["seg"]["adaptive"]),
        "edge": best["seg"]["edge"] and tuple(best["seg"]["edge"]),
    }
    t_val = best["t"]
    lab_ref = None
    if PKL_PCD.exists():
        with open(PKL_PCD, "rb") as f:
            d = pickle.load(f)
        lab_ref = d.get("lab_reference_cdf")
    if lab_ref is None:
        lab_ref = P.lab_reference(bool(cfg.get("gray_world")), cfg.get("p", 6))
    return cfg, seg, t_val, lab_ref


@lru_cache(maxsize=6)
def load_ml_bundle(model_id: str):
    if model_id == "xgb_v4":
        path = V4_MODEL_PATH
    elif model_id == "xgb":
        path = DINDA_MODELS_DIR / "v1_dinda_xgb.joblib"
    elif model_id == "rf":
        path = DINDA_MODELS_DIR / "v1_dinda_rf.joblib"
    else:
        raise ValueError(f"Unknown ML model: {model_id}")
    bundle = joblib.load(path)
    bundle["model"].set_params(n_jobs=4)
    return bundle


@lru_cache(maxsize=6)
def load_dl_model(dl_key: str):
    """Lazy-load offline PyTorch semantic segmentation model (RAW Kaggle or PCD-Dinda tuned)."""
    import torch
    import torch.nn as nn
    import torchvision.models.segmentation as tv_seg

    if dl_key in ("dl_lraspp", "dl_pcd_lraspp"):
        ckpt_path = (
            DL_PCD_MODELS_DIR / "lraspp_pcd_dinda_best.pth"
            if dl_key == "dl_pcd_lraspp"
            else DL_MODELS_DIR / "lraspp_mobilenetv3_best.pth"
        )
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model = tv_seg.lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)
        model.classifier.low_classifier = nn.Conv2d(40, 2, kernel_size=1)
        model.classifier.high_classifier = nn.Conv2d(128, 2, kernel_size=1)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return {"model": model, "is_hf": False, "thr": float(ckpt["thr"]), "img_size": tuple(ckpt["img_size"])}

    if dl_key in ("dl_segformer", "dl_pcd_segformer"):
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        ckpt_path = (
            DL_PCD_MODELS_DIR / "segformer_pcd_dinda_best.pth"
            if dl_key == "dl_pcd_segformer"
            else DL_MODELS_DIR / "segformer_b0_best.pth"
        )
        ckpt = torch.load(ckpt_path, map_location="cpu")
        cfg = SegformerConfig.from_json_file(str(DL_MODELS_DIR / "mit_b0_config.json"))
        model = SegformerForSemanticSegmentation(cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return {"model": model, "is_hf": True, "thr": float(ckpt["thr"]), "img_size": tuple(ckpt["img_size"])}

    if dl_key == "dl_deeplab":
        ckpt = torch.load(DL_MODELS_DIR / "deeplabv3_resnet50_best.pth", map_location="cpu")
        model = tv_seg.deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=False)
        model.classifier[4] = nn.Conv2d(256, 2, kernel_size=1)
        model.aux_classifier = None
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return {"model": model, "is_hf": False, "thr": float(ckpt["thr"]), "img_size": tuple(ckpt["img_size"])}

    raise ValueError(f"Unknown DL model: {dl_key}")


def predict_dl_prob_map(dl_key: str, img_bgr: np.ndarray, tta_flip: bool = True) -> tuple[np.ndarray, float]:
    import torch
    import torch.nn.functional as F

    entry = load_dl_model(dl_key)
    model, is_hf = entry["model"], entry["is_hf"]
    w, h = entry["img_size"]
    # Upgrade inference resolution for lightweight DL models (384x224 -> 512x288) so narrow 1-motor gaps stay sharp
    if dl_key in ("dl_lraspp", "dl_segformer", "dl_pcd_lraspp", "dl_pcd_segformer") and (w, h) == (384, 224):
        w, h = 512, 288
    im_r = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)
    rgb = (cv2.cvtColor(im_r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - DL_MEAN) / DL_STD
    x = torch.from_numpy(rgb.transpose(2, 0, 1)[None]).float()
    with torch.no_grad():
        out = model(pixel_values=x).logits if is_hf else model(x)["out"]
        out_up = F.interpolate(out, size=(SEG_H, SEG_W), mode="bilinear", align_corners=False)
        p = F.softmax(out_up, dim=1)[0, 1]
        if tta_flip:
            xf = torch.flip(x, dims=[3])
            outf = model(pixel_values=xf).logits if is_hf else model(xf)["out"]
            outf_up = F.interpolate(outf, size=(SEG_H, SEG_W), mode="bilinear", align_corners=False)
            p = 0.5 * (p + torch.flip(F.softmax(outf_up, dim=1)[0, 1], dims=[1]))
    return p.numpy(), entry["thr"]


def exclude_vegetation_mask(img_bgr: np.ndarray, roi_u8: np.ndarray) -> np.ndarray:
    """Exclude green foliage/grass AND adjacent brown garden soil/planter islands inside unmasked MP4/upload ROIs."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = ((h_ch >= 26) & (h_ch <= 94) & (s_ch >= 40) & (v_ch >= 28) & (roi_u8 > 0)).astype(np.uint8)
    # Remove tiny noise, keep genuine bushes/trees/grass islands (>180px), then pad concrete planter rim + soil
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_g, lbl_g, stats_g, _ = cv2.connectedComponentsWithStats(green)
    keep = np.zeros_like(green)
    for c in range(1, n_g):
        if stats_g[c, cv2.CC_STAT_AREA] >= 180:
            keep[lbl_g == c] = 1
    if keep.any():
        keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        # Capture adjacent brown garden soil / tree bark / mulch within 26px of foliage islands
        near_veg = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (53, 53))) > 0
        soil = (
            (h_ch >= 6) & (h_ch <= 25) & (s_ch >= 35) & (s_ch <= 165) & (v_ch >= 18) & (v_ch <= 135)
            & near_veg & (roi_u8 > 0)
        ).astype(np.uint8)
        soil = cv2.morphologyEx(soil, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        keep = np.clip(keep | soil, 0, 1).astype(np.uint8)
        keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return (roi_u8 & (1 - keep)).astype(np.uint8)


@lru_cache(maxsize=32)
def get_geo(roi_id: str):
    roi_path = P.ROI_DIR / f"{roi_id}.json"
    if not roi_path.exists():
        return None
    return pk.prepare_video(pk.load_roi(roi_path))


@lru_cache(maxsize=32)
def get_static_roi_ignore_mask(roi_id: str) -> np.ndarray | None:
    """Intersection of IGNORE pixels across labeled frames of a fixed camera ROI (planters, trees, walls)."""
    if not roi_id or roi_id == "full":
        return None
    frames = [f for f in P.labeled_frames() if P.video_of(f) == roi_id]
    if not frames:
        return None
    inter_ig = None
    for f in frames:
        ig = P.load_mask(f) == IGNORE
        inter_ig = ig if inter_ig is None else (inter_ig & ig)
    return inter_ig


@lru_cache(maxsize=1)
def get_video_info_map():
    csv_path = ROOT / "data" / "annotations" / "videos.csv"
    out = {}
    if csv_path.exists():
        import csv
        with csv_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                out[row["video_id"]] = row
    return out


def list_all_rois():
    return sorted(p.stem for p in P.ROI_DIR.glob("*.json"))


def build_catalog():
    sources = []

    # 1. Real MP4 videos in data/raw/
    for preset in MP4_PRESETS:
        if preset["file"].exists():
            cap = cv2.VideoCapture(str(preset["file"]))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            dur = total / max(fps, 1.0)
            n_samples = max(1, int(dur // VIDEO_STEP_SEC) + 1)
            sources.append({
                "id": preset["id"],
                "kind": "mp4",
                "title": f"{preset['title']} (per {int(VIDEO_STEP_SEC)} dtk)",
                "roiId": preset["roi_id"],
                "badge": preset["badge"],
                "weather": preset["weather"],
                "timeLabel": preset["time_label"],
                "frameCount": n_samples,
                "durationSec": round(dur, 1),
                "hasGt": False,
            })

    # 2. All 12 aligned recordings from data/raw/frames/ (test videos first)
    vid_info = get_video_info_map()
    by_vid: dict[str, list[str]] = {}
    for fname in P.labeled_frames():
        vid = P.video_of(fname)
        by_vid.setdefault(vid, []).append(fname)

    split_rank = {"test": 0, "val": 1, "train": 2}
    ordered_vids = sorted(
        by_vid.keys(),
        key=lambda v: (split_rank.get(P.split_of(by_vid[v][0]), 9), v),
    )
    for vid in ordered_vids:
        flist = by_vid[vid]
        sp = P.split_of(flist[0])
        info = vid_info.get(vid, {})
        parts = vid.split("_")
        date_str = parts[0]
        date_fmt = f"{date_str[6:8]}/{date_str[4:6]}/{date_str[0:4]}" if len(date_str) == 8 else date_str
        t_lbl = TIME_ID.get(info.get("time", parts[1] if len(parts) > 1 else ""), parts[1] if len(parts) > 1 else "")
        w_lbl = WEATHER_ID.get(info.get("weather", "unknown"), "Umum")
        who = parts[2].capitalize() if len(parts) > 2 else ""
        sources.append({
            "id": f"rec:{vid}",
            "kind": "recording",
            "title": f"{date_fmt} · {t_lbl} ({w_lbl}) — {who}",
            "roiId": vid,
            "badge": sp.upper(),
            "weather": w_lbl,
            "timeLabel": t_lbl,
            "frameCount": len(flist),
            "durationSec": (len(flist) - 1) * 15,
            "hasGt": True,
        })

    # 3. User-uploaded videos / images
    with UPLOAD_LOCK:
        for uid, udata in UPLOADED_SOURCES.items():
            sources.append({
                "id": uid,
                "kind": "upload",
                "title": f"Upload — {udata['filename']}",
                "roiId": udata["roi_id"],
                "badge": "UPLOAD",
                "weather": "Custom",
                "timeLabel": "Custom",
                "frameCount": len(udata["frames"]),
                "durationSec": udata["duration_sec"],
                "hasGt": False,
            })

    return {
        "sources": sources,
        "models": MODELS_INFO,
        "rois": list_all_rois(),
        "yoloAvailable": YOLO_ONNX_PATH.exists(),
    }


def extract_mp4_frames(preset_id: str) -> list[dict]:
    if preset_id in MP4_FRAME_CACHE:
        return MP4_FRAME_CACHE[preset_id]
    preset = next(p for p in MP4_PRESETS if p["id"] == preset_id)
    cap = cv2.VideoCapture(str(preset["file"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = total / max(fps, 1.0)
    secs = np.arange(0.0, dur + 1e-6, VIDEO_STEP_SEC)
    indices = np.clip(np.round(secs * fps).astype(int), 0, max(total - 1, 0))
    # Deduplicate frame indices while preserving order
    seen = set()
    uniq_pairs = []
    for s_val, idx_val in zip(secs, indices):
        if int(idx_val) not in seen:
            seen.add(int(idx_val))
            uniq_pairs.append((float(s_val), int(idx_val)))

    # Align first frame to ROI reference via SIFT+RANSAC, reuse stable homography if needed
    roi_id = preset["roi_id"]
    ref = P.load_frame(P.REF_DIR / f"{roi_id}.jpg")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=3000)
    kp_ref, d_ref = sift.detectAndCompute(clahe.apply(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)), None)
    bf = cv2.BFMatcher()

    frames_out = []
    last_H = None
    for sec, idx in uniq_pairs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, raw = cap.read()
        if not ok or raw is None:
            continue
        img960 = cv2.resize(raw, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA)
        kp1, d1 = sift.detectAndCompute(clahe.apply(cv2.cvtColor(img960, cv2.COLOR_BGR2GRAY)), None)
        aligned = img960
        inliers = 0
        if d1 is not None and d_ref is not None:
            pairs = bf.knnMatch(d1, d_ref, k=2)
            good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
            if len(good) >= 12:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                H, inl = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
                inliers = int(inl.sum()) if inl is not None else 0
                if H is not None and inliers >= 40:
                    last_H = H
        H_align = last_H.copy() if last_H is not None else None
        if H_align is not None:
            aligned = cv2.warpPerspective(
                img960, H_align, (SEG_W, SEG_H), borderMode=cv2.BORDER_REFLECT_101
            )
        mm, ss = divmod(int(round(sec)), 60)
        frames_out.append({
            "img": aligned,
            "orig_img": img960,
            "H_align": H_align,
            "gt": None,
            "roi_id": roi_id,
            "label": f"{mm:02d}:{ss:02d} (frame {idx})",
            "inliers": inliers,
        })
    cap.release()
    MP4_FRAME_CACHE[preset_id] = frames_out
    return frames_out


VID_TO_REC = {
    "20261103_afternoon_keiza": "01-03-11-2026-afternoon-top-keiza",
    "20261103_morning_keiza": "02-03-11-2026-morning-top-keiza",
    "20261104_afternoon_dinda": "03-04-11-2026-afternoon-top-dinda",
    "20261104_evening_keiza": "04-04-11-2026-evening-top-keiza",
    "20261105_afternoon_dinda": "05-05-11-2026-afternoon-top-dinda",
    "20261106_afternoon_keiza": "06-06-11-2026-afternoon-top-keiza",
    "20261106_afternoonrain_keiza": "07-06-11-2026-afternoonrain-top-keiza",
    "20261110_afternoonrain_tobi": "08-10-11-2026-afternoon-rainy-top-tobi",
    "20261112_morning_keiza": "09-12-11-2026-morning-top-keiza",
    "20261109_afternoonrain_tobi": "11-9-11-2026-afternoon-rainy-top-tobi",
    "20261109_morning_dinda": "12-9-11-2026-morning-top-dinda",
    "20261109_morning_tobi": "13-9-11-2026-morning-top-tobi",
}


@lru_cache(maxsize=120)
def get_unwarped_rec_orig(vid: str, fname: str, mm: int, ss: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load the true un-warped original photo (*_full.jpg or raw MP4 frame) + homography to aligned 960x540."""
    orig_path = ORIG_FULL_DIR / fname
    if not orig_path.exists() and vid in VID_TO_REC:
        rec = VID_TO_REC[vid]
        cand = MASKING_DS_DIR / rec / f"{rec}_{mm:02d}-{ss:02d}_full.jpg"
        if cand.exists():
            orig_path = cand
    if not orig_path.exists():
        return None, None

    raw = cv2.imread(str(orig_path))
    if raw is None:
        return None, None
    oh, ow = raw.shape[:2]
    sc = float(SEG_W) / max(oh, ow)
    nw, nh = int(round(ow * sc)), int(round(oh * sc))
    orig = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA)

    aligned = P.load_frame(FRAMES_DIR / fname)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=3000)
    kp1, d1 = sift.detectAndCompute(clahe.apply(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)), None)
    kp2, d2 = sift.detectAndCompute(clahe.apply(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)), None)
    if d1 is not None and d2 is not None:
        pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) >= 12:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, inl = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
            if H is not None and inl is not None and int(inl.sum()) >= 35:
                return orig, H
    return None, None


def get_source_frame(source_id: str, frame_idx: int) -> dict:
    if source_id.startswith("mp4:"):
        items = extract_mp4_frames(source_id)
        frame_idx = max(0, min(frame_idx, len(items) - 1))
        return items[frame_idx]

    if source_id.startswith("rec:"):
        vid = source_id[4:]
        flist = [f for f in P.labeled_frames() if P.video_of(f) == vid]
        if not flist:
            raise FileNotFoundError(f"Rekaman {vid} tidak ditemukan.")
        frame_idx = max(0, min(frame_idx, len(flist) - 1))
        fname = flist[frame_idx]
        img = P.load_frame(FRAMES_DIR / fname)
        gt = P.load_mask(fname)
        t_sec = int(Path(fname).stem.rsplit("_t", 1)[1])
        mm, ss = divmod(t_sec, 60)
        return {
            "img": img,
            "orig_img": img,
            "H_align": None,
            "gt": gt,
            "roi_id": vid,
            "fname": fname,
            "mm": mm,
            "ss": ss,
            "label": f"{mm:02d}:{ss:02d} ({fname})",
            "inliers": 999,
        }

    if source_id.startswith("upload:"):
        with UPLOAD_LOCK:
            udata = UPLOADED_SOURCES.get(source_id)
        if not udata:
            raise FileNotFoundError("File upload tidak ditemukan.")
        items = udata["frames"]
        frame_idx = max(0, min(frame_idx, len(items) - 1))
        return items[frame_idx]

    raise ValueError(f"Sumber video tidak dikenal: {source_id}")


def get_source_frame_count(source_id: str) -> int:
    if source_id.startswith("mp4:"):
        return len(extract_mp4_frames(source_id))
    if source_id.startswith("rec:"):
        vid = source_id[4:]
        return sum(1 for f in P.labeled_frames() if P.video_of(f) == vid)
    if source_id.startswith("upload:"):
        with UPLOAD_LOCK:
            udata = UPLOADED_SOURCES.get(source_id)
        return len(udata["frames"]) if udata else 0
    return 0


def run_stage1_segmentation(source_id: str, frame_idx: int, model_id: str) -> dict:
    """Run & cache Stage 1 (Motor vs Floor segmentation) so Temporal Video Memory reuses frames with 0 duplicate inference."""
    key = (source_id, frame_idx, model_id)
    with CACHE_LOCK:
        if key in STAGE1_CACHE:
            STAGE1_CACHE.move_to_end(key)
            return STAGE1_CACHE[key]

    frame_data = get_source_frame(source_id, frame_idx)
    img = frame_data["img"]
    orig_img = frame_data.get("orig_img", img)
    H_align = frame_data.get("H_align")
    gt = frame_data["gt"]
    roi_id = frame_data["roi_id"]
    g = get_geo(roi_id) if roi_id != "full" else None

    if g is not None:
        roi_u8 = g["roi_mask"].copy()
        roi_u8[img.max(axis=2) == 0] = 0
    else:
        roi_u8 = (img.max(axis=2) > 0).astype(np.uint8)
    if gt is not None:
        roi_u8 = (roi_u8 & (gt != IGNORE).astype(np.uint8)).astype(np.uint8)
    else:
        static_ig = get_static_roi_ignore_mask(roi_id)
        if static_ig is not None and static_ig.shape == roi_u8.shape:
            roi_u8 = (roi_u8 & (~static_ig).astype(np.uint8)).astype(np.uint8)
        roi_u8 = exclude_vegetation_mask(img, roi_u8)
    roi_bool = roi_u8 > 0

    t0 = time.perf_counter()
    motor_boxes = np.empty((0, 4), dtype=np.float32)
    motor_count = None
    yolo_mask_bool = None

    with INFER_LOCK:
        if model_id in ("dl_ensemble", "hybrid"):
            p_lra, _ = predict_dl_prob_map("dl_lraspp", img, tta_flip=True)
            p_seg, _ = predict_dl_prob_map("dl_segformer", img, tta_flip=True)
            prob = 0.45 * p_lra + 0.55 * p_seg
            mask = np.where(roi_bool, (prob >= 0.50).astype(np.uint8), IGNORE).astype(np.uint8)

            if model_id == "hybrid":
                ym, boxes, _ = YOLO_ENGINE.predict(img, roi_u8)
                yolo_mask_bool = ym & roi_bool
                motor_boxes = boxes
                motor_count = int(len(boxes))

        elif model_id == "dl_pcd_dinda":
            pcd_cfg, _, _, lab_ref = load_pcd_resources()
            _, hsv = P.run_pcd(img, roi_u8, pcd_cfg, lab_ref)
            pcd_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            p_lra, _ = predict_dl_prob_map("dl_pcd_lraspp", pcd_bgr, tta_flip=True)
            p_seg, _ = predict_dl_prob_map("dl_pcd_segformer", pcd_bgr, tta_flip=True)
            prob = 0.35 * p_lra + 0.65 * p_seg
            mask = np.where(roi_bool, (prob >= 0.60).astype(np.uint8), IGNORE).astype(np.uint8)

        elif model_id in ("dl_pcd_segformer", "dl_pcd_lraspp"):
            pcd_cfg, _, _, lab_ref = load_pcd_resources()
            _, hsv = P.run_pcd(img, roi_u8, pcd_cfg, lab_ref)
            pcd_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            prob, thr = predict_dl_prob_map(model_id, pcd_bgr, tta_flip=True)
            mask = np.where(roi_bool, (prob >= thr).astype(np.uint8), IGNORE).astype(np.uint8)

        elif model_id in ("dl_lraspp", "dl_segformer", "dl_deeplab"):
            prob, thr = predict_dl_prob_map(model_id, img, tta_flip=True)
            mask = np.where(roi_bool, (prob >= thr).astype(np.uint8), IGNORE).astype(np.uint8)

        elif model_id == "xgb_v4":
            pcd_cfg, seg_cfg, t_val, lab_ref = load_pcd_resources()
            bundle = load_ml_bundle("xgb_v4")
            feats = extract_features_v4(img, roi_u8, pcd_cfg, seg_cfg, t_val, lab_ref)
            prob = predict_prob_map(bundle["model"], feats, roi_bool)
            cfg_pp = bundle["cfg"]
            sp = smooth_prob_roi(prob, roi_bool, cfg_pp["blur_sigma"])
            pred_clean = apply_asym_morphology(
                sp >= cfg_pp["thr"], roi_bool, cfg_pp["open_k"], cfg_pp["close_k"]
            )
            mask = np.where(roi_bool, pred_clean, IGNORE).astype(np.uint8)

        elif model_id in ("xgb", "rf"):
            pcd_cfg, _, _, lab_ref = load_pcd_resources()
            bundle = load_ml_bundle(model_id)
            _, hsv = P.run_pcd(img, roi_u8, pcd_cfg, lab_ref)
            bgr_pcd = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            feats = extract_pcd_features_v2(bgr_pcd)
            prob = predict_prob_map(bundle["model"], feats, roi_bool)
            cfg_pp = bundle["cfg"]
            sp = smooth_prob_roi(prob, roi_bool, cfg_pp["blur_sigma"])
            pred_bin = ((sp >= cfg_pp["thr"]) & roi_bool).astype(np.uint8)
            pred_clean = apply_morphology(pred_bin, roi_bool, cfg_pp["morph_k"])
            mask = np.where(roi_bool, pred_clean, IGNORE).astype(np.uint8)

        elif model_id == "pcd":
            pcd_cfg, seg_cfg, t_val, lab_ref = load_pcd_resources()
            _, hsv = P.run_pcd(img, roi_u8, pcd_cfg, lab_ref)
            mask = P.segment(hsv, roi_u8, seg_cfg, t_val)[0]

        elif model_id == "yolo":
            ym, boxes, _ = YOLO_ENGINE.predict(img, roi_u8)
            yolo_mask_bool = ym & roi_bool
            motor_boxes = boxes
            motor_count = int(len(boxes))
            mask = np.full((SEG_H, SEG_W), IGNORE, dtype=np.uint8)
            mask[roi_bool] = FLOOR
            mask[yolo_mask_bool] = MOTOR

        else:
            raise ValueError(f"Model tidak dikenal: {model_id}")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    s1 = {
        "img": img,
        "orig_img": orig_img,
        "H_align": H_align,
        "gt": gt,
        "roi_id": roi_id,
        "fname": frame_data.get("fname"),
        "mm": frame_data.get("mm"),
        "ss": frame_data.get("ss"),
        "g": g,
        "roi_u8": roi_u8,
        "roi_bool": roi_bool,
        "mask": mask,
        "motor_boxes": motor_boxes,
        "motor_count": motor_count,
        "yolo_mask": yolo_mask_bool,
        "latency_ms": latency_ms,
        "label": frame_data["label"],
    }
    with CACHE_LOCK:
        STAGE1_CACHE[key] = s1
        if len(STAGE1_CACHE) > MAX_STAGE1_ITEMS:
            STAGE1_CACHE.popitem(last=False)
    return s1


def get_temporal_memory(source_id: str, model_id: str, g: dict) -> dict | None:
    """Build & cache multi-frame Temporal Video Memory (up to 4 evenly-spaced anchor frames) per session."""
    n_total = get_source_frame_count(source_id)
    if n_total <= 1:
        return None
    tkey = (source_id, model_id)
    with TEMPORAL_LOCK:
        if tkey in TEMPORAL_MEM_CACHE:
            TEMPORAL_MEM_CACHE.move_to_end(tkey)
            return TEMPORAL_MEM_CACHE[tkey]

    anchor_idx = sorted(set(np.linspace(0, n_total - 1, min(4, n_total)).round().astype(int).tolist()))
    imgs, masks = [], []
    for idx in anchor_idx:
        s1 = run_stage1_segmentation(source_id, idx, model_id)
        imgs.append(s1["img"])
        masks.append(s1["mask"])
    tmem = S2.build_temporal_memory_from_frames(imgs, masks, g)

    with TEMPORAL_LOCK:
        TEMPORAL_MEM_CACHE[tkey] = tmem
        if len(TEMPORAL_MEM_CACHE) > MAX_TEMPORAL_SESSIONS:
            TEMPORAL_MEM_CACHE.popitem(last=False)
    return tmem


def run_detection_cached(source_id: str, frame_idx: int, model_id: str) -> dict:
    key = (source_id, frame_idx, model_id)
    with CACHE_LOCK:
        if key in MASK_CACHE:
            MASK_CACHE.move_to_end(key)
            return MASK_CACHE[key]

    s1 = run_stage1_segmentation(source_id, frame_idx, model_id)
    img = s1["img"]
    orig_img = s1.get("orig_img", img)
    H_align = s1.get("H_align")
    if source_id.startswith("rec:") and H_align is None and s1.get("fname") is not None:
        orig_u, H_al = get_unwarped_rec_orig(s1["roi_id"], s1["fname"], int(s1["mm"]), int(s1["ss"]))
        if orig_u is not None and H_al is not None:
            orig_img = orig_u
            H_align = H_al
    gt = s1["gt"]
    g = s1["g"]
    roi_u8 = s1["roi_u8"]
    roi_bool = s1["roi_bool"]
    mask = s1["mask"]
    motor_boxes = s1["motor_boxes"]
    motor_count = s1["motor_count"]
    yolo_mask_bool = s1["yolo_mask"]
    latency_ms = s1["latency_ms"]
    frame_label = s1["label"]

    # Stage 2 Hybrid: Temporal Video Memory + ML BEV Strip Classifier (Road vs Parking)
    road_bev = None
    road_cam = np.zeros((SEG_H, SEG_W), dtype=np.uint8)
    white_lines_cam = np.zeros((SEG_H, SEG_W), dtype=np.uint8)
    white_line_peaks = []
    parking_bev_res = None
    usable_parking_cam = None
    stage2_model = "none"
    temporal_frames = 1
    strip_decisions = []

    if g is not None:
        t_s2 = time.perf_counter()
        tmem = get_temporal_memory(source_id, model_id, g)
        s2_out = S2.predict_road_and_parking_hybrid(img, mask, g, temporal_mem=tmem)
        white_line_peaks = s2_out["peaks"]
        white_lines_bev = s2_out["white_lines_bev"]
        road_bev = s2_out["road_bev"]
        parking_floor_bev = s2_out["parking_floor_bev"]
        y_cone_line = s2_out["y_cone_line"]
        cone_pts_bev = s2_out["cone_pts_bev"]
        stage2_model = s2_out["stage2_model"]
        temporal_frames = s2_out["temporal_frames"]
        strip_decisions = s2_out["strip_decisions"]
        latency_ms += (time.perf_counter() - t_s2) * 1000.0
        # Carve out white boundary lines, road clearance buffer, and ROI outer rim BEFORE rigid packing
        # so no rigid motorcycle slot can ever cross a white line, bleed into JALAN, or jam into an ROI corner tip
        parking_only_mask_bev = parking_floor_bev.astype(np.uint8).copy()
        bh_bev, bw_bev = parking_only_mask_bev.shape
        for px in white_line_peaks:
            parking_only_mask_bev[:, max(0, int(px) - 3) : min(bw_bev, int(px) + 4)] = 0
        if y_cone_line is not None:
            parking_only_mask_bev[max(0, int(y_cone_line) - 16) :, :] = 0
        # Buffer around detected JALAN (3px) and inward ROI rim (10px) so slots stay strictly inside real bays
        if road_bev.any():
            road_buf = cv2.dilate(road_bev.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            parking_only_mask_bev &= (1 - road_buf)
        # Erode effective ROI (including vegetation/soil exclusion holes!) with BORDER_CONSTANT=0
        roi_eff_bev = (
            cv2.warpPerspective(roi_u8, g["H"], g["size"], flags=cv2.INTER_NEAREST) * g["roi_bev"]
        ).astype(np.uint8)
        roi_inner_bev = cv2.erode(
            roi_eff_bev,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        # Keep slots clear of clipped top/bottom BEV canvas edges (prevents top-left V-tip edge slots)
        roi_inner_bev[:16, :] = 0
        roi_inner_bev[max(0, bh_bev - 12) :, :] = 0
        # For unmasked live MP4 / uploads (where ROI has no visual ignore cuts), silently suppress planter soil/bushes
        # inside candidate packing ONLY, keeping ROI and rendered video 100% uncut!
        if gt is None:
            veg_ok_cam = exclude_vegetation_mask(img, roi_u8)
            veg_ok_bev = (
                cv2.warpPerspective(veg_ok_cam, g["H"], g["size"], flags=cv2.INTER_NEAREST) * g["roi_bev"]
            ).astype(np.uint8)
            roi_inner_bev &= veg_ok_bev
        parking_pack_mask_bev = (parking_only_mask_bev & roi_inner_bev).astype(np.uint8)

        # Rigid 2D non-overlapping motorcycle box packing (motorcycles are solid rigid bodies, NOT fluid!)
        rigid_slots_bev, usable_parking_bev = pack_rigid_motorcycles_bev(
            parking_pack_mask_bev, g, scale=0.83, angles=(0, -10, 10), min_fill=0.88
        )
        p_areas = [
            {"label": idx + 1, "spaces": 1, "centroid_bev": s["center_bev"], "poly_bev": s["poly_bev"]}
            for idx, s in enumerate(rigid_slots_bev)
        ]
        parking_bev_res = {
            "free": len(rigid_slots_bev),
            "areas": p_areas,
            "rigid_slots": rigid_slots_bev,
            "floor_bev": parking_only_mask_bev,
            "usable_bev": usable_parking_bev,
            "road_bev": road_bev,
            "white_lines_bev": white_lines_bev,
            "peaks": white_line_peaks,
            "y_cone_line": y_cone_line,
            "cone_pts_bev": cone_pts_bev,
            "floor_area": parking_only_mask_bev.sum() / g["motor_area"],
            "roi_area": (g["roi_bev"].sum() - road_bev.sum()) / g["motor_area"],
        }
        usable_parking_cam = (
            cv2.warpPerspective(
                usable_parking_bev, g["H"], (SEG_W, SEG_H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
            ) * roi_u8
        )
        road_cam = (
            cv2.warpPerspective(
                road_bev, g["H"], (SEG_W, SEG_H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
            ) * roi_u8
        )
        # Project individual rigid motorcycle slot polygons from BEV back to camera view
        H_inv_c = np.linalg.inv(g["H"])
        slot_polys_cam = []
        for idx, s in enumerate(rigid_slots_bev):
            pts_cam = cv2.perspectiveTransform(s["poly_bev"].reshape(-1, 1, 2), H_inv_c).reshape(-1, 2)
            ctr_cam = cv2.perspectiveTransform(s["center_bev"].reshape(1, 1, 2), H_inv_c)[0, 0]
            slot_polys_cam.append({
                "num": idx + 1,
                "poly": np.rint(pts_cam).astype(np.int32),
                "center": (int(round(ctr_cam[0])), int(round(ctr_cam[1]))),
            })

        # Draw crisp vertical white boundary lines ONLY along validated peaks/cone line near floor/road (zero glare squiggles!)
        line_canvas_bev = np.zeros((bh_bev, bw_bev), dtype=np.uint8)
        line_allow_bev = (
            cv2.dilate((parking_only_mask_bev | road_bev).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
            & g["roi_bev"]
        )
        for px in white_line_peaks:
            cv2.line(line_canvas_bev, (int(px), 0), (int(px), bh_bev - 1), 1, 2)
        if y_cone_line is not None:
            cv2.line(line_canvas_bev, (0, int(y_cone_line)), (bw_bev - 1, int(y_cone_line)), 1, 2)
        line_canvas_bev = (line_canvas_bev & line_allow_bev) & g["roi_bev"]
        white_lines_cam = (
            cv2.warpPerspective(
                line_canvas_bev, g["H"], (SEG_W, SEG_H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
            ) * roi_u8
        )
        cone_pts_cam = []
        if cone_pts_bev:
            for cx_b, cy_b in cone_pts_bev:
                pt_c = cv2.perspectiveTransform(np.float32([[[cx_b, cy_b]]]), H_inv_c)[0, 0]
                cone_pts_cam.append((int(round(pt_c[0])), int(round(pt_c[1]))))
    else:
        y_cone_line = None
        cone_pts_cam = []
        slot_polys_cam = []

    # Full-ROI BEV (without road exclusion, for comparison / GT matching)
    bev_result = pk.free_spaces(mask, g) if g is not None else None
    free_spaces_raw = int(bev_result["free"]) if bev_result is not None else 0
    free_spaces_parking = int(parking_bev_res["free"]) if parking_bev_res is not None else free_spaces_raw
    usable_raw_cam = (
        cv2.warpPerspective(
            bev_result["usable_bev"], g["H"], (SEG_W, SEG_H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        ) * roi_u8
        if bev_result is not None
        else ((mask == FLOOR).astype(np.uint8) * roi_u8)
    )
    if usable_parking_cam is None:
        usable_parking_cam = usable_raw_cam

    # Map free-parking masks and slot polygons back to unwarped original frame coords for true 'Video Asli' view
    if H_align is not None:
        oh_o, ow_o = orig_img.shape[:2]
        H_orig_inv = np.linalg.inv(H_align)
        usable_parking_orig = cv2.warpPerspective(
            usable_parking_cam.astype(np.uint8), H_orig_inv, (ow_o, oh_o), flags=cv2.INTER_NEAREST
        )
        usable_raw_orig = cv2.warpPerspective(
            usable_raw_cam.astype(np.uint8), H_orig_inv, (ow_o, oh_o), flags=cv2.INTER_NEAREST
        )
        slot_polys_orig = []
        for sp in slot_polys_cam:
            pts_o = cv2.perspectiveTransform(sp["poly"].astype(np.float32).reshape(-1, 1, 2), H_orig_inv).reshape(-1, 2)
            ctr_o = cv2.perspectiveTransform(np.float32([[sp["center"]]]), H_orig_inv)[0, 0]
            slot_polys_orig.append({
                "num": sp["num"],
                "poly": np.rint(pts_o).astype(np.int32),
                "center": (int(round(ctr_o[0])), int(round(ctr_o[1]))),
            })
    else:
        H_orig_inv = None
        usable_parking_orig = usable_parking_cam
        usable_raw_orig = usable_raw_cam
        slot_polys_orig = slot_polys_cam

    roi_px = max(int(roi_bool.sum()), 1)
    road_px = int(road_cam.sum())
    park_roi_px = max(roi_px - road_px, 1)
    occ_pct_raw = round(100.0 * float((mask == MOTOR).sum()) / roi_px, 1)
    occ_pct_parking = round(100.0 * float(((mask == MOTOR) & (road_cam == 0)).sum()) / park_roi_px, 1)
    road_pct = round(100.0 * float(road_px) / roi_px, 1)

    gt_free = None
    live_miou = None
    if gt is not None:
        gt_roi = gt != IGNORE
        if gt_roi.any():
            live_miou = round(compute_fast_metrics([gt[gt_roi]], [mask[gt_roi]])["mIoU"], 4)
        if g is not None:
            gt_free = int(pk.free_spaces(gt, g)["free"])

    # Pre-render BOTH BEV mini-maps (road-separated vs full-ROI)
    bev_jpg_parking = None
    bev_jpg_raw = None
    if parking_bev_res is not None and g is not None:
        bev_jpg_parking = encode_jpeg_b64(render_bev_map(parking_bev_res, g, show_road=True), quality=86)
    if bev_result is not None and g is not None:
        bev_jpg_raw = encode_jpeg_b64(render_bev_map(bev_result, g, show_road=False), quality=86)

    payload = {
        "img": img,
        "orig_img": orig_img,
        "H_orig_inv": H_orig_inv,
        "mask": mask,
        "roi_u8": roi_u8,
        "usable_cam": usable_parking_cam,
        "usable_raw_cam": usable_raw_cam,
        "usable_orig": usable_parking_orig,
        "usable_raw_orig": usable_raw_orig,
        "road_cam": road_cam,
        "white_lines_cam": white_lines_cam,
        "white_line_count": len(white_line_peaks) + (1 if y_cone_line is not None else 0),
        "cone_pts_cam": cone_pts_cam,
        "has_cone_line": y_cone_line is not None,
        "slot_polys_cam": slot_polys_cam,
        "slot_polys_orig": slot_polys_orig,
        "bev_result": parking_bev_res if parking_bev_res is not None else bev_result,
        "bev_result_raw": bev_result,
        "g": g,
        "yolo_mask": yolo_mask_bool,
        "motor_boxes": motor_boxes,
        "motor_count": motor_count,
        "free_spaces": free_spaces_parking,
        "free_spaces_raw": free_spaces_raw,
        "occupied_pct": occ_pct_parking,
        "occupied_pct_raw": occ_pct_raw,
        "road_pct": road_pct,
        "floor_equiv": round(float(parking_bev_res["floor_area"]), 1) if parking_bev_res is not None else None,
        "roi_equiv": round(float(parking_bev_res["roi_area"]), 1) if parking_bev_res is not None else None,
        "floor_equiv_raw": round(float(bev_result["floor_area"]), 1) if bev_result is not None else None,
        "roi_equiv_raw": round(float(bev_result["roi_area"]), 1) if bev_result is not None else None,
        "latency_ms": round(latency_ms, 1),
        "gt_free": gt_free,
        "live_miou": live_miou,
        "label": frame_label,
        "stage2_model": stage2_model,
        "temporal_frames": temporal_frames,
        "strip_decisions": strip_decisions,
        "bev_b64": bev_jpg_parking or bev_jpg_raw,
        "bev_b64_raw": bev_jpg_raw,
    }
    with CACHE_LOCK:
        MASK_CACHE[key] = payload
        if len(MASK_CACHE) > MAX_CACHE_ITEMS:
            MASK_CACHE.popitem(last=False)
    return payload


def pack_rigid_motorcycles_bev(
    parking_floor_bev: np.ndarray,
    g: dict,
    scale: float = 0.78,
    angles: tuple[int, ...] = (0, -12, 12, -22, 22),
    min_fill: float = 0.90,
):
    """2D rigid non-overlapping motorcycle box packing in BEV (motorcycles are rigid bodies, not fluid)."""
    mb = g["motor_bev"].astype(np.float32)
    _, (d1, d2), _ = cv2.minAreaRect(mb)
    length = max(14, int(round(max(d1, d2) * scale)))
    width = max(9, int(round(min(d1, d2) * scale)))
    h, wb = parking_floor_bev.shape
    avail = (parking_floor_bev > 0).astype(np.uint8)
    usable_mask = np.zeros((h, wb), dtype=np.uint8)
    slots = []

    hw, hh = length / 2.0, width / 2.0
    base_pts = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)

    templates = []
    for ang in angles:
        rad = np.deg2rad(ang)
        c, s = np.cos(rad), np.sin(rad)
        rot_m = np.array([[c, -s], [s, c]], dtype=np.float32)
        rpts = base_pts @ rot_m.T
        min_xy = np.floor(rpts.min(axis=0)).astype(int)
        max_xy = np.ceil(rpts.max(axis=0)).astype(int)
        tw = int(max_xy[0] - min_xy[0]) + 1
        th = int(max_xy[1] - min_xy[1]) + 1
        ker = np.zeros((th, tw), dtype=np.uint8)
        cv2.fillPoly(ker, [np.int32(np.round(rpts - min_xy))], 1)
        # Lateral clearance (9px vertical in BEV ≈ 18–22cm for handlebars/kickstand), 3px longitudinal
        ker_pad = cv2.dilate(ker, np.ones((9, 3), np.uint8))
        templates.append((ang, rpts, min_xy, ker.astype(np.float32), ker_pad, float(ker.sum())))

    for ang, rpts, min_xy, ker_f, ker_pad, k_area in templates:
        th, tw = ker_f.shape
        if th >= h or tw >= wb:
            continue
        while True:
            resp = cv2.matchTemplate(avail.astype(np.float32), ker_f, cv2.TM_CCORR)
            _, max_v, _, max_loc = cv2.minMaxLoc(resp)
            if max_v < min_fill * k_area:
                break
            x0, y0 = max_loc
            cx = x0 - min_xy[0]
            cy = y0 - min_xy[1]
            poly = rpts + np.array([cx, cy], dtype=np.float32)
            slots.append({"poly_bev": poly, "center_bev": np.array([cx, cy], dtype=np.float32), "angle": ang})
            cv2.fillPoly(usable_mask, [np.int32(np.round(poly))], 1)
            # Carve realistic lateral clearance (4px above/below in BEV ≈ 18cm for handlebars/kickstand)
            # plus 1px longitudinal clearance around the placed slot
            avail[y0 : y0 + th, x0 : x0 + tw] &= (1 - ker_pad)
            py0, py1 = max(0, y0 - 4), min(h, y0 + th + 4)
            px0, px1 = max(0, x0 - 1), min(wb, x0 + tw + 1)
            avail[py0:py1, px0:px1] = 0

    return slots, usable_mask


def detect_white_lines_and_road_bev(img_bgr: np.ndarray, mask_u8: np.ndarray, g: dict):
    """Detect painted white parking lines, orange cones, and separate Parking Bays from Driveways/Roads in BEV."""
    bev = cv2.warpPerspective(img_bgr, g["H"], g["size"])
    floor_bev = (
        cv2.warpPerspective((mask_u8 == FLOOR).astype(np.uint8), g["H"], g["size"], flags=cv2.INTER_NEAREST)
        * g["roi_bev"]
    )
    motor_bev = (
        cv2.warpPerspective((mask_u8 == MOTOR).astype(np.uint8), g["H"], g["size"], flags=cv2.INTER_NEAREST)
        * g["roi_bev"]
    )
    roi_bev = g["roi_bev"] > 0
    h, w_bev = roi_bev.shape

    # Calibrated motorcycle dimensions in BEV for zoom-invariant road thresholds
    mb = g["motor_bev"].astype(np.float32)
    _, (d1, d2), _ = cv2.minAreaRect(mb)
    motor_len = max(36.0, float(max(d1, d2)))

    gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab_l = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)[:, :, 0]
    l_clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(lab_l).astype(np.float32)
    hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    v_chan = hsv[:, :, 2].astype(np.float32)

    k_d = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    near_floor = (cv2.dilate(floor_bev, k_d) > 0) & roi_bev

    # 1. Vertical white-paint stripe response using CLAHE-normalized L (works equally well in bright sun & deep dusk!)
    strip = cv2.blur(l_clahe, (5, 29))
    bg = cv2.blur(l_clahe, (33, 29))
    s_loc = cv2.blur(sat, (5, 29))
    resp = np.clip(strip - bg - 6.0, 0, 255) * (s_loc < 68) * (v_chan > 32) * near_floor

    col_roi = np.maximum(roi_bev.sum(axis=0).astype(np.float32), 1.0)
    col_score = resp.sum(axis=0) / np.maximum(col_roi, 60.0)
    col_smooth = cv2.GaussianBlur(col_score.reshape(1, -1), (9, 1), 0).ravel()

    white_px = ((resp > 10.0) & near_floor).astype(np.uint8)
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 17))
    white_lines_bev = cv2.morphologyEx(white_px, cv2.MORPH_OPEN, kv)

    valid_cols = col_roi >= max(90.0, 0.20 * h)
    # Use 85th percentile (not 90th) + strict vertical paint continuity guard so dim dusk right-edge lines (e.g. x=347)
    # are caught while bright ROI-edge/motorcycle reflections (e.g. x=532) are strictly rejected!
    thr = max(float(np.percentile(col_smooth[valid_cols], 85)) if valid_cols.any() else 1.2, 0.55)
    min_peak_dist = max(52, int(round(0.95 * motor_len)))
    peaks = []
    for x in range(18, w_bev - 18):
        if not valid_cols[x]:
            continue
        if col_smooth[x] >= thr and col_smooth[x] == col_smooth[max(0, x - 12) : min(w_bev, x + 13)].max():
            # Physical validation: real painted white line must have continuous vertical paint on floor-adjacent strip
            x_a, x_b = max(0, x - 4), min(w_bev, x + 5)
            nf_cov = float(near_floor[:, x_a:x_b].sum()) / max(float(roi_bev[:, x_a:x_b].sum()), 1.0)
            wp_band = white_lines_bev[:, x_a:x_b]
            wp_ys = np.where(wp_band.any(axis=1))[0]
            y_span = int(wp_ys[-1] - wp_ys[0]) if len(wp_ys) >= 2 else 0
            wp_px = int(wp_band.sum())
            if nf_cov < 0.24 or wp_px < 45 or y_span < max(35, int(0.14 * col_roi[x])):
                continue
            if not peaks or x - peaks[-1] >= min_peak_dist:
                peaks.append(int(x))
            elif col_smooth[x] > col_smooth[peaks[-1]]:
                peaks[-1] = int(x)

    # 2. Zoom-invariant column occupancy profile & full-width aisle expansion
    col_motor_ratio = motor_bev.sum(axis=0).astype(np.float32) / col_roi
    occ_sm = cv2.GaussianBlur(col_motor_ratio.reshape(1, -1), (13, 1), 0).ravel()

    min_road_w = max(20, int(round(0.36 * motor_len)))
    max_road_w = max(155, int(round(2.65 * motor_len)))
    side_win = max(45, int(round(0.85 * motor_len)))
    expand_cap = max(32, int(round(0.75 * motor_len)))

    road_cols = np.zeros(w_bev, dtype=bool)
    # Seed road cores up to 0.34 motor occupancy (catches dusk aisles with pedestrians/protruding bikes)
    is_open = (occ_sm < 0.34) & (col_roi > 45)
    x = 0
    while x < w_bev:
        if not is_open[x]:
            x += 1
            continue
        x0 = x
        while x < w_bev and is_open[x]:
            x += 1
        x1 = x
        run_w = x1 - x0
        if run_w < min_road_w:
            continue
        mean_occ = float(occ_sm[x0:x1].mean())
        near_peak = any((abs(p - x0) <= 34 or abs(p - x1) <= 34 or (x0 <= p <= x1)) for p in peaks)
        left_motor = float(occ_sm[max(0, x0 - side_win) : x0].mean()) if x0 > 20 else 0.0
        right_motor = float(occ_sm[x1 : min(w_bev, x1 + side_win)].mean()) if x1 < w_bev - 20 else 0.0
        is_aisle_between_bays = left_motor > 0.38 and right_motor > 0.38 and run_w <= max_road_w
        is_outer_sidewalk = (x0 < 52 or x1 > w_bev - 52) and run_w <= max_road_w and mean_occ < 0.28
        if (near_peak and run_w <= max_road_w and mean_occ < 0.32) or is_aisle_between_bays or is_outer_sidewalk:
            # Expand road flanks up to the parked motorcycle wall, BUT stop at a framing white boundary line
            # when a dense parking bay lies immediately beyond that white line (prevents eating 1-motor empty slots!)
            ex0, ex1 = x0, x1
            left_peaks = [p for p in peaks if abs(p - x0) <= 22]
            right_peaks = [p for p in peaks if abs(p - x1) <= 22]
            # Clamp to framing white lines ONLY when BOTH sides of the aisle have painted boundary stripes
            if left_peaks and right_peaks:
                left_stop = max(left_peaks) if left_motor > 0.45 else 0
                right_stop = min(right_peaks) if right_motor > 0.45 else w_bev
            else:
                left_stop, right_stop = 0, w_bev
            while ex0 > left_stop and (x0 - ex0) < expand_cap and col_roi[ex0 - 1] > 30 and occ_sm[ex0 - 1] < 0.48:
                ex0 -= 1
            while ex1 < right_stop and (ex1 - x1) < expand_cap and col_roi[ex1] > 30 and occ_sm[ex1] < 0.48:
                ex1 += 1

            # A painted white parking line strictly INSIDE a wide open band means one side is JALAN (driveway)
            # and the other side is a half-emptied parking bay — NEVER swallow both sides into JALAN!
            # Physical law: the clear unobstructed through-corridor (much LOWER motor occupancy) is JALAN,
            # while the side that already has parked motorcycles sitting inside its row (HIGHER occ) is PARKING BAY!
            interior_pks = [p for p in peaks if (ex0 + 24) < p < (ex1 - 24)]
            if len(interior_pks) == 1:
                p_mid = interior_pks[0]
                lw, rw = p_mid - ex0, ex1 - p_mid
                fl_l = float(floor_bev[:, ex0:p_mid].sum())
                fl_r = float(floor_bev[:, p_mid:ex1].sum())
                mt_l = float(motor_bev[:, ex0:p_mid].sum())
                mt_r = float(motor_bev[:, p_mid:ex1].sum())
                vis_l = max(fl_l + mt_l, 1.0)
                vis_r = max(fl_r + mt_r, 1.0)
                occ_l = mt_l / vis_l
                occ_r = mt_r / vis_r
                # Only split when BOTH sides have >=50% genuine visible open floor (immune to tree-canopy IGNORE!)
                if lw >= int(0.72 * motor_len) and rw >= int(0.72 * motor_len) and (fl_l / vis_l) >= 0.50 and (fl_r / vis_r) >= 0.50:
                    max_one_side = int(round(1.25 * motor_len))
                    # Lower motor occupancy = true unobstructed driveway (JALAN); higher occupancy = half-empty parking row!
                    if occ_l <= occ_r:
                        ex1 = p_mid
                        ex0 = max(ex0, p_mid - max_one_side)
                    else:
                        ex0 = p_mid
                        ex1 = min(ex1, p_mid + max_one_side)

            road_cols[ex0:ex1] = True

    # Also mark narrow inter-peak corridors with low motor occupancy
    cuts = [0] + peaks + [w_bev]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if (b - a) < 12 or (b - a) > max_road_w:
            continue
        seg_roi = roi_bev[:, a:b]
        if seg_roi.sum() < 400:
            continue
        if (motor_bev[:, a:b].sum() / max(seg_roi.sum(), 1)) < 0.28:
            road_cols[a:b] = True

    road_bev = np.zeros((h, w_bev), dtype=np.uint8)
    road_bev[:, road_cols] = 1

    # 3. Side/bottom road boundary drawn straight horizontally from detected vivid red-orange traffic cone(s) + bottom white line
    roi_ys = np.where(roi_bev.any(axis=1))[0]
    y_cone_line = None
    cone_pts_bev = []
    if len(roi_ys) > 0:
        y_min_roi, y_max_roi = int(roi_ys[0]), int(roi_ys[-1])
        roi_h = max(y_max_roi - y_min_roi, 1)
        y_search_start = y_min_roi + int(round(0.73 * roi_h))

        roi_dil = cv2.dilate(g["roi_bev"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0
        h_ch = hsv[:, :, 0]
        # Vivid orange-red traffic cone ONLY (H<=16 or H>=174, S>=110) — catches sunlit pale cones & red-orange cones, rejects yellow jackets
        orange = (((h_ch <= 16) | (h_ch >= 174)) & (sat >= 110) & (v_chan >= 85) & roi_dil).astype(np.uint8)
        orange[:y_search_start, :] = 0
        orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        n_o, o_lbl, o_stats, o_cents = cv2.connectedComponentsWithStats(orange)

        # Keep compact traffic cones sitting near floor (reject pedestrians & red motorcycles passing on road)
        floor_dil = cv2.dilate(floor_bev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))) > 0
        cone_y_tops = []
        for c in range(1, n_o):
            area = int(o_stats[c, cv2.CC_STAT_AREA])
            cw = int(o_stats[c, cv2.CC_STAT_WIDTH])
            ch = max(int(o_stats[c, cv2.CC_STAT_HEIGHT]), 1)
            aspect = cw / float(ch)
            if 40 <= area <= 1100 and 0.30 <= aspect <= 2.6:
                cx_o, cy_o = float(o_cents[c][0]), float(o_cents[c][1])
                ix, iy = int(np.clip(round(cx_o), 0, w_bev - 1)), int(np.clip(round(cy_o), 0, h - 1))
                # Reject blobs that are mostly inside a detected motorcycle body (e.g., red scooter fairing)
                blob_mask = o_lbl == c
                motor_overlap = float(motor_bev[blob_mask].mean()) if blob_mask.any() else 1.0
                if floor_dil[iy, ix] and motor_overlap < 0.72:
                    cone_pts_bev.append((cx_o, cy_o))
                    cone_y_tops.append(int(o_stats[c, cv2.CC_STAT_TOP]))

        # Horizontal white paint line in lower 27% of ROI
        h_strip = cv2.blur(gray, (31, 5))
        h_bg = cv2.blur(gray, (31, 35))
        s_h = cv2.blur(sat, (31, 5))
        h_resp = np.clip(h_strip - h_bg - 5.0, 0, 255) * (s_h < 65) * (v_chan > 55) * near_floor
        h_resp[:y_search_start, :] = 0
        row_prof = h_resp.sum(axis=1) / np.maximum(roi_bev.sum(axis=1).astype(np.float32), 60.0)
        y_hline = int(np.argmax(row_prof)) if row_prof.max() > 0.32 else None

        cand_list = []
        if cone_y_tops:
            y_med_top = int(round(float(np.median(cone_y_tops))))
            y_med_ctr = int(round(float(np.median([cy for _, cy in cone_pts_bev]))))
            if y_hline is not None and abs(y_hline - y_med_ctr) <= 32:
                cand_list.append(min(y_hline, y_med_top))
                cand_list.append(y_hline)
            cand_list.extend([y_med_top, y_med_ctr, y_med_ctr + 14])
        if y_hline is not None and y_hline >= y_min_roi + int(round(0.75 * roi_h)):
            cand_list.append(y_hline)

        for cand_y, max_occ in (
            [(int(y), 0.38) for y in ([int(round(float(np.median(cone_y_tops)))), int(round(float(np.median([cy for _, cy in cone_pts_bev]))))] if cone_y_tops else [])]
            + [(int(y), 0.28) for y in cand_list]
        ):
            if cand_y < y_search_start or cand_y >= y_max_roi - 8:
                continue
            below_roi = roi_bev[cand_y:, :]
            if below_roi.sum() >= 400:
                below_occ = float(motor_bev[cand_y:, :].sum()) / float(below_roi.sum())
                if below_occ < max_occ:
                    # Expand bottom road boundary upward up to 34px while row is still open walkway (<0.36 motor occ)
                    ey = cand_y
                    row_roi_all = np.maximum(roi_bev.sum(axis=1).astype(np.float32), 1.0)
                    row_occ_all = motor_bev.sum(axis=1).astype(np.float32) / row_roi_all
                    y_min_expand = max(y_search_start, cand_y - 34)
                    while ey > y_min_expand and row_roi_all[ey - 1] > 40 and row_occ_all[ey - 1] < 0.36:
                        ey -= 1
                    y_cone_line = ey
                    road_bev[y_cone_line:, :] = 1
                    break
        if y_cone_line is None:
            cone_pts_bev = []

    road_bev &= floor_bev
    parking_floor_bev = floor_bev & (1 - road_bev)
    return peaks, white_lines_bev, road_bev, parking_floor_bev, y_cone_line, cone_pts_bev


def render_bev_map(bev_res: dict, g: dict, show_road: bool = True) -> np.ndarray:
    h, w = bev_res["floor_bev"].shape
    canvas = np.full((h, w, 3), (18, 22, 26), dtype=np.uint8)
    canvas[g["roi_bev"] > 0] = (42, 48, 56)
    canvas[bev_res["floor_bev"] > 0] = (92, 108, 120)
    if show_road and bev_res.get("road_bev") is not None:
        canvas[bev_res["road_bev"] > 0] = (175, 108, 76)  # slate-blue = JALAN
    canvas[bev_res["usable_bev"] > 0] = (86, 212, 112)
    if show_road and bev_res.get("peaks"):
        for px in bev_res["peaks"]:
            cv2.line(canvas, (int(px), 0), (int(px), h - 1), (240, 248, 255), 2)
    if show_road and bev_res.get("y_cone_line") is not None:
        yl = int(bev_res["y_cone_line"])
        cv2.line(canvas, (0, yl), (w - 1, yl), (0, 180, 255), 2)
        for cx_b, cy_b in bev_res.get("cone_pts_bev", []):
            cv2.circle(canvas, (int(round(cx_b)), int(round(cy_b))), 7, (0, 140, 255), 2, cv2.LINE_AA)
    contours, _ = cv2.findContours(g["roi_bev"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (64, 210, 255), 2)
    if show_road and bev_res.get("rigid_slots"):
        for idx, s in enumerate(bev_res["rigid_slots"]):
            poly = np.int32(np.round(s["poly_bev"]))
            cv2.fillPoly(canvas, [poly], (76, 210, 102))
            cv2.polylines(canvas, [poly], True, (165, 255, 185), 2, cv2.LINE_AA)
            cx, cy = int(round(s["center_bev"][0])), int(round(s["center_bev"][1]))
            txt = str(idx + 1)
            cv2.putText(canvas, txt, (max(2, cx - 6), max(14, cy + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, txt, (max(2, cx - 6), max(14, cy + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        for area in bev_res["areas"]:
            cx, cy = int(round(area["centroid_bev"][0])), int(round(area["centroid_bev"][1]))
            txt = f"+{area['spaces']}"
            cv2.putText(canvas, txt, (max(4, cx - 16), max(20, cy + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, txt, (max(4, cx - 16), max(20, cy + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def encode_jpeg_b64(img_bgr: np.ndarray, quality: int = 86) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Gagal encode JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def render_camera_overlay(
    res: dict,
    view_mode: str = "overlay",
    show_free: bool = True,
    show_motor: bool = True,
    show_roi: bool = True,
    show_badges: bool = True,
    separate_road: bool = True,
    show_white_lines: bool = True,
    opacity: float = 0.48,
) -> np.ndarray:
    img = res["img"]
    alpha = float(np.clip(opacity, 0.1, 0.85))
    active_bev = res["bev_result"] if separate_road else res["bev_result_raw"]

    # 'Video Asli' mode: pure original video/frame (no darkening, no ignore cuts, no motor/road/ROI shading)
    # with ONLY empty parking slot boxes & numbers overlaid!
    if view_mode == "original":
        orig = res.get("orig_img", img).copy()
        if not show_free:
            return orig
        u_map = (res.get("usable_orig") if separate_road else res.get("usable_raw_orig"))
        if u_map is None:
            u_map = res["usable_cam"] if separate_road else res["usable_raw_cam"]
        u_bool = u_map > 0
        color_layer = orig.copy()
        color_layer[u_bool] = (92, 224, 98)
        vis = cv2.addWeighted(color_layer, min(alpha, 0.42), orig, 1.0 - min(alpha, 0.42), 0)
        slots_orig = res.get("slot_polys_orig") if res.get("slot_polys_orig") is not None else res.get("slot_polys_cam")
        if separate_road and slots_orig:
            for sp in slots_orig:
                cv2.polylines(vis, [sp["poly"]], True, (125, 255, 145), 2, cv2.LINE_AA)
            if show_badges:
                for sp in slots_orig:
                    cx, cy = sp["center"]
                    txt = f"#{sp['num']}"
                    cv2.circle(vis, (cx, cy), 11, (12, 22, 16), -1, cv2.LINE_AA)
                    cv2.circle(vis, (cx, cy), 11, (125, 255, 145), 2, cv2.LINE_AA)
                    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
                    cv2.putText(vis, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cnts, _ = cv2.findContours(u_map.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (110, 255, 130), 2, cv2.LINE_AA)
            if show_badges and active_bev is not None and res["g"] is not None:
                H_inv = np.linalg.inv(res["g"]["H"])
                H_oi = res.get("H_orig_inv")
                for area in active_bev["areas"]:
                    pt = cv2.perspectiveTransform(np.float32(area["centroid_bev"]).reshape(1, 1, 2), H_inv)
                    if H_oi is not None:
                        pt = cv2.perspectiveTransform(pt, H_oi)
                    cx, cy = int(round(pt[0, 0][0])), int(round(pt[0, 0][1]))
                    txt = f"+{area['spaces']}"
                    cv2.circle(vis, (cx, cy), 15, (14, 20, 18), -1, cv2.LINE_AA)
                    cv2.circle(vis, (cx, cy), 15, (110, 255, 130), 2, cv2.LINE_AA)
                    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                    cv2.putText(vis, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
        return vis

    out = img.copy()
    roi_bool = res["roi_u8"] > 0
    mask = res["mask"]
    usable_map = res["usable_cam"] if separate_road else res["usable_raw_cam"]
    usable = usable_map > 0
    road_sel = (res["road_cam"] > 0) & roi_bool if separate_road else np.zeros_like(roi_bool)

    if show_roi:
        outside = ~roi_bool
        out[outside] = (out[outside].astype(np.float32) * 0.42).astype(np.uint8)

    color_layer = out.copy()
    if show_motor:
        motor_sel = (mask == MOTOR) & roi_bool
        color_layer[motor_sel] = (72, 78, 245)  # coral-red BGR
    if separate_road and road_sel.any():
        color_layer[road_sel] = (205, 128, 88)  # cool slate-blue BGR = JALAN / LORONG
    if show_free:
        free_sel = usable & roi_bool & (mask != MOTOR) & (~road_sel)
        color_layer[free_sel] = (92, 224, 98)   # vibrant emerald BGR = AREA PARKIR KOSONG

    vis = cv2.addWeighted(color_layer, alpha, out, 1.0 - alpha, 0)

    # Crisp contours / individual rigid motorcycle slot boxes
    if show_free:
        if separate_road and res.get("slot_polys_cam"):
            for sp in res["slot_polys_cam"]:
                cv2.polylines(vis, [sp["poly"]], True, (125, 255, 145), 2, cv2.LINE_AA)
        else:
            cnts, _ = cv2.findContours(usable_map.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (110, 255, 130), 2, cv2.LINE_AA)

    if show_white_lines and res["white_lines_cam"].any():
        wcnts, _ = cv2.findContours(res["white_lines_cam"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, wcnts, -1, (255, 255, 255), 2, cv2.LINE_AA)
    if show_white_lines and separate_road and res.get("cone_pts_cam"):
        for cx_c, cy_c in res["cone_pts_cam"]:
            cv2.circle(vis, (cx_c, cy_c), 10, (0, 145, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, "CONE", (cx_c - 18, max(14, cy_c - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 165, 255), 1, cv2.LINE_AA)

    if show_motor and res["yolo_mask"] is not None:
        ycnts, _ = cv2.findContours(res["yolo_mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, ycnts, -1, (250, 215, 70), 1, cv2.LINE_AA)

    if show_roi:
        rcnts, _ = cv2.findContours(res["roi_u8"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, rcnts, -1, (64, 210, 255), 2, cv2.LINE_AA)

    # Label JALAN at centroid of main driveway cluster so distinction is unmistakably clear
    if separate_road and road_sel.any():
        n_r, _, r_stats, r_cents = cv2.connectedComponentsWithStats(road_sel.astype(np.uint8))
        for cid in range(1, n_r):
            if r_stats[cid, cv2.CC_STAT_AREA] >= 3500:
                rx, ry = int(round(r_cents[cid][0])), int(round(r_cents[cid][1]))
                txt = "JALAN"
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                cv2.rectangle(vis, (rx - tw // 2 - 6, ry - th // 2 - 5), (rx + tw // 2 + 6, ry + th // 2 + 5), (22, 34, 48), -1)
                cv2.rectangle(vis, (rx - tw // 2 - 6, ry - th // 2 - 5), (rx + tw // 2 + 6, ry + th // 2 + 5), (210, 155, 110), 1)
                cv2.putText(vis, txt, (rx - tw // 2, ry + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 242, 250), 2, cv2.LINE_AA)

    # Per-slot rigid motorcycle badges projected onto camera view
    if show_badges and show_free and separate_road and res.get("slot_polys_cam"):
        for sp in res["slot_polys_cam"]:
            cx, cy = sp["center"]
            txt = f"#{sp['num']}"
            cv2.circle(vis, (cx, cy), 11, (12, 22, 16), -1, cv2.LINE_AA)
            cv2.circle(vis, (cx, cy), 11, (125, 255, 145), 2, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.putText(vis, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    elif show_badges and show_free and active_bev is not None and res["g"] is not None:
        H_inv = np.linalg.inv(res["g"]["H"])
        for area in active_bev["areas"]:
            pt = cv2.perspectiveTransform(np.float32(area["centroid_bev"]).reshape(1, 1, 2), H_inv)[0, 0]
            cx, cy = int(round(pt[0])), int(round(pt[1]))
            txt = f"+{area['spaces']}"
            cv2.circle(vis, (cx, cy), 15, (14, 20, 18), -1, cv2.LINE_AA)
            cv2.circle(vis, (cx, cy), 15, (110, 255, 130), 2, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            cv2.putText(vis, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    return vis


def handle_upload(raw_bytes: bytes, filename: str, roi_id: str) -> dict:
    suffix = Path(filename).suffix.lower()
    if suffix not in (".mp4", ".mov", ".avi", ".mkv", ".jpg", ".jpeg", ".png", ".webp"):
        raise ValueError("Format file tidak didukung. Gunakan MP4/MOV/AVI atau JPG/PNG.")

    frames_out = []
    duration_sec = 0.0
    g_ref = None
    kp_ref = d_ref = None
    sift = bf = clahe = None
    if roi_id != "full" and (P.REF_DIR / f"{roi_id}.jpg").exists():
        g_ref = P.load_frame(P.REF_DIR / f"{roi_id}.jpg")
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        sift = cv2.SIFT_create(nfeatures=2500)
        kp_ref, d_ref = sift.detectAndCompute(clahe.apply(cv2.cvtColor(g_ref, cv2.COLOR_BGR2GRAY)), None)
        bf = cv2.BFMatcher()

    def align_if_possible(img_bgr: np.ndarray, cached_H):
        img960 = cv2.resize(img_bgr, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA)
        if g_ref is None or d_ref is None:
            return img960, None, img960
        kp1, d1 = sift.detectAndCompute(clahe.apply(cv2.cvtColor(img960, cv2.COLOR_BGR2GRAY)), None)
        H_use = cached_H
        if d1 is not None:
            pairs = bf.knnMatch(d1, d_ref, k=2)
            good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
            if len(good) >= 12:
                src_p = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_p = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                H, inl = cv2.findHomography(src_p, dst_p, cv2.RANSAC, 4.0)
                if H is not None and inl is not None and int(inl.sum()) >= 35:
                    H_use = H
        if H_use is not None:
            return cv2.warpPerspective(img960, H_use, (SEG_W, SEG_H)), H_use.copy(), img960
        return img960, None, img960

    if suffix in (".jpg", ".jpeg", ".png", ".webp"):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("Gambar upload tidak bisa dibaca.")
        aligned, H_u, orig960 = align_if_possible(im, None)
        frames_out.append({
            "img": aligned,
            "orig_img": orig960,
            "H_align": H_u,
            "gt": None,
            "roi_id": roi_id,
            "label": filename,
            "inliers": 0,
        })
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        try:
            cap = cv2.VideoCapture(str(tmp_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                raise ValueError("Video upload tidak memiliki frame valid.")
            duration_sec = round(total / max(fps, 1.0), 1)
            secs = np.arange(0.0, duration_sec + 1e-6, VIDEO_STEP_SEC)[:60]
            indices = np.clip(np.round(secs * fps).astype(int), 0, total - 1)
            seen_u = set()
            last_H = None
            for sec_u, idx in zip(secs, indices):
                if int(idx) in seen_u:
                    continue
                seen_u.add(int(idx))
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, raw = cap.read()
                if not ok or raw is None:
                    continue
                aligned, last_H, orig960 = align_if_possible(raw, last_H)
                mm_u, ss_u = divmod(int(round(float(sec_u))), 60)
                frames_out.append({
                    "img": aligned,
                    "orig_img": orig960,
                    "H_align": last_H,
                    "gt": None,
                    "roi_id": roi_id,
                    "label": f"{mm_u:02d}:{ss_u:02d} (frame {idx})",
                    "inliers": 0,
                })
            cap.release()
        finally:
            tmp_path.unlink(missing_ok=True)

    if not frames_out:
        raise ValueError("Tidak ada frame yang berhasil diekstrak dari file.")

    uid = f"upload:{uuid.uuid4().hex[:8]}"
    with UPLOAD_LOCK:
        UPLOADED_SOURCES[uid] = {
            "filename": filename,
            "roi_id": roi_id,
            "frames": frames_out,
            "duration_sec": duration_sec,
        }
    return {"id": uid, "frameCount": len(frames_out), "durationSec": duration_sec}


class ParkingVideoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, fmt, *args):
        return  # Keep terminal clean

    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Filename, X-Roi-Id, ngrok-skip-browser-warning")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_cors_headers()
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def send_bytes(self, body: bytes, content_type: str, status: int = 200):
        self.send_response(status)
        self.send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj: dict, status: int = 200):
        self.send_bytes(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self):
        route = urlsplit(self.path)
        if not route.path.startswith("/api/"):
            super().do_GET()
            return
        try:
            q = parse_qs(route.query)
            if route.path == "/api/catalog":
                self.send_json(build_catalog())
                return
            if route.path == "/api/predict":
                source_id = q.get("source", [""])[0]
                frame_idx = int(q.get("frame", ["0"])[0])
                model_id = q.get("model", ["dl_ensemble"])[0]
                view_mode = q.get("view", ["overlay"])[0]
                show_free = q.get("free", ["1"])[0] == "1"
                show_motor = q.get("motor", ["1"])[0] == "1"
                show_roi = q.get("roi", ["1"])[0] == "1"
                show_badges = q.get("badges", ["1"])[0] == "1"
                separate_road = q.get("road", ["1"])[0] == "1"
                show_lines = q.get("lines", ["1"])[0] == "1"
                opacity = float(q.get("opacity", ["0.48"])[0])

                res = run_detection_cached(source_id, frame_idx, model_id)
                vis = render_camera_overlay(
                    res,
                    view_mode=view_mode,
                    show_free=show_free,
                    show_motor=show_motor,
                    show_roi=show_roi,
                    show_badges=show_badges,
                    separate_road=separate_road,
                    show_white_lines=show_lines,
                    opacity=opacity,
                )
                self.send_json({
                    "image": encode_jpeg_b64(vis, quality=86),
                    "bevImage": res["bev_b64"] if separate_road else res["bev_b64_raw"],
                    "freeSpaces": res["free_spaces"] if separate_road else res["free_spaces_raw"],
                    "freeSpacesRaw": res["free_spaces_raw"],
                    "motorCount": res["motor_count"],
                    "occupiedPercent": res["occupied_pct"] if separate_road else res["occupied_pct_raw"],
                    "roadPercent": res["road_pct"] if separate_road else 0.0,
                    "whiteLineCount": res["white_line_count"],
                    "floorEquiv": res["floor_equiv"] if separate_road else res["floor_equiv_raw"],
                    "roiEquiv": res["roi_equiv"] if separate_road else res["roi_equiv_raw"],
                    "latencyMs": res["latency_ms"],
                    "gtFreeSpaces": res["gt_free"],
                    "liveMiou": res["live_miou"],
                    "frameLabel": res["label"],
                    "stage2Model": res.get("stage2_model", "none"),
                    "temporalFrames": res.get("temporal_frames", 1),
                    "stripDecisions": res.get("strip_decisions", []),
                })
                return
            self.send_json({"error": "Endpoint tidak ditemukan."}, 404)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            return
        except Exception as err:
            self.send_json({"error": str(err)}, 500)

    def do_POST(self):
        route = urlsplit(self.path)
        if route.path != "/api/upload":
            self.send_json({"error": "Endpoint tidak ditemukan."}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 250 * 1024 * 1024:
                raise ValueError("Ukuran file maksimal 250 MB.")
            raw = self.rfile.read(length)
            filename = unquote(self.headers.get("X-Filename", "upload.mp4"))
            roi_id = self.headers.get("X-Roi-Id", "20261105_afternoon_dinda")
            meta = handle_upload(raw, filename, roi_id)
            self.send_json(meta, 200)
        except Exception as err:
            self.send_json({"error": str(err)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("PARKIR_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8768")))
    args = parser.parse_args()
    # Warm up PCD config, V4 Tuned XGBoost & Stage 2 Hybrid ML classifier on startup
    load_pcd_resources()
    load_ml_bundle("xgb_v4")
    S2.load_stage2_ml_bundle()
    with ThreadingHTTPServer((args.host, args.port), ParkingVideoHandler) as server:
        print(f"Smart Parking Video Detection UI: http://{args.host}:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
