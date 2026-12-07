"""Stage 2 Hybrid: Temporal Video Memory + ML BEV Strip Classifier for Road vs Parking Separation.

Architecture (camera-invariant, zero raw coordinate memorization):
  1. Temporal Video Memory: aggregates multi-frame BEV white-line stripe scores,
     static vs transient motorcycle occupancy maps, and traffic cone consensus
     across keyframes of the same video/camera session (gracefully degenerates
     to single-frame mode for standalone uploaded photos).
  2. Atomic BEV Strip Partitioning: partitions the BEV ROI width into atomic
     longitudinal strips bounded strictly by validated white painted lines and
     parked-motorcycle occupancy transitions (a strip NEVER straddles a white line).
  3. Camera-Invariant ML Strip Classifier: extracts 15 relative geometric &
     temporal features normalized by calibrated motorcycle length (`motor_len`)
     and predicts P(JALAN | strip) using a zero-leakage supervised ML model.
  4. Hard Geometric Guards: enforces painted white-line mutual exclusion between
     adjacent driveway & half-empty parking bay, plus traffic-cone bottom walkway.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np

FLOOR, MOTOR, IGNORE = 0, 1, 255

ROOT = Path(__file__).resolve().parents[1]
STAGE2_MODEL_PATH = ROOT / "results" / "stage2_hybrid" / "stage2_strip_ml.joblib"

FEATURE_NAMES = [
    "width_rel",
    "vis_floor_ratio",
    "vis_motor_occ",
    "temp_motor_occ",
    "temp_static_ratio",
    "temp_transient_ratio",
    "col_occ_p15",
    "col_occ_p85",
    "max_neighbor_occ",
    "min_neighbor_occ",
    "neighbor_occ_contrast",
    "n_framing_peaks",
    "is_roi_edge_strip",
    "paired_side_occ_advantage",
    "vertical_through_continuity",
]


def get_motor_len_bev(g: dict) -> float:
    mb = g["motor_bev"].astype(np.float32)
    _, (d1, d2), _ = cv2.minAreaRect(mb)
    return max(36.0, float(max(d1, d2)))


def compute_bev_white_response(
    img_bgr: np.ndarray,
    floor_bev: np.ndarray,
    g: dict,
) -> dict[str, Any]:
    """Compute LAB L-CLAHE vertical white-paint stripe response in BEV."""
    bev = cv2.warpPerspective(img_bgr, g["H"], g["size"])
    roi_bev = g["roi_bev"] > 0
    h, w_bev = roi_bev.shape

    lab_l = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)[:, :, 0]
    l_clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(lab_l).astype(np.float32)
    hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    v_chan = hsv[:, :, 2].astype(np.float32)

    k_d = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    near_floor = (cv2.dilate(floor_bev.astype(np.uint8), k_d) > 0) & roi_bev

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

    return {
        "bev": bev,
        "hsv": hsv,
        "near_floor": near_floor,
        "col_roi": col_roi,
        "col_score": col_score,
        "col_smooth": col_smooth,
        "white_lines_bev": white_lines_bev,
    }


def extract_validated_peaks(
    col_smooth: np.ndarray,
    white_lines_bev: np.ndarray,
    near_floor: np.ndarray,
    roi_bev: np.ndarray,
    motor_len: float,
) -> list[int]:
    """Detect zoom-adaptive validated vertical white boundary line peaks."""
    h, w_bev = roi_bev.shape
    col_roi = np.maximum(roi_bev.sum(axis=0).astype(np.float32), 1.0)
    valid_cols = col_roi >= max(90.0, 0.20 * h)
    thr = max(float(np.percentile(col_smooth[valid_cols], 85)) if valid_cols.any() else 1.2, 0.55)
    min_peak_dist = max(52, int(round(0.95 * motor_len)))

    peaks: list[int] = []
    for x in range(18, w_bev - 18):
        if not valid_cols[x]:
            continue
        if col_smooth[x] >= thr and col_smooth[x] == col_smooth[max(0, x - 12) : min(w_bev, x + 13)].max():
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
    return peaks


def detect_bottom_walkway_bev(
    bev: np.ndarray,
    hsv: np.ndarray,
    near_floor: np.ndarray,
    floor_bev: np.ndarray,
    motor_bev: np.ndarray,
    g: dict,
) -> tuple[int | None, list[tuple[float, float]]]:
    """Detect horizontal bottom walkway / road boundary via vivid traffic cones + bottom white line."""
    roi_bev = g["roi_bev"] > 0
    h, w_bev = roi_bev.shape
    gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    v_chan = hsv[:, :, 2].astype(np.float32)

    roi_ys = np.where(roi_bev.any(axis=1))[0]
    y_cone_line = None
    cone_pts_bev: list[tuple[float, float]] = []
    if len(roi_ys) == 0:
        return None, []

    y_min_roi, y_max_roi = int(roi_ys[0]), int(roi_ys[-1])
    roi_h = max(y_max_roi - y_min_roi, 1)
    y_search_start = y_min_roi + int(round(0.73 * roi_h))

    roi_dil = cv2.dilate(g["roi_bev"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0
    h_ch = hsv[:, :, 0]
    orange = (((h_ch <= 16) | (h_ch >= 174)) & (sat >= 110) & (v_chan >= 85) & roi_dil).astype(np.uint8)
    orange[:y_search_start, :] = 0
    orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n_o, o_lbl, o_stats, o_cents = cv2.connectedComponentsWithStats(orange)

    floor_dil = cv2.dilate(floor_bev.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))) > 0
    cone_y_tops = []
    for c in range(1, n_o):
        area = int(o_stats[c, cv2.CC_STAT_AREA])
        cw = int(o_stats[c, cv2.CC_STAT_WIDTH])
        ch = max(int(o_stats[c, cv2.CC_STAT_HEIGHT]), 1)
        aspect = cw / float(ch)
        if 40 <= area <= 1100 and 0.30 <= aspect <= 2.6:
            cx_o, cy_o = float(o_cents[c][0]), float(o_cents[c][1])
            ix, iy = int(np.clip(round(cx_o), 0, w_bev - 1)), int(np.clip(round(cy_o), 0, h - 1))
            blob_mask = o_lbl == c
            motor_overlap = float(motor_bev[blob_mask].mean()) if blob_mask.any() else 1.0
            if floor_dil[iy, ix] and motor_overlap < 0.72:
                cone_pts_bev.append((cx_o, cy_o))
                cone_y_tops.append(int(o_stats[c, cv2.CC_STAT_TOP]))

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
                ey = cand_y
                row_roi_all = np.maximum(roi_bev.sum(axis=1).astype(np.float32), 1.0)
                row_occ_all = motor_bev.sum(axis=1).astype(np.float32) / row_roi_all
                y_min_expand = max(y_search_start, cand_y - 34)
                while ey > y_min_expand and row_roi_all[ey - 1] > 40 and row_occ_all[ey - 1] < 0.36:
                    ey -= 1
                y_cone_line = ey
                break
    if y_cone_line is None:
        cone_pts_bev = []
    return y_cone_line, cone_pts_bev


def build_temporal_memory_from_frames(
    frames_imgs: list[np.ndarray],
    frames_masks: list[np.ndarray],
    g: dict,
) -> dict[str, Any]:
    """Aggregate temporal BEV motor occupancy, white-line consensus & cone stability across frames."""
    roi_bev = g["roi_bev"] > 0
    h, w_bev = roi_bev.shape
    motor_len = get_motor_len_bev(g)
    n = len(frames_imgs)
    if n == 0:
        raise ValueError("Empty frame list for temporal memory")

    motor_stack = []
    floor_stack = []
    col_smooth_stack = []
    white_union = np.zeros((h, w_bev), dtype=np.uint8)
    near_floor_union = np.zeros((h, w_bev), dtype=np.uint8)
    y_cones = []

    for img, mask in zip(frames_imgs, frames_masks):
        f_bev = (
            cv2.warpPerspective((mask == FLOOR).astype(np.uint8), g["H"], g["size"], flags=cv2.INTER_NEAREST)
            * g["roi_bev"]
        )
        m_bev = (
            cv2.warpPerspective((mask == MOTOR).astype(np.uint8), g["H"], g["size"], flags=cv2.INTER_NEAREST)
            * g["roi_bev"]
        )
        motor_stack.append(m_bev.astype(np.float32))
        floor_stack.append(f_bev.astype(np.float32))

        wr = compute_bev_white_response(img, f_bev, g)
        col_smooth_stack.append(wr["col_smooth"])
        white_union = np.maximum(white_union, wr["white_lines_bev"])
        near_floor_union = np.maximum(near_floor_union, wr["near_floor"].astype(np.uint8))

        yc, _ = detect_bottom_walkway_bev(wr["bev"], wr["hsv"], wr["near_floor"], f_bev, m_bev, g)
        if yc is not None:
            y_cones.append(int(yc))

    m_arr = np.stack(motor_stack, axis=0)
    f_arr = np.stack(floor_stack, axis=0)
    vis_arr = m_arr + f_arr
    temp_motor_mean = np.where(vis_arr.sum(axis=0) > 0, m_arr.sum(axis=0) / np.maximum(vis_arr.sum(axis=0), 1e-6), 0.0).astype(np.float32)
    temp_motor_std = m_arr.std(axis=0).astype(np.float32) if n >= 2 else np.zeros((h, w_bev), dtype=np.float32)
    temp_static_mask = ((temp_motor_mean >= 0.65) & roi_bev).astype(np.float32)

    # Temporal consensus white-line score (median across frames suppresses single-frame glare/occlusion)
    cs_arr = np.stack(col_smooth_stack, axis=0)
    col_smooth_med = np.median(cs_arr, axis=0).astype(np.float32)
    consensus_peaks = extract_validated_peaks(
        col_smooth_med,
        white_union,
        near_floor_union > 0,
        roi_bev,
        motor_len,
    )

    # Consensus bottom walkway if detected in >=40% of frames
    consensus_y_cone = None
    if y_cones and (len(y_cones) / float(n)) >= 0.40:
        consensus_y_cone = int(round(float(np.median(y_cones))))

    return {
        "n_frames": n,
        "temp_motor_mean": temp_motor_mean,
        "temp_motor_std": temp_motor_std,
        "temp_static_mask": temp_static_mask,
        "col_smooth_med": col_smooth_med,
        "white_union": white_union,
        "near_floor_union": near_floor_union > 0,
        "consensus_peaks": consensus_peaks,
        "consensus_y_cone": consensus_y_cone,
    }


def propose_atomic_bev_strips(
    floor_bev: np.ndarray,
    motor_bev: np.ndarray,
    roi_bev: np.ndarray,
    peaks: list[int],
    motor_len: float,
    temp_motor_mean: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Partition BEV x-axis into non-overlapping atomic strips that NEVER straddle a white line.

    Cut points combine:
      - Active ROI left & right bounds
      - Every validated painted white line peak
      - Open-corridor / parked-motorcycle wall transition boundaries (where occupancy crosses 0.48)
    """
    h, w_bev = roi_bev.shape
    roi_xs = np.where(roi_bev.any(axis=0))[0]
    if len(roi_xs) < 2:
        return []
    x_min_roi, x_max_roi = int(roi_xs[0]), int(roi_xs[-1]) + 1

    col_roi = np.maximum(roi_bev.sum(axis=0).astype(np.float32), 1.0)
    # Use temporal-blended occupancy profile for cleaner corridor boundary detection
    if temp_motor_mean is not None:
        occ_map = 0.55 * temp_motor_mean + 0.45 * motor_bev.astype(np.float32)
    else:
        occ_map = motor_bev.astype(np.float32)

    vis_col = np.maximum((floor_bev + motor_bev).sum(axis=0).astype(np.float32), 1.0)
    col_occ = np.where(
        (floor_bev + motor_bev).sum(axis=0) > 25,
        (occ_map * ((floor_bev + motor_bev) > 0)).sum(axis=0) / vis_col,
        motor_bev.sum(axis=0).astype(np.float32) / col_roi,
    )
    occ_sm = cv2.GaussianBlur(col_occ.reshape(1, -1), (13, 1), 0).ravel()

    min_road_w = max(20, int(round(0.36 * motor_len)))
    expand_cap = max(32, int(round(0.75 * motor_len)))
    max_one_side = int(round(1.25 * motor_len))

    cut_pts: set[int] = {x_min_roi, x_max_roi}
    for p in peaks:
        if x_min_roi + 10 < p < x_max_roi - 10:
            cut_pts.add(int(p))

    # Find open runs (occ_sm < 0.36) and expand to parked-bike walls (occ_sm < 0.48), snapping near peaks
    is_open = (occ_sm < 0.36) & (col_roi > 45)
    x = x_min_roi
    while x < x_max_roi:
        if not is_open[x]:
            x += 1
            continue
        x0 = x
        while x < x_max_roi and is_open[x]:
            x += 1
        x1 = x
        if (x1 - x0) < min_road_w:
            continue

        # Expand up to parked-motorcycle walls, snapping cleanly to framing peaks if close
        ex0, ex1 = x0, x1
        near_l = [p for p in peaks if abs(p - x0) <= 22]
        near_r = [p for p in peaks if abs(p - x1) <= 22]
        if near_l and near_r:
            l_stop = max(near_l)
            r_stop = min(near_r)
        else:
            l_stop, r_stop = x_min_roi, x_max_roi

        while ex0 > l_stop and (x0 - ex0) < expand_cap and col_roi[ex0 - 1] > 30 and occ_sm[ex0 - 1] < 0.48:
            ex0 -= 1
        while ex1 < r_stop and (ex1 - x1) < expand_cap and col_roi[ex1] > 30 and occ_sm[ex1] < 0.48:
            ex1 += 1

        # Snap ex0/ex1 to a peak if within 16px
        for p in peaks:
            if abs(ex0 - p) <= 16:
                ex0 = int(p)
            if abs(ex1 - p) <= 16:
                ex1 = int(p)

        # If a single interior peak splits a wide open band, cap open outer flank to 1.25*motor_len
        interior_pks = [p for p in peaks if (ex0 + 24) < p < (ex1 - 24)]
        if len(interior_pks) == 1:
            p_mid = interior_pks[0]
            if (p_mid - ex0) > max_one_side:
                cut_pts.add(int(p_mid - max_one_side))
            if (ex1 - p_mid) > max_one_side:
                cut_pts.add(int(p_mid + max_one_side))

        cut_pts.add(max(x_min_roi, min(x_max_roi, int(ex0))))
        cut_pts.add(max(x_min_roi, min(x_max_roi, int(ex1))))

    # Merge cuts that are too close (< 14 px), ALWAYS prioritizing peak cuts over soft cuts
    sorted_raw = sorted(cut_pts)
    peak_set = set(int(p) for p in peaks)
    merged: list[int] = []
    for c in sorted_raw:
        if not merged:
            merged.append(c)
        elif c - merged[-1] < 14:
            if c in peak_set and merged[-1] not in peak_set:
                merged[-1] = c
        else:
            merged.append(c)
    if merged[-1] != x_max_roi:
        if x_max_roi - merged[-1] < 14 and merged[-1] not in peak_set:
            merged[-1] = x_max_roi
        else:
            merged.append(x_max_roi)

    strips: list[dict[str, Any]] = []
    for a, b in zip(merged[:-1], merged[1:]):
        if (b - a) < 12:
            continue
        if int(roi_bev[:, a:b].sum()) < 350:
            continue
        strips.append({"x0": int(a), "x1": int(b)})
    return strips


def extract_strip_features(
    strips: list[dict[str, Any]],
    floor_bev: np.ndarray,
    motor_bev: np.ndarray,
    roi_bev: np.ndarray,
    peaks: list[int],
    motor_len: float,
    temp_motor_mean: np.ndarray | None = None,
    temp_motor_std: np.ndarray | None = None,
    temp_static_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 15 camera-invariant, zoom-invariant physical & temporal features for each atomic strip."""
    if not strips:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)

    h, w_bev = roi_bev.shape
    roi_xs = np.where(roi_bev.any(axis=0))[0]
    x_min_roi, x_max_roi = int(roi_xs[0]), int(roi_xs[-1]) + 1

    if temp_motor_mean is None:
        temp_motor_mean = motor_bev.astype(np.float32)
    if temp_motor_std is None:
        temp_motor_std = np.zeros((h, w_bev), dtype=np.float32)
    if temp_static_mask is None:
        temp_static_mask = (motor_bev > 0).astype(np.float32)

    vis_mask = ((floor_bev > 0) | (motor_bev > 0)) & roi_bev
    col_roi = np.maximum(roi_bev.sum(axis=0).astype(np.float32), 1.0)
    col_vis = vis_mask.sum(axis=0).astype(np.float32)
    col_temp_occ = np.where(
        col_vis > 20,
        (temp_motor_mean * vis_mask).sum(axis=0) / np.maximum(col_vis, 1.0),
        (temp_motor_mean * roi_bev).sum(axis=0) / col_roi,
    )
    col_temp_occ_sm = cv2.GaussianBlur(col_temp_occ.reshape(1, -1), (9, 1), 0).ravel()

    side_win = max(45, int(round(0.85 * motor_len)))

    # First pass: compute basic per-strip stats needed for paired-side white-line comparison
    basic = []
    for s in strips:
        a, b = s["x0"], s["x1"]
        fl = float(floor_bev[:, a:b].sum())
        mt = float(motor_bev[:, a:b].sum())
        vis = max(fl + mt, 1.0)
        vis_sel = vis_mask[:, a:b]
        if vis_sel.any():
            t_occ = float(temp_motor_mean[:, a:b][vis_sel].mean())
            t_stat = float(temp_static_mask[:, a:b][vis_sel].mean())
            t_trans = float((temp_motor_std[:, a:b][vis_sel] >= 0.22).mean())
        else:
            r_sel = roi_bev[:, a:b]
            t_occ = float(temp_motor_mean[:, a:b][r_sel].mean()) if r_sel.any() else 0.0
            t_stat = float(temp_static_mask[:, a:b][r_sel].mean()) if r_sel.any() else 0.0
            t_trans = 0.0
        basic.append({
            "vis_floor_ratio": fl / vis,
            "vis_motor_occ": mt / vis,
            "temp_motor_occ": t_occ,
            "temp_static_ratio": t_stat,
            "temp_transient_ratio": t_trans,
        })

    feats = np.zeros((len(strips), len(FEATURE_NAMES)), dtype=np.float32)
    for i, s in enumerate(strips):
        a, b = s["x0"], s["x1"]
        sw = max(b - a, 1)
        st = basic[i]

        width_rel = sw / float(motor_len)
        col_slice = col_temp_occ_sm[a:b]
        col_occ_p15 = float(np.percentile(col_slice, 15))
        col_occ_p85 = float(np.percentile(col_slice, 85))

        # Left and right neighbor occupancy (outside this strip)
        la0, la1 = max(x_min_roi, a - side_win), a
        ra0, ra1 = b, min(x_max_roi, b + side_win)
        left_occ = float(col_temp_occ_sm[la0:la1].mean()) if (la1 - la0) >= 12 else 0.0
        right_occ = float(col_temp_occ_sm[ra0:ra1].mean()) if (ra1 - ra0) >= 12 else 0.0
        max_nb_occ = max(left_occ, right_occ)
        min_nb_occ = min(left_occ, right_occ)
        nb_contrast = max_nb_occ - st["temp_motor_occ"]

        # Framing white lines near a and/or b
        has_l_peak = any(abs(p - a) <= 14 for p in peaks)
        has_r_peak = any(abs(p - b) <= 14 for p in peaks)
        n_framing_peaks = float(int(has_l_peak) + int(has_r_peak))

        is_roi_edge = 1.0 if (a <= x_min_roi + 22 or b >= x_max_roi - 22) else 0.0

        # Paired-side occupancy advantage across a shared framing white line with another open strip
        paired_adv = 0.0
        if has_r_peak and (i + 1) < len(strips):
            nb = basic[i + 1]
            nb_w_rel = (strips[i + 1]["x1"] - strips[i + 1]["x0"]) / float(motor_len)
            if nb["vis_floor_ratio"] >= 0.45 and st["vis_floor_ratio"] >= 0.45 and nb_w_rel >= 0.65 and width_rel >= 0.65:
                paired_adv = nb["temp_motor_occ"] - st["temp_motor_occ"]
        if has_l_peak and (i - 1) >= 0:
            nb = basic[i - 1]
            nb_w_rel = (strips[i - 1]["x1"] - strips[i - 1]["x0"]) / float(motor_len)
            if nb["vis_floor_ratio"] >= 0.45 and st["vis_floor_ratio"] >= 0.45 and nb_w_rel >= 0.65 and width_rel >= 0.65:
                adv_l = nb["temp_motor_occ"] - st["temp_motor_occ"]
                if abs(adv_l) > abs(paired_adv):
                    paired_adv = adv_l

        # Vertical through-corridor continuity: fraction of visible ROI rows with passable floor width
        row_vis = vis_mask[:, a:b].sum(axis=1)
        active_rows = row_vis >= max(10, int(0.30 * sw))
        if active_rows.any():
            row_fl = floor_bev[:, a:b].sum(axis=1)[active_rows]
            row_pass = row_fl >= max(14, int(0.38 * sw))
            vert_cont = float(row_pass.mean())
        else:
            vert_cont = 0.0

        feats[i] = [
            width_rel,
            st["vis_floor_ratio"],
            st["vis_motor_occ"],
            st["temp_motor_occ"],
            st["temp_static_ratio"],
            st["temp_transient_ratio"],
            col_occ_p15,
            col_occ_p85,
            max_nb_occ,
            min_nb_occ,
            nb_contrast,
            n_framing_peaks,
            is_roi_edge,
            paired_adv,
            vert_cont,
        ]
    return feats


@lru_cache(maxsize=1)
def load_stage2_ml_bundle(path: str = str(STAGE2_MODEL_PATH)) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    return joblib.load(p)


def predict_road_and_parking_hybrid(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    g: dict,
    temporal_mem: dict[str, Any] | None = None,
    ml_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full Stage 2 Hybrid (Temporal Video Memory + ML BEV Strip Classifier + Geometric Guards)."""
    roi_bev = g["roi_bev"] > 0
    h, w_bev = roi_bev.shape
    motor_len = get_motor_len_bev(g)

    floor_bev = (
        cv2.warpPerspective((mask_u8 == FLOOR).astype(np.uint8), g["H"], g["size"], flags=cv2.INTER_NEAREST)
        * g["roi_bev"]
    )
    motor_bev = (
        cv2.warpPerspective((mask_u8 == MOTOR).astype(np.uint8), g["H"], g["size"], flags=cv2.INTER_NEAREST)
        * g["roi_bev"]
    )

    wr = compute_bev_white_response(img_bgr, floor_bev, g)
    bev = wr["bev"]
    hsv = wr["hsv"]
    near_floor = wr["near_floor"]
    white_lines_bev = wr["white_lines_bev"]

    # 1. Temporal white-line consensus (when multi-frame video memory is available)
    n_temp = int(temporal_mem["n_frames"]) if temporal_mem is not None else 1
    if temporal_mem is not None and n_temp >= 2:
        col_smooth_fused = 0.40 * wr["col_smooth"] + 0.60 * temporal_mem["col_smooth_med"]
        wl_fused = np.maximum(white_lines_bev, temporal_mem["white_union"])
        nf_fused = near_floor | temporal_mem["near_floor_union"]
        peaks = extract_validated_peaks(col_smooth_fused, wl_fused, nf_fused, roi_bev, motor_len)
        # Ensure consensus peaks that are still close to valid floor are preserved
        if not peaks and temporal_mem["consensus_peaks"]:
            peaks = list(temporal_mem["consensus_peaks"])
        temp_mean = temporal_mem["temp_motor_mean"]
        temp_std = temporal_mem["temp_motor_std"]
        temp_stat = temporal_mem["temp_static_mask"]
    else:
        peaks = extract_validated_peaks(wr["col_smooth"], white_lines_bev, near_floor, roi_bev, motor_len)
        temp_mean = None
        temp_std = None
        temp_stat = None

    # 2. Propose atomic BEV strips & extract 15 camera-invariant features
    strips = propose_atomic_bev_strips(floor_bev, motor_bev, roi_bev, peaks, motor_len, temp_motor_mean=temp_mean)
    X_strips = extract_strip_features(
        strips,
        floor_bev,
        motor_bev,
        roi_bev,
        peaks,
        motor_len,
        temp_motor_mean=temp_mean,
        temp_motor_std=temp_std,
        temp_static_mask=temp_stat,
    )

    if ml_bundle is None:
        ml_bundle = load_stage2_ml_bundle()

    road_cols = np.zeros(w_bev, dtype=bool)
    strip_decisions: list[dict[str, Any]] = []
    model_name = "fallback_rule"

    if len(strips) > 0:
        if ml_bundle is not None:
            model = ml_bundle["model"]
            thr = float(ml_bundle["threshold"])
            model_name = str(ml_bundle.get("model_name", "Stage2-ML"))
            probs = model.predict_proba(X_strips)[:, 1]
            is_road_flags = [bool(p >= thr) for p in probs]
        else:
            # Clean fallback before model is trained
            probs = np.zeros(len(strips), dtype=np.float32)
            is_road_flags = []
            for idx_s, fvec in enumerate(X_strips):
                w_rel, v_fl, v_occ, t_occ, t_stat, _, _, _, max_nb, min_nb, _, n_pk, is_edge, p_adv, v_cont = fvec
                cond = (
                    (0.28 <= w_rel <= 2.65)
                    and (t_occ < 0.32)
                    and (v_cont >= 0.45 or is_edge > 0.5)
                    and (n_pk >= 1.0 or (max_nb > 0.38 and min_nb > 0.38) or is_edge > 0.5)
                    and (p_adv >= -0.02)
                )
                probs[idx_s] = 0.85 if cond else 0.15
                is_road_flags.append(bool(cond))

        # 3. Hard geometric invariant: two wide open strips separated by a single interior white line
        #    NEVER get swallowed BOTH into JALAN — only the strictly emptier driveway side stays JALAN!
        for i in range(len(strips) - 1):
            if is_road_flags[i] and is_road_flags[i + 1]:
                shared_boundary = strips[i]["x1"]
                if any(abs(p - shared_boundary) <= 14 for p in peaks):
                    w0 = (strips[i]["x1"] - strips[i]["x0"]) / motor_len
                    w1 = (strips[i + 1]["x1"] - strips[i + 1]["x0"]) / motor_len
                    fl0 = float(X_strips[i, 1])
                    fl1 = float(X_strips[i + 1, 1])
                    if w0 >= 0.68 and w1 >= 0.68 and fl0 >= 0.48 and fl1 >= 0.48:
                        # Keep the side with lower temporal motor occupancy (higher driveway probability)
                        occ0 = float(X_strips[i, 3])
                        occ1 = float(X_strips[i + 1, 3])
                        if occ0 <= occ1:
                            is_road_flags[i + 1] = False
                        else:
                            is_road_flags[i] = False

        # Physical sanity cap: a strip that is mostly filled with parked bikes (>0.55) cannot be JALAN
        for i, s in enumerate(strips):
            if float(X_strips[i, 2]) > 0.52 and float(X_strips[i, 3]) > 0.52:
                is_road_flags[i] = False
            if is_road_flags[i]:
                road_cols[s["x0"] : s["x1"]] = True
            strip_decisions.append({
                "x0": s["x0"],
                "x1": s["x1"],
                "prob_road": round(float(probs[i]), 3),
                "is_road": bool(is_road_flags[i]),
                "width_rel": round(float(X_strips[i, 0]), 2),
                "temp_occ": round(float(X_strips[i, 3]), 3),
                "vert_cont": round(float(X_strips[i, 14]), 2),
            })

    road_bev = np.zeros((h, w_bev), dtype=np.uint8)
    road_bev[:, road_cols] = 1

    # 4. Bottom horizontal walkway via traffic cones (+ temporal consensus if cone briefly occluded)
    y_cone_line, cone_pts_bev = detect_bottom_walkway_bev(bev, hsv, near_floor, floor_bev, motor_bev, g)
    if y_cone_line is None and temporal_mem is not None and temporal_mem.get("consensus_y_cone") is not None:
        cand_y = int(temporal_mem["consensus_y_cone"])
        below_roi = roi_bev[cand_y:, :]
        if below_roi.sum() >= 400 and (float(motor_bev[cand_y:, :].sum()) / float(below_roi.sum())) < 0.34:
            y_cone_line = cand_y

    if y_cone_line is not None:
        road_bev[y_cone_line:, :] = 1

    road_bev &= floor_bev
    parking_floor_bev = floor_bev & (1 - road_bev)

    return {
        "peaks": peaks,
        "white_lines_bev": white_lines_bev,
        "road_bev": road_bev,
        "parking_floor_bev": parking_floor_bev,
        "y_cone_line": y_cone_line,
        "cone_pts_bev": cone_pts_bev,
        "strip_decisions": strip_decisions,
        "temporal_frames": n_temp,
        "stage2_model": model_name,
    }
