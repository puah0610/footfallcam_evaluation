from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# 1. Synthetic FootfallCam Badge Template & Verification

def make_badge_template(w: int = 15, h: int = 7, angle_deg: float = 0.0, blur_sigma: float = 0.45) -> np.ndarray:
    """Create a synthetic interior template of the FootfallCam 'Ш' staff tag.

    Canonical upright orientation (angle_deg = 0):
      - Bright white background
      - Dark horizontal backbone along top edge
      - 3 dark vertical slots separated by 4 bright vertical bars
      - Bright horizontal bar along bottom edge

    Because the template covers ONLY the badge interior (no outer shirt border),
    zero-mean normalized cross-correlation (ZNCC) is invariant to whether the
    staff wears a white, black, green, or any colored shirt.
    """
    scale = 8
    W, H = w * scale, h * scale
    canvas = np.full((H, W), 255.0, dtype=np.float32)

    # 7 alternating columns across width: [B0, D0, B1, D1, B2, D2, B3]
    edges = np.linspace(0.02 * W, 0.98 * W, 8)
    # Dark horizontal backbone across the 3 dark slots near the top
    canvas[int(0.04 * H):int(0.28 * H), int(edges[1]):int(edges[6])] = 0.0
    # 3 dark vertical prongs extending downward
    for d_idx in (1, 3, 5):
        canvas[int(0.04 * H):int(0.84 * H), int(edges[d_idx]):int(edges[d_idx + 1])] = 0.0

    tpl = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0:
        tpl = cv2.GaussianBlur(tpl, (3, 3), blur_sigma)

    if abs(angle_deg) > 0.1:
        pad = max(w, h)
        mean_val = float(tpl.mean())
        padded = np.pad(tpl, pad, mode="constant", constant_values=mean_val)
        M = cv2.getRotationMatrix2D((padded.shape[1] / 2.0, padded.shape[0] / 2.0), angle_deg, 1.0)
        rot = cv2.warpAffine(
            padded, M, (padded.shape[1], padded.shape[0]),
            flags=cv2.INTER_LINEAR, borderValue=mean_val,
        )
        pts = np.array([[pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]], dtype=np.float32)
        pts_r = cv2.transform(pts[None, :, :], M)[0]
        x1 = max(0, int(np.floor(pts_r[:, 0].min())))
        y1 = max(0, int(np.floor(pts_r[:, 1].min())))
        x2 = min(rot.shape[1], int(np.ceil(pts_r[:, 0].max())))
        y2 = min(rot.shape[0], int(np.ceil(pts_r[:, 1].max())))
        tpl = rot[y1:y2, x1:x2]

    return tpl.astype(np.float32)


@dataclass
class BadgeHit:
    cx: float
    cy: float
    tw: int
    th: int
    angle: float
    zncc: float
    comb: float
    iso: float
    tb_polarity: float
    valley_depth: float
    std: float
    n_valleys: int
    score: float


class BadgeDetector:
    """Two-stage shirt-color-invariant, rotation-invariant badge detector.

    Stage 1: Multi-scale, multi-angle ZNCC template proposal strictly inside
             each moving foreground mask.
    Stage 2: Rotated canonical-patch geometric verification checking:
             - 4-peak / 3-valley horizontal comb correlation (detrended)
             - Exact dark-valley count (== 3)
             - Vertical isolation (stripes terminate above & below the badge)
             - Backbone polarity (dark top edge vs bright bottom edge)
             - Real physical intensity contrast (rejects flat-cloth noise)
    """

    def __init__(
        self,
        scales: Tuple[Tuple[int, int], ...] = ((13, 6), (15, 7)),
        angle_step: int = 20,
        zncc_proposal_thresh: float = 0.42,
        min_std: float = 12.0,
        min_comb: float = 0.65,
        min_iso: float = 1.35,
        min_iso_lr: float = 1.25,
        min_lr_std_ratio: float = 1.15,
        min_tb: float = 0.45,
        min_valley_depth: float = 14.0,
    ) -> None:
        self.scales = scales
        self.zncc_proposal_thresh = zncc_proposal_thresh
        self.min_std = min_std
        self.min_comb = min_comb
        self.min_iso = min_iso
        self.min_iso_lr = min_iso_lr
        self.min_lr_std_ratio = min_lr_std_ratio
        self.min_tb = min_tb
        self.min_valley_depth = min_valley_depth

        self.angles = list(range(0, 360, angle_step))
        self.bank: List[Tuple[int, int, int, np.ndarray]] = []
        for tw, th in self.scales:
            for ang in self.angles:
                self.bank.append((tw, th, ang, make_badge_template(tw, th, float(ang))))

        # Precompute normalized 4-peak / 3-valley cosine reference per width
        self._comb_refs: Dict[int, np.ndarray] = {}
        self._detrend_x: Dict[int, np.ndarray] = {}
        for tw, _ in self.scales:
            u = np.linspace(0.0, 1.0, tw, dtype=np.float32)
            ref = np.cos(6.0 * np.pi * u)
            ref = (ref - ref.mean()) / (ref.std() + 1e-6)
            self._comb_refs[tw] = ref
            self._detrend_x[tw] = np.linspace(-1.0, 1.0, tw, dtype=np.float32)

        # Group templates by exact rotated (tw_r, th_r) so boxFilter runs ONCE per shape
        self._shape_groups: Dict[Tuple[int, int], List[Tuple[int, int, int, np.ndarray]]] = {}
        for tw, th, ang, tpl in self.bank:
            key = (int(tpl.shape[1]), int(tpl.shape[0]))
            self._shape_groups.setdefault(key, []).append((tw, th, ang, tpl))

        self._nms_kernel = np.ones((7, 7), np.uint8)

    def _verify_candidate(
        self, gray: np.ndarray, cx: float, cy: float, ang: float, tw: int, th: int, zncc: float
    ) -> Optional[BadgeHit]:
        # Un-rotate patch so matched template becomes canonical upright (0 deg)
        M = cv2.getRotationMatrix2D((cx, cy), -ang, 1.0)
        cw, ch = tw + 16, th + 14
        M[0, 2] += cw / 2.0 - cx
        M[1, 2] += ch / 2.0 - cy
        patch = cv2.warpAffine(gray, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        x0, x1 = 8, 8 + tw
        y0, y1 = 7, 7 + th
        inner = patch[y0:y1, x0:x1]
        std_in = float(inner.std())
        if std_in < self.min_std:
            return None

        # Stripe rows (exclude top backbone and extreme bottom edge)
        r0 = max(1, int(0.28 * th))
        r1 = max(r0 + 2, int(0.84 * th))
        mid = inner[r0:r1, :]
        prof = mid.mean(axis=0)

        # Linear detrending to remove fisheye shading / uneven lighting
        xs = self._detrend_x[tw]
        slope = float(np.dot(xs, prof - prof.mean()) / (np.dot(xs, xs) + 1e-6))
        prof_dt = prof - (prof.mean() + slope * xs)
        p_std = float(prof_dt.std())
        if p_std < 4.5:
            return None
        prof_n = prof_dt / p_std

        comb = float(np.dot(prof_n, self._comb_refs[tw]) / tw)
        if comb < self.min_comb:
            return None

        valley_depth = float(np.percentile(prof_dt, 85) - np.percentile(prof_dt, 15))
        if valley_depth < self.min_valley_depth:
            return None

        # Count distinct dark valleys inside the smoothed normalized profile
        p_s = np.convolve(prof_n, [0.15, 0.70, 0.15], mode="same")
        n_val = sum(
            1 for i in range(1, tw - 1)
            if p_s[i] < p_s[i - 1] and p_s[i] < p_s[i + 1] and p_s[i] < -0.18
        )
        if n_val != 3:
            return None

        # 4-sided isolation: badge must be surrounded by uniform cloth on top, bottom, LEFT, and RIGHT.
        # Rejects slatted chairs/blinds (top/bottom fail) AND striped/zebra shirts (left/right fail).
        above = patch[max(0, y0 - 5):max(1, y0 - 1), x0:x1]
        below = patch[min(ch - 1, y1 + 1):min(ch, y1 + 5), x0:x1]
        left = patch[y0:y1, max(0, x0 - 6):max(1, x0 - 1)]
        right = patch[y0:y1, min(cw - 1, x1 + 1):min(cw, x1 + 6)]
        gx_in = float(np.abs(np.diff(mid, axis=1)).mean())
        gx_ab = float(np.abs(np.diff(above, axis=1)).mean()) if above.shape[1] > 1 else 0.0
        gx_bl = float(np.abs(np.diff(below, axis=1)).mean()) if below.shape[1] > 1 else 0.0
        gx_lt = float(np.abs(np.diff(left, axis=1)).mean()) if left.shape[1] > 1 else 0.0
        gx_rt = float(np.abs(np.diff(right, axis=1)).mean()) if right.shape[1] > 1 else 0.0
        iso = gx_in / (max(gx_ab, gx_bl) + 3.0)
        if iso < self.min_iso:
            return None
        iso_lr = gx_in / (max(gx_lt, gx_rt) + 3.0)
        if iso_lr < self.min_iso_lr:
            return None
        std_mid = float(mid.std())
        std_lr = max(float(left.std()), float(right.std()))
        if std_mid / (std_lr + 4.0) < self.min_lr_std_ratio:
            return None

        # Backbone polarity: in canonical upright, top is darker than bottom
        top_m = float(inner[:max(1, int(0.30 * th)), 1:-1].mean())
        bot_m = float(inner[int(0.75 * th):, 1:-1].mean())
        tb = (bot_m - top_m) / (std_in + 1e-6)
        if tb < self.min_tb:
            return None

        score = (
            0.45 * comb
            + 0.25 * max(0.0, min(1.0, zncc))
            + 0.15 * min(1.0, iso / 3.0)
            + 0.15 * min(1.0, tb / 2.0)
        )
        return BadgeHit(
            cx=cx, cy=cy, tw=tw, th=th, angle=float(ang),
            zncc=zncc, comb=comb, iso=iso, tb_polarity=tb,
            valley_depth=valley_depth, std=std_in, n_valleys=n_val, score=score,
        )

    def detect_in_mask(
        self,
        gray: np.ndarray,
        fg_mask: np.ndarray,
        bbox: Tuple[int, int, int, int],
        motion_mask: Optional[np.ndarray] = None,
    ) -> Optional[BadgeHit]:
        """Search inside one foreground blob's bounding box for the best verified staff badge."""
        H, W = gray.shape
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(W, x2)
        y2 = min(H, y2)
        if x2 - x1 < 20 or y2 - y1 < 20:
            return None

        roi = gray[y1:y2, x1:x2]
        m_roi = fg_mask[y1:y2, x1:x2].astype(np.float32)
        if motion_mask is not None:
            mot_roi = motion_mask[y1:y2, x1:x2].astype(np.float32)
            # Fast early exit: if no pixel in the blob actually moved recently, skip it
            if float(mot_roi.sum()) < 25.0:
                return None
            search_roi = m_roi * mot_roi
        else:
            search_roi = m_roi

        # Compute integral-style ROI moments ONCE per unique rotated template shape
        roi_sq = roi * roi
        candidates: List[Tuple[float, float, float, int, int, int]] = []

        for (tw_r, th_r), group in self._shape_groups.items():
            if roi.shape[0] < th_r + 2 or roi.shape[1] < tw_r + 2:
                continue
            m_cov = cv2.boxFilter(search_roi, -1, (tw_r, th_r), anchor=(0, 0), normalize=True)
            mean = cv2.boxFilter(roi, -1, (tw_r, th_r), anchor=(0, 0), normalize=True)
            sq = cv2.boxFilter(roi_sq, -1, (tw_r, th_r), anchor=(0, 0), normalize=True)
            std = np.sqrt(np.maximum(0.0, sq - mean * mean))
            min_cov = 0.72 if motion_mask is not None else 0.80
            base_valid = (m_cov >= min_cov) & (std >= self.min_std)
            if not np.any(base_valid):
                continue

            for tw, th, ang, tpl in group:
                res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                rh, rw = res.shape
                valid = base_valid[:rh, :rw] & (res >= self.zncc_proposal_thresh)
                if not np.any(valid):
                    continue

                res_v = np.where(valid, res, -1.0)
                dil = cv2.dilate(res_v, self._nms_kernel)
                peaks = np.argwhere((res_v == dil) & valid)
                if len(peaks) == 0:
                    continue

                vals = res_v[peaks[:, 0], peaks[:, 1]]
                top_idx = np.argsort(vals)[::-1][:3]
                for idx in top_idx:
                    py, px = int(peaks[idx, 0]), int(peaks[idx, 1])
                    cx = float(x1 + px) + tw_r / 2.0
                    cy = float(y1 + py) + th_r / 2.0
                    candidates.append((float(vals[idx]), cx, cy, tw, th, ang))

        if not candidates:
            return None

        # Sort proposals by ZNCC and verify top candidates with fine angle refinement
        candidates.sort(key=lambda c: c[0], reverse=True)
        best: Optional[BadgeHit] = None
        checked_pts: List[Tuple[float, float]] = []
        for zncc, cx, cy, tw, th, ang in candidates[:24]:
            same_spot = any((cx - ox) ** 2 + (cy - oy) ** 2 < 16.0 for ox, oy in checked_pts)
            if same_spot and best is not None and (cx - best.cx) ** 2 + (cy - best.cy) ** 2 < 25.0:
                continue
            for da in (-10.0, 0.0, 10.0):
                hit = self._verify_candidate(gray, cx, cy, ang + da, tw, th, zncc)
                if hit is not None and (best is None or hit.score > best.score):
                    best = hit
            checked_pts.append((cx, cy))

        return best


# 2. Robust Background Model & Foreground Person Proposals

def build_median_background(video_path: Path, max_samples: int = 40) -> Tuple[np.ndarray, float]:
    """Compute a robust temporal median background while ignoring dark/flicker frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max_samples)
    samples = []
    brightness = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            samples.append(frame)
            brightness.append(float(frame.mean()))
        idx += 1
    cap.release()

    if not samples:
        raise RuntimeError(f"No readable frames in {video_path}")

    med_b = float(np.median(brightness))
    clean = [s for s, b in zip(samples, brightness) if abs(b - med_b) < 35.0]
    if len(clean) < 5:
        clean = samples

    bg = np.median(np.stack(clean, axis=0).astype(np.float32), axis=0).astype(np.uint8)
    return bg, med_b


@dataclass
class Blob:
    cx: float
    cy: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    area: int
    mask_label: int


def extract_foreground_blobs(
    frame: np.ndarray,
    bg_f: np.ndarray,
    motion_mask: Optional[np.ndarray] = None,
    diff_thresh: float = 34.0,
    min_area: int = 1100,
    max_area: int = 45000,
    med_brightness: float = 128.0,
) -> Tuple[Optional[np.ndarray], List[Blob], bool]:
    """Segment moving person blobs. Returns (labels_map, blobs, is_flicker_frame).

    When ``motion_mask`` is supplied, static foreground regions (such as a jacket
    left on a chair or a stationary seated person) are excluded so they cannot
    merge with or steal the track from a walking person passing nearby.
    """
    # Detect global flicker / corrupted splice frames (e.g., black flash)
    if abs(float(frame.mean()) - med_brightness) > 40.0:
        return None, [], True

    diff = np.linalg.norm(frame.astype(np.float32) - bg_f, axis=2)
    fg_frac = float((diff > diff_thresh).mean())
    if fg_frac > 0.50:
        return None, [], True

    mask = (diff > diff_thresh).astype(np.uint8)
    if motion_mask is not None:
        mask = mask & motion_mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    blobs: List[Blob] = []
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        blobs.append(Blob(cx=cx, cy=cy, bbox=(x, y, x + w, y + h), area=area, mask_label=lbl))

    return labels, blobs, False


# 3. Multi-Object Tracker & Temporal Staff Consensus

@dataclass
class TrackRecord:
    frame_idx: int
    cx: float
    cy: float
    bbox: Tuple[int, int, int, int]
    area: int
    tag_hit: Optional[BadgeHit] = None


@dataclass
class Tracklet:
    track_id: int
    records: List[TrackRecord] = field(default_factory=list)
    missed: int = 0
    vx: float = 0.0
    vy: float = 0.0

    @property
    def last(self) -> TrackRecord:
        return self.records[-1]

    @property
    def tag_spread(self) -> float:
        hits = self.tag_hits
        if len(hits) < 2:
            return 0.0
        xs = [h.cx for _, h in hits]
        ys = [h.cy for _, h in hits]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys))

    @property
    def is_staff(self) -> bool:
        hits = [r.tag_hit for r in self.records if r.tag_hit is not None]
        if len(hits) == 0:
            return False
        # Belt-and-suspenders: require the detected badge itself to move across frames
        # (never accept static striped clutter or frozen seated shirt patterns)
        if self.tag_spread < 18.0:
            return False
        if len(hits) >= 3:
            return True
        strong = [h for h in hits if h.comb >= 0.78 and h.iso >= 1.8 and h.tb_polarity >= 0.8]
        return len(strong) >= 2

    @property
    def tag_hits(self) -> List[Tuple[int, BadgeHit]]:
        return [(r.frame_idx, r.tag_hit) for r in self.records if r.tag_hit is not None]

    def predicted_pos(self) -> Tuple[float, float]:
        dt = self.missed + 1
        return self.last.cx + self.vx * dt, self.last.cy + self.vy * dt

    def update(self, rec: TrackRecord) -> None:
        if self.records:
            df = max(1, rec.frame_idx - self.last.frame_idx)
            inst_vx = (rec.cx - self.last.cx) / df
            inst_vy = (rec.cy - self.last.cy) / df
            # Smooth velocity update (EMA)
            self.vx = 0.5 * self.vx + 0.5 * inst_vx
            self.vy = 0.5 * self.vy + 0.5 * inst_vy
        self.records.append(rec)
        self.missed = 0


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(1, ua)


class SimpleTracker:
    """Lightweight velocity-predicted centroid + IoU tracker."""

    def __init__(self, max_dist: float = 95.0, max_age: int = 8) -> None:
        self.max_dist = max_dist
        self.max_age = max_age
        self.next_id = 1
        self.active: List[Tracklet] = []
        self.finished: List[Tracklet] = []

    def step(self, frame_idx: int, blobs: List[Blob], hits: List[Optional[BadgeHit]]) -> None:
        # Build pairwise cost matrix between active tracks and detections
        unmatched_tracks = set(range(len(self.active)))
        unmatched_blobs = set(range(len(blobs)))

        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(self.active):
            px, py = tr.predicted_pos()
            speed = math.hypot(tr.vx, tr.vy)
            # When a track is actively moving, let velocity prediction lead rather than
            # letting a static overlapping blob steal the ID via IoU bonus.
            iou_weight = 25.0 if speed >= 2.0 else 50.0
            prev_area = tr.last.area
            for bi, bl in enumerate(blobs):
                dist = math.hypot(bl.cx - px, bl.cy - py)
                iou = bbox_iou(tr.last.bbox, bl.bbox)
                if dist <= self.max_dist or iou >= 0.15:
                    area_penalty = 25.0 if bl.area < 0.30 * prev_area else 0.0
                    cost = dist - iou_weight * iou + area_penalty
                    pairs.append((cost, ti, bi))

        pairs.sort(key=lambda p: p[0])
        for _cost, ti, bi in pairs:
            if ti in unmatched_tracks and bi in unmatched_blobs:
                bl = blobs[bi]
                self.active[ti].update(
                    TrackRecord(frame_idx=frame_idx, cx=bl.cx, cy=bl.cy, bbox=bl.bbox, area=bl.area, tag_hit=hits[bi])
                )
                unmatched_tracks.remove(ti)
                unmatched_blobs.remove(bi)

        # Age unmatched tracks
        still_active: List[Tracklet] = []
        for ti, tr in enumerate(self.active):
            if ti in unmatched_tracks:
                tr.missed += 1
            if tr.missed <= self.max_age:
                still_active.append(tr)
            else:
                self.finished.append(tr)
        self.active = still_active

        # Spawn new tracks for unmatched detections
        for bi in sorted(unmatched_blobs):
            bl = blobs[bi]
            tr = Tracklet(track_id=self.next_id)
            self.next_id += 1
            tr.update(
                TrackRecord(frame_idx=frame_idx, cx=bl.cx, cy=bl.cy, bbox=bl.bbox, area=bl.area, tag_hit=hits[bi])
            )
            self.active.append(tr)

    def all_tracklets(self) -> List[Tracklet]:
        return self.finished + self.active


# 4. Helper Utilities

def compress_ranges(indices: List[int], max_gap: int = 0) -> List[Tuple[int, int]]:
    if not indices:
        return []
    s = sorted(set(indices))
    ranges: List[Tuple[int, int]] = []
    start = prev = s[0]
    for idx in s[1:]:
        if idx - prev <= max_gap + 1:
            prev = idx
        else:
            ranges.append((start, prev))
            start = prev = idx
    ranges.append((start, prev))
    return ranges


def run_pipeline(
    video_path: Path,
    output_dir: Path,
    save_video: bool = False,
    diff_thresh: float = 34.0,
    min_comb: float = 0.65,
    angle_step: int = 15,
    verbose: bool = True,
) -> dict:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if verbose:
        print(f"[1/4] Building robust temporal median background for {video_path.name} ({width}x{height}, {fps:.2f} FPS, ~{reported_frames} frames)...", flush=True)
    bg_u8, med_brightness = build_median_background(video_path)
    bg_f = bg_u8.astype(np.float32)

    detector = BadgeDetector(angle_step=angle_step, min_comb=min_comb)
    tracker = SimpleTracker(max_dist=130.0, max_age=12)

    if verbose:
        print(f"[2/4] Running motion-segmented foreground + badge detection ({len(detector.bank)} templates) + tracking...", flush=True)

    cap = cv2.VideoCapture(str(video_path))
    flicker_frames: List[int] = []
    gray_history: List[np.ndarray] = []
    motion_open = np.ones((3, 3), np.uint8)
    motion_dilate = np.ones((7, 7), np.uint8)
    frame_idx = 0
    total_blobs_seen = 0
    blobs_scanned = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Temporal motion mask against frame t-4 (or oldest available) to exclude
        # static desks, chairs, jackets left on chairs, and stationary seated people
        # so they never merge with or steal tracks from a walking person.
        if gray_history:
            ref_gray = gray_history[0]
            diff_t = np.abs(gray - ref_gray)
            motion_mask = (diff_t > 14.0).astype(np.uint8)
            motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, motion_open)
            motion_mask = cv2.dilate(motion_mask, motion_dilate)
        else:
            motion_mask = None

        labels, blobs, is_flicker = extract_foreground_blobs(
            frame, bg_f, motion_mask=motion_mask, diff_thresh=diff_thresh, med_brightness=med_brightness
        )
        if is_flicker:
            flicker_frames.append(frame_idx)
            tracker.step(frame_idx, [], [])
        else:
            hits: List[Optional[BadgeHit]] = []
            for bl in blobs:
                total_blobs_seen += 1
                fg_mask = (labels == bl.mask_label).astype(np.uint8)
                blobs_scanned += 1
                hit = detector.detect_in_mask(gray, fg_mask, bl.bbox, motion_mask=motion_mask)
                hits.append(hit)

            gray_history.append(gray)
            if len(gray_history) > 4:
                gray_history.pop(0)
            tracker.step(frame_idx, blobs, hits)
        frame_idx += 1
        if verbose and frame_idx % 200 == 0:
            print(f"      Processed {frame_idx}/{reported_frames} frames ({time.perf_counter() - t0:.1f}s, scanned {blobs_scanned}/{total_blobs_seen} blobs)...", flush=True)
    cap.release()
    total_frames = frame_idx

    # Step 3: Promote tracklets with temporal badge consensus -> STAFF
    all_tracks = tracker.all_tracklets()
    staff_tracks = [tr for tr in all_tracks if tr.is_staff]

    # Map frame_idx -> best staff observation
    frame_map: Dict[int, dict] = {}
    for tr in staff_tracks:
        for rec in tr.records:
            h = rec.tag_hit
            existing = frame_map.get(rec.frame_idx)
            # If multiple staff tracklets overlap a frame, prefer the one with a direct tag hit
            if existing is None or (h is not None and not existing["tag_visible"]) or (
                h is not None and existing["tag_visible"] and h.score > existing["tag_score"]
            ):
                frame_map[rec.frame_idx] = {
                    "frame": rec.frame_idx,
                    "time_s": round(rec.frame_idx / fps, 3),
                    "staff_present": 1,
                    "track_id": tr.track_id,
                    "staff_x": round(rec.cx, 1),
                    "staff_y": round(rec.cy, 1),
                    "bbox_x1": rec.bbox[0],
                    "bbox_y1": rec.bbox[1],
                    "bbox_x2": rec.bbox[2],
                    "bbox_y2": rec.bbox[3],
                    "tag_visible": 1 if h is not None else 0,
                    "tag_x": round(h.cx, 1) if h else "",
                    "tag_y": round(h.cy, 1) if h else "",
                    "tag_score": round(h.score, 3) if h else "",
                    "tag_comb": round(h.comb, 3) if h else "",
                    "tag_angle": round(h.angle, 1) if h else "",
                }

    # Write per-frame CSV
    csv_path = output_dir / "detections.csv"
    fieldnames = [
        "frame", "time_s", "staff_present", "track_id",
        "staff_x", "staff_y", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "tag_visible", "tag_x", "tag_y", "tag_score", "tag_comb", "tag_angle",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(total_frames):
            if idx in frame_map:
                writer.writerow(frame_map[idx])
            else:
                writer.writerow({
                    "frame": idx, "time_s": round(idx / fps, 3), "staff_present": 0,
                    "track_id": "", "staff_x": "", "staff_y": "",
                    "bbox_x1": "", "bbox_y1": "", "bbox_x2": "", "bbox_y2": "",
                    "tag_visible": 0, "tag_x": "", "tag_y": "",
                    "tag_score": "", "tag_comb": "", "tag_angle": "",
                })

    present_frames = sorted(frame_map.keys())
    tag_visible_frames = sorted(k for k, v in frame_map.items() if v["tag_visible"] == 1)
    present_ranges = compress_ranges(present_frames, max_gap=0)
    tag_ranges = compress_ranges(tag_visible_frames, max_gap=0)

    # Also build tracklet summary table
    track_summary = []
    for tr in sorted(staff_tracks, key=lambda t: t.records[0].frame_idx):
        hits = tr.tag_hits
        track_summary.append({
            "track_id": tr.track_id,
            "start_frame": tr.records[0].frame_idx,
            "end_frame": tr.records[-1].frame_idx,
            "n_frames": len(tr.records),
            "n_tag_hits": len(hits),
            "mean_comb": round(float(np.mean([h.comb for _, h in hits])), 3),
            "max_comb": round(float(np.max([h.comb for _, h in hits])), 3),
            "sample_hit_frames": [fi for fi, _ in hits[:8]],
        })

    # Also inspect non-staff tracklets that had <=1 stray hit (diagnostics)
    rejected_with_hits = []
    for tr in all_tracks:
        if not tr.is_staff and tr.tag_hits:
            rejected_with_hits.append({
                "track_id": tr.track_id,
                "start_frame": tr.records[0].frame_idx,
                "end_frame": tr.records[-1].frame_idx,
                "n_frames": len(tr.records),
                "n_tag_hits": len(tr.tag_hits),
                "hit_frames": [fi for fi, _ in tr.tag_hits],
                "hit_combs": [round(h.comb, 3) for _, h in tr.tag_hits],
            })

    runtime_s = time.perf_counter() - t0
    summary = {
        "video": str(video_path),
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration_s": round(total_frames / fps, 2),
        "flicker_frames_skipped": flicker_frames,
        "total_tracklets": len(all_tracks),
        "staff_tracklets": len(staff_tracks),
        "staff_present_frame_count": len(present_frames),
        "tag_visible_frame_count": len(tag_visible_frames),
        "staff_present_ranges": present_ranges,
        "tag_visible_ranges": tag_ranges,
        "tracklet_summary": track_summary,
        "rejected_tracklets_with_stray_hits": rejected_with_hits,
        "runtime_s": round(runtime_s, 2),
        "effective_fps": round(total_frames / max(1e-6, runtime_s), 2),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Step 4 (optional): Annotated output video
    if save_video:
        if verbose:
            print("[3/4] Rendering annotated output video...")
        out_vid = output_dir / f"annotated_{video_path.stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_vid), fourcc, fps, (width, height))
        cap = cv2.VideoCapture(str(video_path))
        trail: List[Tuple[int, int]] = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            info = frame_map.get(idx)
            if info is not None:
                x1, y1, x2, y2 = info["bbox_x1"], info["bbox_y1"], info["bbox_x2"], info["bbox_y2"]
                sx, sy = int(round(info["staff_x"])), int(round(info["staff_y"]))
                trail.append((sx, sy))
                if len(trail) > 45:
                    trail.pop(0)
                # Draw recent trajectory trail
                for j in range(1, len(trail)):
                    cv2.line(frame, trail[j - 1], trail[j], (0, 220, 255), 2)
                color = (0, 255, 0) if info["tag_visible"] else (0, 200, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (sx, sy), 5, color, -1)
                label = f"STAFF T{info['track_id']} ({sx},{sy})"
                if info["tag_visible"]:
                    tx, ty = int(round(info["tag_x"])), int(round(info["tag_y"]))
                    cv2.rectangle(frame, (tx - 10, ty - 6), (tx + 10, ty + 6), (255, 0, 255), 2)
                    label += f" [TAG comb={info['tag_comb']:.2f}]"
                else:
                    label += " [TRACKED]"
                cv2.putText(frame, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
                cv2.putText(frame, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
                status = f"F{idx:04d} | {idx/fps:5.2f}s | STAFF PRESENT"
                s_color = (0, 255, 0)
            else:
                if len(trail) > 0:
                    trail.clear()
                status = f"F{idx:04d} | {idx/fps:5.2f}s | NO STAFF"
                s_color = (200, 200, 200)
            cv2.rectangle(frame, (0, 0), (420, 32), (0, 0, 0), -1)
            cv2.putText(frame, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, s_color, 2)
            writer.write(frame)
            idx += 1
        cap.release()
        writer.release()

    if verbose:
        print(f"[4/4] Done in {runtime_s:.1f}s ({total_frames / max(1e-6, runtime_s):.1f} FPS)!")
        print(f"      Staff present frames : {len(present_frames)} / {total_frames} in {len(present_ranges)} range(s)")
        print(f"      Direct tag-visible   : {len(tag_visible_frames)} frames in {len(tag_ranges)} range(s)")
        print(f"      Flicker frames skip  : {flicker_frames}")
        print(f"      CSV                  : {csv_path}")
        print(f"      Summary JSON         : {summary_path}")
        print("\nStaff Tracklets:")
        for ts in track_summary:
            print(
                f"  T{ts['track_id']:02d}: F{ts['start_frame']:04d}-F{ts['end_frame']:04d} "
                f"({ts['n_frames']:3d} frames, {ts['n_tag_hits']:2d} tag hits, "
                f"comb mean={ts['mean_comb']:.3f} max={ts['max_comb']:.3f})"
            )
        if rejected_with_hits:
            print("\nRejected tracklets with stray single hits (suppressed by temporal consensus):")
            for r in rejected_with_hits:
                print(
                    f"  T{r['track_id']:02d}: F{r['start_frame']:04d}-F{r['end_frame']:04d} "
                    f"({r['n_frames']:3d} frames, {r['n_tag_hits']} hit(s) at {r['hit_frames']} comb={r['hit_combs']})"
                )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="FootfallCam Staff Identification & Tracking")
    parser.add_argument("video", type=Path, help="Path to input video file (e.g. sample.mp4)")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Directory for outputs")
    parser.add_argument("--save-video", action="store_true", help="Render annotated MP4 video")
    parser.add_argument("--diff-thresh", type=float, default=34.0, help="Foreground Euclidean color diff threshold")
    parser.add_argument("--min-comb", type=float, default=0.65, help="Minimum 3-slot comb correlation")
    parser.add_argument("--angle-step", type=int, default=20, help="Rotation step in degrees (0..360)")
    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        output_dir=args.output_dir,
        save_video=args.save_video,
        diff_thresh=args.diff_thresh,
        min_comb=args.min_comb,
        angle_step=args.angle_step,
    )


if __name__ == "__main__":
    main()
