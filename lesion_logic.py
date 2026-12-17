"""
lesion_logic.py

Converts seed-level RF-DETR-S detections inside a strawberry crop into
region-level bruise bounding boxes, confidence scores, and crop-to-full-frame
mapped coordinates.
"""

from typing import Optional

import numpy as np
import supervision as sv
from sklearn.cluster import DBSCAN

CLASSES_4 = ["dry_bruise", "flat_seed", "good", "wet_bruise"]
BOX_COLORS = {
    "wet_bruise": (255, 50, 90),
    "dry_bruise": (255, 165, 0),
}
STRAWBERRY_COLOR = (0, 210, 255)


def estimate_cluster_eps(
    det: sv.Detections,
    default_med_w: float = 29.45,
    eps_mult: float = 2.6,
    min_eps: float = 45.0,
    max_eps: float = 130.0,
) -> tuple[float, float]:
    """Estimate DBSCAN epsilon proportional to median detected seed width."""
    if len(det) >= 3:
        widths = det.xyxy[:, 2] - det.xyxy[:, 0]
        med_w = float(np.median(widths))
        eps = float(np.clip(eps_mult * med_w, min_eps, max_eps))
        return eps, med_w
    return eps_mult * default_med_w, default_med_w


def cluster_bruised_seeds(
    det: sv.Detections,
    img_w: int,
    img_h: int,
    eps: float = 76.57,
    seed_conf: float = 0.20,
    min_seeds: int = 3,
    min_sum_conf: float = 1.0,
    min_max_conf: float = 0.35,
    solo_conf: Optional[float] = 0.55,
    pad_px: float = 0.0,
    dbscan_min_samples: int = 2,
) -> tuple[list[dict], list[dict]]:
    """Cluster bruised seeds into clean lesion bounding boxes + class votes.

    Rules:
      - Filter detections to bruised seeds (`dry_bruise` / `wet_bruise`) >= `seed_conf`.
      - Cluster centers with `DBSCAN(eps, min_samples=2)` so wet & dry seeds in
        the same physical bruise form one cluster.
      - Emit an isolated single seed (`n_seeds == 1`) if `conf >= solo_conf`.
      - Emit a multi-seed cluster if either:
          (a) `n_seeds >= min_seeds` AND `sum_conf >= min_sum_conf` AND `max_conf >= min_max_conf`, OR
          (b) `solo_conf is not None` AND `max_conf >= solo_conf`.
    """
    if len(det) == 0:
        return [], []

    keep_seed = np.isin(det.class_id, [0, 3]) & (det.confidence >= seed_conf)
    if not keep_seed.any():
        return [], []

    b_xyxy = det.xyxy[keep_seed]
    b_conf = det.confidence[keep_seed]
    b_cls = [CLASSES_4[int(c)] for c in det.class_id[keep_seed]]
    pts = np.column_stack([
        (b_xyxy[:, 0] + b_xyxy[:, 2]) / 2.0,
        (b_xyxy[:, 1] + b_xyxy[:, 3]) / 2.0,
    ])

    seed_debug = [
        {
            "xyxy": [round(float(v), 1) for v in b_xyxy[i]],
            "cx": round(float(pts[i, 0]), 1),
            "cy": round(float(pts[i, 1]), 1),
            "cls": b_cls[i],
            "conf": round(float(b_conf[i]), 3),
        }
        for i in range(len(b_xyxy))
    ]

    labels = (
        DBSCAN(eps=eps, min_samples=dbscan_min_samples).fit_predict(pts)
        if len(pts) >= dbscan_min_samples
        else np.array([-1] * len(pts))
    )
    boxes: list[dict] = []

    def _emit_box(idx: np.ndarray, pred_cls: str) -> None:
        confs = b_conf[idx]
        wet_w = sum(float(b_conf[k]) for k in idx if b_cls[k] == "wet_bruise")
        dry_w = sum(float(b_conf[k]) for k in idx if b_cls[k] == "dry_bruise")
        union_conf = float(1.0 - np.prod(1.0 - np.clip(confs, 0.0, 0.999)))
        x1 = max(0, int(round(float(b_xyxy[idx, 0].min()) - pad_px)))
        y1 = max(0, int(round(float(b_xyxy[idx, 1].min()) - pad_px)))
        x2 = min(img_w, int(round(float(b_xyxy[idx, 2].max()) + pad_px)))
        y2 = min(img_h, int(round(float(b_xyxy[idx, 3].max()) + pad_px)))
        boxes.append({
            "cls": pred_cls,
            "xyxy_crop": [x1, y1, x2, y2],
            "n_seeds": int(len(idx)),
            "mean_conf": round(float(confs.mean()), 3),
            "max_conf": round(float(confs.max()), 3),
            "sum_conf": round(float(confs.sum()), 3),
            "union_conf": round(union_conf, 3),
            "wet_weight": round(wet_w, 3),
            "dry_weight": round(dry_w, 3),
        })

    for cid in sorted(set(labels)):
        if cid == -1:
            if solo_conf is not None:
                for k in np.where(labels == -1)[0]:
                    if float(b_conf[k]) >= solo_conf:
                        _emit_box(np.array([k]), b_cls[k])
            continue

        idx = np.where(labels == cid)[0]
        confs = b_conf[idx]
        n_seeds = len(idx)
        sum_conf = float(confs.sum())
        max_conf = float(confs.max())
        passes_cluster = n_seeds >= min_seeds and sum_conf >= min_sum_conf and max_conf >= min_max_conf
        passes_solo = solo_conf is not None and max_conf >= solo_conf
        if not (passes_cluster or passes_solo):
            continue

        wet_w = sum(float(b_conf[k]) for k in idx if b_cls[k] == "wet_bruise")
        dry_w = sum(float(b_conf[k]) for k in idx if b_cls[k] == "dry_bruise")
        _emit_box(idx, "wet_bruise" if wet_w >= dry_w else "dry_bruise")

    return boxes, seed_debug


def map_boxes_to_full_frame(lesions: list[dict], crop_xyxy: list[int], strawberry_idx: int) -> list[dict]:
    """Attach full-frame coordinates (`xyxy_full`) and strawberry index to each lesion."""
    cx1, cy1, _, _ = crop_xyxy
    mapped = []
    for box in lesions:
        lx1, ly1, lx2, ly2 = box["xyxy_crop"]
        item = dict(box)
        item["strawberry_id"] = strawberry_idx
        item["xyxy_full"] = [cx1 + lx1, cy1 + ly1, cx1 + lx2, cy1 + ly2]
        mapped.append(item)
    return mapped
