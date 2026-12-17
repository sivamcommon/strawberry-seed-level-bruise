"""
pipeline.py

Two-phase strawberry bruise inference pipeline for Jetson / edge deployment:
  Phase 1: YOLO strawberry segmentation/detection -> tight ROI crop(s)
  Phase 2: RF-DETR-S seed detection + DBSCAN bruised-seed clustering + high-conf
           solo-seed rule -> full-frame lesion bounding boxes + confidence scores.
"""

import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import rfdetr
import supervision as sv
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from lesion_logic import (
    BOX_COLORS,
    STRAWBERRY_COLOR,
    cluster_bruised_seeds,
    estimate_cluster_eps,
    map_boxes_to_full_frame,
)


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "arial.ttf",
        "DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_detections(
    pil_img: Image.Image,
    strawberries: list[dict],
    lesions: list[dict],
    *,
    coord_key: str = "xyxy_full",
    draw_strawberry_box: bool = True,
    show_seed_count: bool = True,
    conf_key: str = "mean_conf",
) -> Image.Image:
    """Draw strawberry ROI boxes and bruise lesion boxes with confidence scores."""
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    W, H = canvas.size
    line_w = max(3, int(round(min(W, H) / 260)))
    font_sz = max(14, int(round(min(W, H) / 48)))
    font = _load_font(font_sz)

    def _draw_tag(x1: int, y1: int, text: str, bg_color: tuple[int, int, int]) -> None:
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 8)
        draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=bg_color)
        draw.text((x1 + 4, ty + 2), text, fill=(255, 255, 255), font=font)

    if draw_strawberry_box:
        for s in strawberries:
            sx1, sy1, sx2, sy2 = s["crop_xyxy"]
            draw.rectangle([sx1, sy1, sx2, sy2], outline=STRAWBERRY_COLOR, width=max(2, line_w - 1))
            _draw_tag(sx1, sy1, f"strawberry {s['conf']:.2f}", (0, 145, 190))

    for box in lesions:
        x1, y1, x2, y2 = box[coord_key]
        col = BOX_COLORS[box["cls"]]
        draw.rectangle([x1, y1, x2, y2], outline=col, width=line_w)
        score = box[conf_key]
        tag = f"{box['cls']} {score:.2f} ({box['n_seeds']}s)" if show_seed_count else f"{box['cls']} {score:.2f}"
        _draw_tag(x1, y1, tag, col)

    return canvas


class StrawberryBruisePipeline:
    """End-to-end Phase 1 (Strawberry crop) -> Phase 2 (RF-DETR seed -> bruise box) pipeline."""

    def __init__(
        self,
        seg_weights: str | Path,
        rf_weights: str | Path,
        *,
        seg_conf: float = 0.30,
        seg_iou: float = 0.45,
        seg_imgsz: int = 640,
        crop_pad: int = 12,
        det_conf: float = 0.15,
        nms_iou: float = 0.50,
        seed_conf: float = 0.20,
        min_seeds: int = 3,
        min_sum_conf: float = 1.0,
        min_max_conf: float = 0.35,
        solo_conf: Optional[float] = 0.55,
        eps_mult: float = 2.6,
        fixed_eps: Optional[float] = None,
        optimize_rfdetr: bool = True,
        fp16: bool = False,
    ):
        self.seg_model = YOLO(str(seg_weights))
        base_rf = rfdetr.RFDETRSmall(pretrain_weights=str(rf_weights), num_classes=4)
        self.rf_predictor = base_rf
        if optimize_rfdetr:
            try:
                dtype = "float16" if fp16 else "float32"
                self.rf_predictor = base_rf.inference(compile=True, batch_size=1, dtype=dtype)
            except Exception as exc:
                warnings.warn(f"RF-DETR .inference() optimization fell back to eager model: {exc}")
                self.rf_predictor = base_rf

        self.seg_conf = seg_conf
        self.seg_iou = seg_iou
        self.seg_imgsz = seg_imgsz
        self.crop_pad = crop_pad
        self.det_conf = det_conf
        self.nms_iou = nms_iou
        self.seed_conf = seed_conf
        self.min_seeds = min_seeds
        self.min_sum_conf = min_sum_conf
        self.min_max_conf = min_max_conf
        self.solo_conf = solo_conf
        self.eps_mult = eps_mult
        self.fixed_eps = fixed_eps

    def _detect_seeds(self, crop_img: Image.Image) -> sv.Detections:
        d_rf = self.rf_predictor.predict(crop_img, threshold=self.det_conf)
        if len(d_rf) == 0:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=d_rf.xyxy.astype(np.float32),
            confidence=d_rf.confidence.astype(np.float32),
            class_id=(d_rf.class_id.astype(int) - 1),
        ).with_nms(threshold=self.nms_iou, class_agnostic=True)

    def predict_image(
        self,
        pil_img: Image.Image,
        *,
        return_crops: bool = False,
        draw_strawberry_box: bool = True,
        show_seed_count: bool = True,
        conf_key: str = "mean_conf",
    ) -> dict:
        """Run Phase 1 -> Crop -> Phase 2 -> Remap boxes onto full frame."""
        W, H = pil_img.size

        # Phase 1: strawberry detection / segmentation
        t0 = time.perf_counter()
        seg_res = self.seg_model.predict(
            pil_img, imgsz=self.seg_imgsz, conf=self.seg_conf, iou=self.seg_iou, verbose=False
        )[0]
        t_phase1 = (time.perf_counter() - t0) * 1000.0

        strawberries: list[dict] = []
        all_lesions: list[dict] = []
        crop_outputs: list[dict] = []

        t_phase2_start = time.perf_counter()
        if seg_res.boxes is not None and len(seg_res.boxes) > 0:
            xyxys = seg_res.boxes.xyxy.cpu().numpy()
            confs = seg_res.boxes.conf.cpu().numpy()
            order = np.argsort(-confs)  # highest confidence strawberry first

            for s_idx, raw_i in enumerate(order):
                x1, y1, x2, y2 = xyxys[raw_i]
                cx1 = max(0, int(round(float(x1))) - self.crop_pad)
                cy1 = max(0, int(round(float(y1))) - self.crop_pad)
                cx2 = min(W, int(round(float(x2))) + self.crop_pad)
                cy2 = min(H, int(round(float(y2))) + self.crop_pad)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue

                crop_xyxy = [cx1, cy1, cx2, cy2]
                crop_img = pil_img.crop((cx1, cy1, cx2, cy2))

                # Phase 2: seed detection + lesion clustering inside crop
                det = self._detect_seeds(crop_img)
                if self.fixed_eps is not None:
                    eps = float(self.fixed_eps)
                    med_w = round(eps / self.eps_mult, 2)
                else:
                    eps, med_w = estimate_cluster_eps(det, eps_mult=self.eps_mult)

                lesions_crop, _ = cluster_bruised_seeds(
                    det,
                    crop_img.width,
                    crop_img.height,
                    eps=eps,
                    seed_conf=self.seed_conf,
                    min_seeds=self.min_seeds,
                    min_sum_conf=self.min_sum_conf,
                    min_max_conf=self.min_max_conf,
                    solo_conf=self.solo_conf,
                )
                lesions_mapped = map_boxes_to_full_frame(lesions_crop, crop_xyxy, s_idx)
                all_lesions.extend(lesions_mapped)

                strawberries.append({
                    "strawberry_id": s_idx,
                    "conf": round(float(confs[raw_i]), 3),
                    "crop_xyxy": crop_xyxy,
                    "crop_size": [crop_img.width, crop_img.height],
                    "n_seeds_detected": int(len(det)),
                    "eps_px": round(eps, 2),
                    "med_seed_w_px": round(med_w, 2),
                    "n_lesions": len(lesions_mapped),
                })

                if return_crops:
                    ann_crop = draw_detections(
                        crop_img,
                        [],
                        lesions_mapped,
                        coord_key="xyxy_crop",
                        draw_strawberry_box=False,
                        show_seed_count=show_seed_count,
                        conf_key=conf_key,
                    )
                    crop_outputs.append({
                        "strawberry_id": s_idx,
                        "crop_image": crop_img,
                        "annotated_crop": ann_crop,
                        "lesions": lesions_mapped,
                    })

        t_phase2 = (time.perf_counter() - t_phase2_start) * 1000.0
        annotated_full = draw_detections(
            pil_img,
            strawberries,
            all_lesions,
            coord_key="xyxy_full",
            draw_strawberry_box=draw_strawberry_box,
            show_seed_count=show_seed_count,
            conf_key=conf_key,
        )

        return {
            "image_size": [W, H],
            "timing_ms": {
                "phase1_ms": round(t_phase1, 2),
                "phase2_ms": round(t_phase2, 2),
                "total_ms": round(t_phase1 + t_phase2, 2),
            },
            "strawberries": strawberries,
            "lesions": all_lesions,
            "annotated_image": annotated_full,
            "crops": crop_outputs,
        }
