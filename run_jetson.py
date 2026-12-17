"""
run_jetson.py

CLI runner for testing the 2-phase Strawberry -> Bruise Lesion pipeline on Jetson
or desktop: supports a single image, folder of images, video file, webcam index,
or RTSP camera stream.
"""

import argparse
import json
from pathlib import Path

from PIL import Image

from pipeline import StrawberryBruisePipeline

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args():
    bundle_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run 2-phase Strawberry -> Bruise Box pipeline.")
    parser.add_argument("--source", required=True, help="Image file, folder, video path, camera index ('0'), or RTSP URL")
    parser.add_argument("--out-dir", default=str(bundle_dir / "outputs"), help="Output directory")
    parser.add_argument("--seg-weights", default=str(bundle_dir / "models" / "strawberry_seg.pt"))
    parser.add_argument("--rf-weights", default=str(bundle_dir / "models" / "rf-deter-s-batch-1-2.pt"))
    parser.add_argument("--seg-conf", type=float, default=0.30)
    parser.add_argument("--crop-pad", type=int, default=12)
    parser.add_argument("--det-conf", type=float, default=0.15)
    parser.add_argument("--seed-conf", type=float, default=0.20)
    parser.add_argument("--min-seeds", type=int, default=3)
    parser.add_argument("--min-sum-conf", type=float, default=1.0)
    parser.add_argument("--min-max-conf", type=float, default=0.35)
    parser.add_argument("--solo-conf", type=float, default=0.55, help="Single high-conf seed threshold (<0 disables)")
    parser.add_argument("--fixed-eps", type=float, default=None, help="Fixed DBSCAN eps in px (default: auto 2.6x seed width)")
    parser.add_argument("--conf-key", choices=["mean_conf", "union_conf", "max_conf"], default="mean_conf")
    parser.add_argument("--no-optimize", action="store_true", help="Skip RF-DETR .inference() graph compilation")
    parser.add_argument("--fp16", action="store_true", help="Use FP16 snapshot for RF-DETR .inference()")
    parser.add_argument("--no-strawberry-box", action="store_true")
    parser.add_argument("--hide-seed-count", action="store_true")
    parser.add_argument("--save-crops", action="store_true", help="Save individual annotated Phase 1 crops")
    parser.add_argument("--save-json", action="store_true", help="Save per-image JSON predictions")
    parser.add_argument("--show", action="store_true", help="Display live window during video/camera run (requires OpenCV)")
    return parser.parse_args()


def _save_image_result(res: dict, stem: str, out_dir: Path, save_crops: bool, save_json: bool) -> None:
    res["annotated_image"].save(out_dir / f"{stem}_pred.jpg", quality=95)
    if save_crops and res["crops"]:
        crops_dir = out_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        for c in res["crops"]:
            c["annotated_crop"].save(crops_dir / f"{stem}_s{c['strawberry_id']}.jpg", quality=95)
    if save_json:
        payload = {
            "image": stem,
            "image_size": res["image_size"],
            "timing_ms": res["timing_ms"],
            "strawberries": res["strawberries"],
            "lesions": res["lesions"],
        }
        (out_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_video_stream(pipe: StrawberryBruisePipeline, source: str, out_dir: Path, args) -> None:
    import cv2

    cap_src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/camera source: {source}")

    writer = None
    out_video = out_dir / "stream_pred.mp4"
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    frame_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            res = pipe.predict_image(
                pil_img,
                return_crops=False,
                draw_strawberry_box=not args.no_strawberry_box,
                show_seed_count=not args.hide_seed_count,
                conf_key=args.conf_key,
            )
            out_bgr = cv2.cvtColor(np.asarray(res["annotated_image"]), cv2.COLOR_RGB2BGR)
            if writer is None:
                h, w = out_bgr.shape[:2]
                writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(out_bgr)

            if frame_idx % 10 == 0:
                print(
                    f"[frame {frame_idx}] berries={len(res['strawberries'])} "
                    f"lesions={len(res['lesions'])} time={res['timing_ms']['total_ms']:.1f}ms"
                )
            if args.show:
                cv2.imshow("Strawberry Bruise Pipeline", out_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    print(f"Saved annotated stream video to: {out_video}")


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    solo_conf = None if args.solo_conf < 0 else args.solo_conf
    pipe = StrawberryBruisePipeline(
        args.seg_weights,
        args.rf_weights,
        seg_conf=args.seg_conf,
        crop_pad=args.crop_pad,
        det_conf=args.det_conf,
        seed_conf=args.seed_conf,
        min_seeds=args.min_seeds,
        min_sum_conf=args.min_sum_conf,
        min_max_conf=args.min_max_conf,
        solo_conf=solo_conf,
        fixed_eps=args.fixed_eps,
        optimize_rfdetr=not args.no_optimize,
        fp16=args.fp16,
    )

    src_str = args.source
    src_path = Path(src_str)
    is_stream = src_str.isdigit() or src_str.startswith(("rtsp://", "http://", "https://")) or src_path.suffix.lower() in VIDEO_EXTS
    if is_stream:
        global np
        import numpy as np
        _run_video_stream(pipe, src_str, out_dir, args)
        return

    if src_path.is_dir():
        img_paths = sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    elif src_path.is_file():
        img_paths = [src_path]
    else:
        raise FileNotFoundError(f"Source not found: {src_str}")

    summary = []
    for ip in img_paths:
        pil_img = Image.open(ip).convert("RGB")
        res = pipe.predict_image(
            pil_img,
            return_crops=args.save_crops,
            draw_strawberry_box=not args.no_strawberry_box,
            show_seed_count=not args.hide_seed_count,
            conf_key=args.conf_key,
        )
        _save_image_result(res, ip.stem, out_dir, args.save_crops, args.save_json)
        print(
            f"{ip.name}: berries={len(res['strawberries'])} | lesions={len(res['lesions'])} "
            f"| p1={res['timing_ms']['phase1_ms']:.1f}ms p2={res['timing_ms']['phase2_ms']:.1f}ms "
            f"| boxes={[(b['cls'], b[args.conf_key], b['n_seeds']) for b in res['lesions']]}"
        )
        summary.append({
            "image": ip.name,
            "timing_ms": res["timing_ms"],
            "strawberries": res["strawberries"],
            "lesions": res["lesions"],
        })

    if args.save_json:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done. Processed {len(img_paths)} image(s) -> {out_dir}")


if __name__ == "__main__":
    main()
