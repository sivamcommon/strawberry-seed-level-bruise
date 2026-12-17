"""
run_jetson.py

CLI runner for testing the 2-phase Strawberry -> Bruise Lesion pipeline on Jetson
or desktop: supports a single image, folder of images, video file, USB webcam
(`0` or `/dev/video0`), Jetson CSI camera (`csi:0` or `--csi`), or RTSP stream,
with optional headless browser MJPEG preview (`--web-port`) for remote SSH use.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from pipeline import StrawberryBruisePipeline

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


class _MjpegFrameHub:
    """Thread-safe latest-frame holder for live HTTP MJPEG streaming."""

    def __init__(self):
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._stopped = False

    def publish(self, jpeg_bytes: bytes) -> None:
        with self._cond:
            self._jpeg = jpeg_bytes
            self._seq += 1
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def wait_next(self, last_seq: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        with self._cond:
            if not self._stopped and self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._seq, self._jpeg


def _start_web_preview(hub: _MjpegFrameHub, host: str, port: int) -> ThreadingHTTPServer:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/":
                html = (
                    "<html><head><title>Strawberry Bruise Live</title>"
                    "<style>body{margin:0;background:#111;display:flex;justify-content:center;"
                    "align-items:center;height:100vh}img{max-width:100%;max-height:100%}</style>"
                    "</head><body><img src='/stream.mjpg'></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                seq = 0
                try:
                    while True:
                        seq, frame_jpg = hub.wait_next(seq)
                        if frame_jpg is None:
                            break
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(frame_jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(frame_jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            self.send_error(404)

    server = ThreadingHTTPServer((host, port), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


def parse_args():
    bundle_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run 2-phase Strawberry -> Bruise Box pipeline.")
    parser.add_argument(
        "--source",
        required=True,
        help="Image, folder, video, USB index ('0' or '/dev/video0'), Jetson CSI ('csi:0'), or RTSP URL",
    )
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
    parser.add_argument("--save-json", action="store_true", help="Save per-image/stream JSON predictions")
    parser.add_argument("--csi", action="store_true", help="Open --source sensor index via Jetson GStreamer nvarguscamerasrc")
    parser.add_argument("--cam-width", type=int, default=1920, help="Requested USB/CSI camera capture width")
    parser.add_argument("--cam-height", type=int, default=1080, help="Requested USB/CSI camera capture height")
    parser.add_argument("--cam-fps", type=int, default=30, help="Requested camera FPS")
    parser.add_argument("--fourcc", default="MJPG", help="USB camera codec (e.g. MJPG, YUYV, or empty to skip)")
    parser.add_argument("--save-video", action="store_true", help="Record annotated stream to stream_pred.mp4")
    parser.add_argument("--save-snapshots", action="store_true", help="Save camera frame JPEGs whenever a bruise is detected")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop stream after N frames (0 = run until quit/EOF)")
    parser.add_argument("--web-port", type=int, default=0, help="Serve live MJPEG preview on http://0.0.0.0:<port>/")
    parser.add_argument("--show", action="store_true", help="Display OpenCV window (requires local desktop/X11)")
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


def _open_capture(source: str, args, cv2):
    is_csi = args.csi or source.startswith("csi:")
    if is_csi:
        sensor_id = source.split(":", 1)[1] if source.startswith("csi:") else (source if source.isdigit() else "0")
        gst = (
            f"nvarguscamerasrc sensor-id={sensor_id} ! "
            f"video/x-raw(memory:NVMM), width=(int){args.cam_width}, height=(int){args.cam_height}, "
            f"framerate=(fraction){args.cam_fps}/1 ! "
            "nvvidconv ! video/x-raw, format=(string)BGRx ! videoconvert ! "
            "video/x-raw, format=(string)BGR ! appsink drop=1"
        )
        return cv2.VideoCapture(gst, cv2.CAP_GSTREAMER), True

    is_usb_cam = source.isdigit() or source.startswith("/dev/video")
    cap_src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if is_usb_cam and cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if args.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc[:4]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)
        cap.set(cv2.CAP_PROP_FPS, args.cam_fps)
    return cap, (is_usb_cam or source.startswith(("rtsp://", "http://", "https://")))


def _run_video_stream(pipe: StrawberryBruisePipeline, source: str, out_dir: Path, args) -> None:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (cv2) is required for camera/video streams. Install with `pip install opencv-python` "
            "or use the system OpenCV preinstalled in JetPack."
        ) from exc

    cap, is_live_cam = _open_capture(source, args, cv2)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/camera source: {source}")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    print(f"Stream opened: {source} ({actual_w}x{actual_h} @ {actual_fps:.1f} FPS, live={is_live_cam})")

    hub = _MjpegFrameHub() if args.web_port > 0 else None
    web_srv = _start_web_preview(hub, "0.0.0.0", args.web_port) if hub else None
    if web_srv is not None:
        print(
            f"Live MJPEG preview serving at http://0.0.0.0:{args.web_port}/ "
            f"(over SSH run: ssh -L {args.web_port}:localhost:{args.web_port} <jetson_user>@<jetson_ip>)"
        )

    writer = None
    out_video = out_dir / "stream_pred.mp4"
    snap_dir = out_dir / "snapshots"
    if args.save_snapshots:
        snap_dir.mkdir(parents=True, exist_ok=True)

    frame_idx = 0
    stream_logs = []
    try:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok:
                break

            t_loop = time.perf_counter()
            pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            res = pipe.predict_image(
                pil_img,
                return_crops=False,
                draw_strawberry_box=not args.no_strawberry_box,
                show_seed_count=not args.hide_seed_count,
                conf_key=args.conf_key,
            )
            out_bgr = cv2.cvtColor(np.asarray(res["annotated_image"]), cv2.COLOR_RGB2BGR)
            loop_ms = (time.perf_counter() - t_loop) * 1000.0
            fps_now = 1000.0 / max(1e-3, loop_ms)

            h, w = out_bgr.shape[:2]
            hud = (
                f"FPS: {fps_now:.1f} | P1: {res['timing_ms']['phase1_ms']:.0f}ms "
                f"P2: {res['timing_ms']['phase2_ms']:.0f}ms | "
                f"Berries: {len(res['strawberries'])} Lesions: {len(res['lesions'])}"
            )
            hud_scale = max(0.65, min(w, h) / 720.0 * 0.65)
            hud_thick = max(2, int(round(hud_scale * 2.0)))
            (tw, th), baseline = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, hud_scale, hud_thick)
            pad_h = max(10, int(round(th * 0.45)))
            cv2.rectangle(out_bgr, (8, 8), (16 + tw + pad_h, 16 + th + baseline + pad_h), (20, 20, 20), -1)
            cv2.putText(out_bgr, hud, (14, 12 + th + pad_h // 2), cv2.FONT_HERSHEY_SIMPLEX, hud_scale, (255, 255, 255), hud_thick, cv2.LINE_AA)

            if args.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), min(actual_fps, 30.0), (w, h))
                writer.write(out_bgr)

            if args.save_snapshots and res["lesions"]:
                cv2.imwrite(str(snap_dir / f"frame_{frame_idx:06d}.jpg"), out_bgr)

            if hub is not None:
                ok_enc, buf = cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok_enc:
                    hub.publish(buf.tobytes())

            if args.save_json:
                stream_logs.append({
                    "frame": frame_idx,
                    "timing_ms": res["timing_ms"],
                    "strawberries": res["strawberries"],
                    "lesions": res["lesions"],
                })

            if frame_idx % 10 == 0 or res["lesions"]:
                print(
                    f"[frame {frame_idx}] berries={len(res['strawberries'])} lesions={len(res['lesions'])} "
                    f"fps={fps_now:.1f} boxes={[(b['cls'], b[args.conf_key], b['n_seeds']) for b in res['lesions']]}"
                )

            if args.show:
                cv2.imshow("Strawberry Bruise Pipeline", out_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    snap_path = snap_dir / f"manual_{frame_idx:06d}.jpg"
                    cv2.imwrite(str(snap_path), out_bgr)
                    print(f"Saved snapshot: {snap_path}")

            frame_idx += 1
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if hub is not None:
            hub.stop()
        if web_srv is not None:
            web_srv.shutdown()
        if args.show:
            cv2.destroyAllWindows()

    if args.save_video and writer is not None:
        print(f"Saved annotated stream video to: {out_video}")
    if args.save_json:
        (out_dir / "stream_summary.json").write_text(json.dumps(stream_logs, indent=2), encoding="utf-8")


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
    is_stream = (
        args.csi
        or src_str.isdigit()
        or src_str.startswith(("/dev/video", "csi:", "rtsp://", "http://", "https://"))
        or src_path.suffix.lower() in VIDEO_EXTS
    )
    if is_stream:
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
