"""
export_jetson.py

Helper script to run directly ON the Jetson device to export:
  1. Phase 1 (`strawberry_seg.pt`) -> FP16 TensorRT `.engine` (usable directly via --seg-weights)
  2. Phase 2 (`rf-deter-s-batch-1-2.pt`) -> ONNX model (+ optional TensorRT FP16 via trtexec)
"""

import argparse
from pathlib import Path

import rfdetr
from ultralytics import YOLO


def main():
    bundle_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Export Phase 1 and Phase 2 models on Jetson.")
    parser.add_argument("--seg-weights", default=str(bundle_dir / "models" / "strawberry_seg.pt"))
    parser.add_argument("--rf-weights", default=str(bundle_dir / "models" / "rf-deter-s-batch-1-2.pt"))
    parser.add_argument("--out-dir", default=str(bundle_dir / "models" / "exported"))
    parser.add_argument("--seg-format", choices=["engine", "onnx"], default="engine")
    parser.add_argument("--fp16", action="store_true", default=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting Phase 1 ({args.seg_weights}) as {args.seg_format} (half={args.fp16})...")
    seg_model = YOLO(args.seg_weights)
    seg_out = seg_model.export(format=args.seg_format, imgsz=640, half=args.fp16)
    print(f"Phase 1 exported: {seg_out}")

    print(f"Exporting Phase 2 ({args.rf_weights}) as ONNX...")
    rf_out_dir = out_dir / "rfdetr_onnx"
    rf_out_dir.mkdir(parents=True, exist_ok=True)
    rf_model = rfdetr.RFDETRSmall(pretrain_weights=args.rf_weights, num_classes=4)
    onnx_path = rf_model.export(output_dir=str(rf_out_dir), format="onnx", fp16=args.fp16)
    print(f"Phase 2 ONNX exported: {onnx_path}")
    print("\nTo compile Phase 2 ONNX to TensorRT on Jetson, run:")
    print(f"  /usr/src/tensorrt/bin/trtexec --onnx={onnx_path} --saveEngine={out_dir / 'rfdetr_fp16.engine'} --fp16")


if __name__ == "__main__":
    main()
