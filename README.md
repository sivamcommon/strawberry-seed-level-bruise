# Jetson Two-Phase Strawberry Bruise Detection Bundle

Self-contained inference package combining:
1. **Phase 1 (`models/strawberry_seg.pt`)**: Detects/segments strawberries in full-frame camera images and crops each strawberry ROI (`pad=12 px`).
2. **Phase 2 (`models/rf-deter-s-batch-1-2.pt`)**: Detects seeds (`det_conf=0.15`, NMS `0.50`), filters bruised seeds (`seed_conf=0.20`), clusters nearby seeds (`DBSCAN eps = 2.6 × median_seed_width`), applies the multi-seed + high-confidence single-seed rule (`min_seeds=3, min_sum_conf=1.0, min_max_conf=0.35` **OR** `solo_conf >= 0.55`), and maps lesion bounding boxes + confidence scores back onto the original full-frame image.

## Quick Start

### Clone on Jetson (with Git LFS for `.pt` weights)
```bash
sudo apt-get update && sudo apt-get install -y git-lfs   # once, if not installed
git lfs install
git clone git@github.com:sivamcommon/strawberry-seed-level-bruise.git
cd strawberry-seed-level-bruise
# Verify models/*.pt are full weights (not tiny pointer files):
ls -lh models/
```

Install dependencies in your Jetson PyTorch environment (using NVIDIA's JetPack PyTorch/Torchvision build):

```bash
pip install -r requirements.txt
```

### Run on Image or Folder of Images
```bash
python run_jetson.py --source path/to/images --save-crops --save-json
```

### Run on Camera Feed (Live / Remote SSH)

1. **Remote SSH live browser view (no monitor needed on Jetson):**
   On the Jetson:
   ```bash
   # USB camera (check /dev/video* with `ls /dev/video*`):
   python run_jetson.py --source 0 --cam-width 1920 --cam-height 1080 --fp16 --web-port 8080

   # Jetson CSI ribbon camera (IMX219 / IMX477):
   python run_jetson.py --source csi:0 --cam-width 1920 --cam-height 1080 --fp16 --web-port 8080
   ```
   Then open `http://<jetson-ip>:8080/` in your laptop browser (or forward over SSH: `ssh -L 8080:localhost:8080 <user>@<jetson-ip>` and open `http://localhost:8080/`).

2. **Monitor attached directly to Jetson (local OpenCV window):**
   ```bash
   python run_jetson.py --source 0 --cam-width 1920 --cam-height 1080 --fp16 --show
   ```
   *(Press `s` to save a snapshot, `q` to quit. Add `--save-video` or `--save-snapshots` to save recordings.)*

3. **Video file or RTSP IP camera:**
   ```bash
   python run_jetson.py --source rtsp://... --fp16 --web-port 8080
   # or
   python run_jetson.py --source test_video.mp4 --fp16 --save-video
   ```

### Key Flags
- `--fp16`: Use FP16 compiled RF-DETR snapshot on Jetson CUDA GPU.
- `--no-optimize`: Disable RF-DETR `.inference()` graph compilation if debugging on a runtime where compilation isn't supported.
- `--fixed-eps 76.57`: Use fixed training scale instead of per-crop adaptive `2.6 × median_seed_width`.
- `--solo-conf 0.55`: Single bruised seed confidence threshold (`-1` to disable solo boxes).
- `--conf-key mean_conf`: Box confidence metric (`mean_conf`, `union_conf`, or `max_conf`).

## Optional TensorRT Export (Run Directly on Jetson)
```bash
python export_jetson.py --fp16
```
Then pass the exported Phase 1 engine with `--seg-weights models/exported/...engine`.
