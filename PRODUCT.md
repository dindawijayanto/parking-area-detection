# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary (Operator Experience):** Parking area attendants and campus operations staff checking live motorcycle bay occupancy, passable driveways vs parking bays, and exact remaining empty slot capacity at a glance during daylight, rain, and dusk.
- **Secondary (Academic Examiners & Demo Audience):** Computer-vision course reviewers inspecting the full two-stage architecture, comparing classical PCD, classical ML (Random Forest / XGBoost), YOLOv11, and Deep Learning segmentation models side by side on held-out multi-weather footage or uploaded clips.

## Product Purpose

**ParkirVision** turns overhead parking-lot camera feeds into actionable, physically grounded motorcycle parking availability counts without manual camera-by-camera slot drawing. Instead of treating empty asphalt equally, it distinguishes occupied motorcycles, drive aisles framed by painted white lines and traffic cones, and valid empty parking bays using rigid 2D motorcycle footprint packing in Bird's-Eye View (BEV).

## Positioning

A two-stage hybrid system grounded in digital image processing and deep learning: Stage 1 separates motorcycles from paving across harsh sun, rain, and dusk (`SegFormer-B0 + LRASPP` alongside classical PCD and ML baselines), while Stage 2 uses multi-frame Temporal Video Memory, painted-line photometry (`L-CLAHE`), and a camera-invariant BEV strip classifier (`LogReg + XGBoost`) to separate driveways (`JALAN`) from parking bays before packing rigid motorcycle footprints.

## Operating Context

- Used on wide desktop monitors during live monitoring or examiner evaluation, and also inspected on laptop/tablet/mobile screens.
- Operates across two distinct view modes:
  - **Video Asli:** Untouched, un-warped original video frames / full photos overlaid strictly with green rigid empty motorcycle slot markers and numbers.
  - **Deteksi Live:** Diagnostic mode with toggleable layer controls (`Parkir Kosong`, `Pisah Jalan`, `Marka Putih`, `Motor`, `Zona`, `Angka`), opacity adjustment, timeline scrubbing/playback, Bird's-Eye View spatial mini-map, model switching, and MP4/image upload with camera ROI calibration.
- All telemetry numbers, BEV metrics, and model benchmark summaries reflect measured results from the repository datasets.

## Capabilities and Constraints

- 10 selectable detection models spanning classical PCD, Random Forest, XGBoost V1/V4, YOLOv11n-seg, DeepLabV3-ResNet50, LRASPP-MobileNetV3, SegFormer-B0, DL Ensemble, and Hybrid YOLO+DL.
- 2 live 4K MP4 presets (`05 Nov Siang`, `09 Nov Pagi`), 12 aligned multi-weather recordings (`TEST` / `VAL` / `TRAIN` zero-leakage day split), and custom MP4/MOV/JPG/PNG upload.
- Language: Indonesian UI copy (`Slot Parkir Kosong`, `Keterisian Area`, `Deteksi Live`, `Video Asli`, `Peta Atas Bird's-Eye View`), concise operational terminology.
- Technical stack: Vanilla HTML/CSS/JS frontend served by Python `ThreadingHTTPServer` (`app/video_parking_web.py`) with PyTorch + OpenCV + XGBoost/scikit-learn CPU inference; cloud deployment target is Hugging Face Spaces (Docker Python) or public tunnel (Vercel serverless 250 MB limit cannot bundle PyTorch + weights).

## Brand Commitments

- Name: **ParkirVision**
- Tone: Quiet, high-trust operational clarity paired with transparent academic rigor — never flashy SaaS hype or cluttered sci-fi neon.

## Evidence on Hand

- Zero-leakage Stage 1 benchmark (`results/dl_kaggle/dl_benchmark_summary.json`): `DL: SegFormer-B0` mIoU `0.8446`, `DL: LRASPP-MobileNetV3` mIoU `0.8396`, `DL: DeepLabV3-ResNet50` mIoU `0.8361`, `XGBoost V4` mIoU `0.8007`, `Dinda Pure PCD` mIoU `0.7458` (92 frames: 53 train / 13 val / 26 held-out test).
- Stage 2 Hybrid BEV Strip Classifier (`results/stage2_hybrid/stage2_benchmark.json`): `Ensemble(LogReg+XGB)` achieves `1.000` held-out test strip F1 and `0.9311` BEV Road Corridor IoU vs `0.8075` single-frame rule-based baseline.

## Product Principles

1. **Video leads the viewport:** The live camera canvas and Bird's-Eye View map are the operational focal point; controls serve observation cleanly.
2. **Every metric is physical and verifiable:** Occupancy, road ratio, mIoU, latency, and rigid slot counts map directly to visible overlays.
3. **Model comparison without friction:** Switching between PCD, ML, and DL models updates telemetry and visuals immediately in the same workspace.
4. **Honest original footage mode:** `Video Asli` preserves un-warped, uncut source frames with empty slot indicators only.
