# Retail Business Intelligence from In-Store CCTV

> A computer vision pipeline that transforms existing retail CCTV footage into actionable business intelligence — footfall counting, dwell-time analysis, floor heatmaps, and shelf-reach detection.

**Computer Vision Group Project — Group 3**  
MSc Computer Science · IE Madrid · 2025–2026  
*Elad · Juan Manuel · Augusto · Enzo · Nicolas*

---

## Overview

Small retailers already own CCTV cameras but lack affordable tools to extract business value from the footage. This project demonstrates an end-to-end pipeline that turns static recordings into a BI dashboard using transfer-learned object detection, multi-object tracking, and pose estimation — **zero new hardware required**.

## Pipeline

```
MOT17-09 frames
   └─ MOT → YOLO annotation conversion
   └─ Preprocessing & EDA
   └─ YOLOv8s fine-tuned (transfer learning, 30 epochs, freeze=10)
   └─ Evaluated on held-out test set  (mAP, precision, recall)
   └─ Applied to real store footage
        └─ ByteTrack multi-object tracking
        └─ Virtual line crossing  →  entry / exit counts
        └─ Checkout zone dwell time
        └─ Floor heatmap
        └─ Data cleanup  (false-positive removal)
        └─ BI dashboard  (footfall · occupancy · dwell distributions)
        └─ Pose estimation  →  shelf-reach interaction detection
```

## Features

| Module | Description |
|--------|-------------|
| **Person Detection** | YOLOv8s fine-tuned on MOT17-09 overhead pedestrian data |
| **Multi-Object Tracking** | ByteTrack — persistent IDs, occlusion-robust |
| **Footfall Counting** | Entry / exit counting via configurable virtual line |
| **Dwell Time** | Per-track timer inside store and checkout zones |
| **Floor Heatmap** | Cumulative centroid density map of customer movement |
| **Occupancy Curve** | Real-time and historical in-store headcount |
| **Pose Estimation** *(bonus)* | YOLOv8s-pose — shelf-reach detection via wrist keypoint heuristic |

## Models

| Task | Weights | Fine-tuned |
|------|---------|------------|
| Detection + Tracking | `yolov8s.pt` | Yes — MOT17-09, 30 epochs |
| Pose Estimation | `yolov8s-pose.pt` | No — COCO pretrained, used as-is |

**Training hyperparameters:**

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning rate | lr₀ = 0.01 → cosine decay → 0.0001 |
| Epochs | 30 (early stopping patience = 10) |
| Box loss (CIoU) | weight = 7.5 |
| Class loss (BCE) | weight = 0.5 |
| DFL loss | weight = 1.5 |
| Frozen layers | First 10 backbone layers |
| Batch size | 32 (A100 GPU) |
| Image size | 640 × 640 px |

## Dataset

**MOT17-09** — Multi-Object Tracking Challenge 2017, Sequence 09.  
A shopping-mall sequence with fixed overhead camera — matching retail CCTV conditions.  
Download: [motchallenge.net](https://motchallenge.net/data/MOT17/)

> The real store validation footage used in Section 6 is proprietary and is **not included** in this repository.

## Setup

### Requirements
- Google Colab with A100 or T4 GPU runtime
- Google Drive with the MOT17-09 dataset at a path of your choice

### Running the notebook

1. Open `retail_cv_pipeline.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Set **Runtime → Change runtime type → GPU (A100 or T4)**
3. Mount your Google Drive when prompted
4. Update `DRIVE_BASE` in **Section 1** to point to your Drive folder containing the MOT17-09 data
5. Run all cells in order (Sections 1–10)

> Model weights (`yolov8s.pt`, `yolov8s-pose.pt`) are downloaded automatically by Ultralytics on first run.  
> Fine-tuned weights are saved to your Drive and reused on subsequent runs.

### Dependencies (installed automatically in Section 1)

```
ultralytics   opencv-python   numpy   pandas   matplotlib
```

## Notebook Sections

| # | Section | Description |
|---|---------|-------------|
| 1 | Setup | Install packages, mount Drive, verify GPU |
| 2 | Dataset Preparation | Load MOT17-09, convert annotations to YOLO format |
| 3 | Preprocessing & EDA | Annotation analysis, split statistics, augmentation rationale |
| 4 | Transfer Learning | Fine-tune YOLOv8s — loss functions, hyperparameters, training curves |
| 5 | Evaluation | mAP, precision, recall on held-out test set |
| 6 | In-Store Video Analysis | Upload footage, configure zones, run YOLOv8 + ByteTrack, render video |
| 7 | Data Cleanup | Inspect track IDs, remove false positives |
| 8 | Business Intelligence Report | Footfall, occupancy, dwell time, heatmap dashboard |
| 9 | Pose Estimation *(bonus)* | Shelf-reach detection via YOLOv8s-pose keypoints |
| 10 | Summary | Consolidated KPIs and key takeaways |

## Known Limitations

- **False positives** — clothes on shelves and mannequins can be detected as people; mitigated via manual track exclusion list
- **ID fragmentation** — ByteTrack may assign multiple IDs to the same person under occlusion or high-FPS sampling
- **Camera angle sensitivity** — 3D perspective distortion affects zone boundary accuracy; homography calibration is a planned improvement
- **Pose model not fine-tuned** — YOLOv8s-pose runs on generic COCO weights; performance on overhead angles is not optimised

## License

MIT — see [LICENSE](LICENSE)
