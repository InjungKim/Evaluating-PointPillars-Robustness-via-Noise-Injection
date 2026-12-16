# Evaluating-PointPillars-Robustness-via-Noise-Injection
An experimental benchmark and evaluation framework for measuring the out-of-distribution robustness of **PointPillars** 3D LiDAR object detection under controlled synthetic point cloud perturbations on the **KITTI 3D Object Detection** benchmark.

---

## Overview

While 3D object detectors achieve strong performance on clean benchmark datasets, real-world autonomous driving sensors frequently encounter environmental interference, sensor degradation, and calibration drift. Because PointPillars collapses 3D vertical geometry into 2D pseudo-images via pillar feature encoding, understanding how point-level perturbations propagate through pillar discretization and spatial feature extraction is critical for reliable deployment.

This repository provides a modular pipeline to inject synthetic corruptions into KITTI LiDAR scans and evaluate pretrained PointPillars checkpoints across varying severity levels.

---

## Key Features

- **Modular LiDAR Noise Injection:** Apply controlled point-cloud perturbations at inference time without modifying the underlying PointPillars architecture.
- **Multi-Severity Evaluation:** Sweep across configurable corruption intensities to measure graceful degradation curves rather than single-point accuracy drops.
- **KITTI 3D Detection Integration:** Built on top of a clean PyTorch PointPillars implementation for standard KITTI (`Car`, `Pedestrian`, `Cyclist`) evaluation across Easy, Moderate, and Hard difficulty tiers.
- **Reproducible Colab & Local Workflows:** Designed to run smoothly on single-GPU environments (including Google Colab) as well as local CUDA workstations.

---

## Supported Perturbation Categories

| Perturbation Type | Description | Physical / Sensor Analog |
| :--- | :--- | :--- |
| **Gaussian Coordinate Jitter** | Adds zero-mean Gaussian noise $\mathcal{N}(0, \sigma^2)$ to point $(x, y, z)$ coordinates | Range measurement noise, multipath reflections, sensor vibration |
| **Reflectance / Intensity Noise** | Perturbs or drops LiDAR intensity values $r$ | Wet surfaces, retroreflective glare, material attenuation |
| **Random Point Dropout** | Uniformly removes a fraction $p \in [0, 1)$ of points per frame | Fog/rain attenuation, partial occlusion, reduced laser return |
| **Beam / Scanline Drop** | Drops entire horizontal elevation rings or angular sectors | Laser diode failure, dirt/mud on sensor housing |
| **Vertical ($z$-axis) Perturbation** | Applies targeted noise or offset along the vertical axis | Pitch/roll calibration drift, uneven road vibration, pillar height collapse sensitivity |
| **Outlier / Clutter Injection** | Inserts random spurious points within the detection range | Airborne dust, snow particles, sensor crosstalk |

---

## Repository Structure

```text
Evaluating-PointPillars-Robustness-via-Noise-Injection/
├── configs/                # Model and noise injection experiment configurations
├── dataset/                # KITTI dataset loader, preprocessing, and corruption wrappers
├── model/                  # PointPillars architecture (PillarFeatureNet, Scatter, Backbone, SSD Head)
├── noise/                  # Synthetic LiDAR point cloud perturbation modules
├── ops/                    # Custom CUDA voxelization and NMS extensions
├── utils/                  # Bounding box geometry, KITTI evaluation metrics, and logging
├── evaluate.py             # Clean vs. corrupted validation evaluation script
├── train.py                # PointPillars training script on clean KITTI
└── requirements.txt        # Python dependencies
