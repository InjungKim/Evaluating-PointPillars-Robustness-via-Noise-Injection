# Evaluating PointPillars Robustness on KITTI via Noise Injection

CMPE 252 final project by Ethan Yu and Injung Kim.

This project measures how well a pretrained [PointPillars](https://openaccess.thecvf.com/content_CVPR_2019/papers/Lang_PointPillars_Fast_Encoders_for_Object_Detection_From_Point_Clouds_CVPR_2019_paper.pdf) 3D object detector holds up when its LiDAR input is corrupted. We inject three kinds of synthetic noise into the KITTI validation point clouds at inference time (no retraining), and compare 3D AP, bird's-eye-view (BEV) AP, and speed against the clean baseline.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<YOUR_USERNAME>/<YOUR_REPO>/blob/main/PointPillars_Robustness_Noise_Injection.ipynb)

## Summary of results

Full KITTI validation split (3,769 frames), one random seed. Values are mean AP over Car, Pedestrian and Cyclist at Moderate difficulty.

**3D mAP**

| Noise | Clean | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|
| Gaussian jitter (σ = 0.02 / 0.05 / 0.15 m) | 62.78 | 62.99 | 59.85 | 20.70 |
| Occlusion (15 / 35 / 60 % of points dropped) | 62.78 | 61.00 | 57.52 | 49.19 |
| Ghost points (3 clusters / 10 spray clusters / 2,000 scattered) | 62.78 | 62.11 | 59.95 | 57.97 |

**BEV mAP**

| Noise | Clean | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|
| Gaussian jitter | 69.80 | 69.61 | 67.24 | 31.39 |
| Occlusion | 69.80 | 67.99 | 65.86 | 58.06 |
| Ghost points | 69.80 | 69.70 | 66.66 | 65.45 |

Main findings:

- The clean baseline reproduces the numbers published for the pretrained model (3D mAP 62.78, BEV mAP 69.80 at Moderate difficulty).
- Jitter of 0.02 m and 0.05 m has little effect, but 0.15 m (close to the 0.16 m pillar size) collapses detection, most severely for pedestrians (47.94 AP down to 2.43).
- Occlusion degrades accuracy steadily as more points are dropped. Cyclists and pedestrians lose a larger share of their AP than cars.
- Ghost points have the smallest effect on mean AP, although tight spray-like clusters lower pedestrian AP and increase the number of detections per frame.
- Speed stays close to the clean baseline in every condition (about 22.5 FPS clean, PyTorch on a Colab GPU), and follows the number of points per frame.

See the project report for the full tables, per-class results and discussion.

![Summary plots](figures/summary_plots.png)
![Per-class plots](figures/per_class_plots.png)

## Experiments

One baseline plus three noise types at three severity levels each, for 10 evaluations in total. Noise is applied to the (x, y, z) coordinates of the LiDAR points after cropping to the camera field of view and range filtering. Reflectance is never modified, and random draws are seeded from the global seed, the frame id, the experiment and the level, so every run is reproducible.

| Noise | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| Gaussian jitter | σ = 0.02 m | σ = 0.05 m | σ = 0.15 m |
| Synthetic occlusion (uniform random point dropout) | 15 % | 35 % | 60 % |
| Ghost points | 3 clusters, spread 0.30 m, x 3 to 60 m, z −1.7 to 0.5 m | 10 clusters, spread 0.15 m, x 3 to 30 m, z −1.5 to 0.5 m | 2,000 scattered points, x 1 to 69 m, z −2.5 to 0.5 m |

Ghost clusters contain 10 to 20 points each. All ghost points have reflectance drawn uniformly from 0 to 1 and are placed inside the front camera's field of view.

## How to run

The project runs as a single Google Colab notebook.

1. Click the Colab badge above (or upload `PointPillars_Robustness_Noise_Injection.ipynb` to [Colab](https://colab.research.google.com)).
2. Select a GPU runtime: `Runtime > Change runtime type > GPU`.
3. In the configuration cell, set `N_SAMPLES`:
   - `N_SAMPLES = 500` for a quick test on the first 500 validation frames.
   - `N_SAMPLES = None` for the full validation split (3,769 frames), used for the reported results.
4. Run all cells (`Runtime > Run all`).

What the notebook does:

1. Clones [zhulf0804/PointPillars](https://github.com/zhulf0804/PointPillars) and compiles its CUDA operations (a few minutes the first time).
2. Downloads only the KITTI validation frames it needs (velodyne, left color images, calibration, labels) from the KITTI servers using HTTP range requests, instead of the full multi-gigabyte archives.
3. Preprocesses the data into the repository's annotation format.
4. Loads the pretrained checkpoint shipped with the repository (`pretrained/epoch_160.pth`).
5. Runs the baseline and the nine noise conditions, evaluating each with the repository's KITTI-style evaluator.
6. Builds the result tables and plots, and saves everything to `/content/outputs`.

### Notes

- **Results are cached.** After each condition the notebook saves `results_<subset>.json` and skips conditions already in it on the next run. If you change the noise settings, the number of frames or the code, delete `/content/outputs/results_<subset>.json` and `/content/outputs/runs` before rerunning, or the notebook will reuse the old results.
- **Colab resets delete files.** Everything under `/content` is removed when the runtime resets. Download `robustness_results.zip` (the last cell does this) or mount Google Drive to keep your results.
- **If the CUDA build fails,** it is usually a mismatch between the CUDA toolkit on Colab and the CUDA version PyTorch was built with. Compare `!nvcc --version` with `torch.version.cuda`.

## Output files

| File | Contents |
|---|---|
| `ap_results_<subset>.csv` | AP for every experiment, level, metric (3D, BEV), class and difficulty |
| `speed_results_<subset>.csv` | FPS, latency, points per frame and detections per frame for each condition |
| `main_res_table3D_<subset>.csv`, `main_res_tableBEV_<subset>.csv` | Moderate-difficulty mAP tables (clean and Levels 1 to 3) |
| `results_<subset>.json` | All results in one file (used to resume runs) |
| `summary_plots.png`, `per_class_plots.png` | mAP and FPS against noise level, and per-class 3D AP |
| `qualitative_<frame>.png` | Bird's-eye-view comparison of one frame under clean, jitter, occlusion and ghost conditions |
| `runs/<subset>/<experiment>_L<level>/eval_results.txt` | Raw evaluator output for each condition |

## Repository contents

```
.
├── PointPillars_Robustness_Noise_Injection.ipynb   # full pipeline (Colab notebook)
├── results/                                        # CSV and JSON outputs from the full validation run
├── figures/                                        # plots used in this README and the report
├── report/                                         # project report (PDF)
└── README.md
```

Adjust this list to match what you upload.

## Limitations

- Results come from one random seed, with no confidence intervals. Pedestrian and cyclist AP is the least stable because those classes have fewer instances.
- The noise levels are synthetic and have not been calibrated against real sensor measurements.
- Speed is measured with PyTorch on a Colab GPU, so it varies between runs and is not comparable with the 62 Hz reported in the PointPillars paper (TensorRT on a desktop GPU). Compare speeds across conditions only.
- Only LiDAR and one detector were tested, using a pretrained model without retraining.
- KITTI test labels are not public, so evaluation uses the validation split only.

## References

- A. H. Lang, S. Vora, H. Caesar, L. Zhou, J. Yang, O. Beijbom. *PointPillars: Fast Encoders for Object Detection from Point Clouds.* CVPR 2019.
- A. Geiger, P. Lenz, R. Urtasun. *Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite.* CVPR 2012.
- zhulf0804. [PointPillars: A Simple PointPillars PyTorch Implementation for 3D LiDAR (KITTI) Detection](https://github.com/zhulf0804/PointPillars) (pretrained model, model code and KITTI evaluator).

## Acknowledgments

This project builds on the open-source PointPillars implementation by zhulf0804 and on the KITTI dataset. KITTI is subject to its own [terms of use](https://www.cvlibs.net/datasets/kitti/); this repository does not redistribute KITTI data.

## License

Add a license here (for example MIT) before publishing. The cloned PointPillars repository and the KITTI data have their own licenses.
