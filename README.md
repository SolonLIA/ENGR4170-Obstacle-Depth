# ENGR 4170U — Deep Learning Term Project

## Deep Learning-Based Object Detection and Monocular Distance Estimation for Autonomous Ground Vehicles

**Institution:** Ontario Tech University  
**Course:** ENGR 4170U — Deep Learning, Fall 2026  
**Authors:** Weiqi Cheng and Temistocles Zeballos Rodriguez  
**Instructor:** Dr. Masoud Makrehchi  
**Status:** Final implementation, evaluation and presentation completed.

## Overview

This project investigates whether a single RGB camera can provide low-cost pedestrian and obstacle detection with approximate forward-distance estimation for autonomous ground vehicle (AGV) perception.

The prototype combines YOLOv8s-WorldV2 object detection with calibrated monocular ground-plane geometry. It is an independent laptop-based prototype inspired by an outdoor AGV capstone project, not a deployed vehicle navigation or safety system.

Pipeline: RGB input → object detection → bounding-box ground-contact extraction → calibrated geometry → distance validity checks → GUI visualization and evaluation.

The two target classes are pedestrian (persons and riders) and obstacle (selected vehicles, furniture, luggage and other annotated categories). For calibrated webcam input, the distance module estimates forward ground distance using the bounding-box bottom row, camera height, pitch and vertical camera intrinsics. Static images and videos support detection without calibrated distance estimation.

## Datasets and preprocessing

- [COCO — Common Objects in Context](https://cocodataset.org/): 3,400 prepared images.
- [ACDC — Adverse Conditions Dataset with Correspondences](https://acdc.vision.ee.ethz.ch/): 1,753 prepared images, covering normal, fog, night, rain and snow conditions.

The unified dataset comprises 5,153 images and 26,647 annotated objects (34.81% pedestrians and 65.19% obstacles). Source detection annotations were converted into normalized two-class YOLO labels, filtered and clipped to image boundaries.

| Partition | Images |
|---|---:|
| Training | 3,047 |
| Validation | 569 |
| Held-out test | 1,537 |
| Total | 5,153 |

The half-data subset (1,523 images) is nested within the full training set. ACDC recording-sequence grouping was used to mitigate leakage; 996 overlapping training/reference images were excluded. The preparation and experimental split used seed 42. Prior exposure during public checkpoint pretraining cannot be ruled out.

Dataset manifests and preparation records are available under [results/](results/).

## Experimental configurations

All experiments use YOLOv8s-WorldV2. B1/B2 retain the original pretrained vocabulary; P1/P2 use 16 custom prompts without gradient-based weight updates. W1–W4 fine-tune pretrained parameters using the two-class dataset.

| ID | Method | Input size | Fit images | Learning rate |
|---|---|---:|---:|---:|
| B1 | Pretrained baseline | 416 | — | — |
| B2 | Pretrained baseline | 640 | — | — |
| P1 | Prompt adjustment | 416 | — | — |
| P2 | Prompt adjustment | 640 | — | — |
| W1 | Fine-tuning | 640 | 1,523 | 0.0005 |
| W2 | Fine-tuning | 640 | 3,047 | 0.0001 |
| W3 | Fine-tuning | 640 | 1,523 | 0.0001 |
| W4 | Fine-tuning | 640 | 3,047 | 0.0005 |

Fine-tuning used 10 epochs, batch size 16, AdamW, constant learning rate, no warmup, weight decay 0.0005, mosaic 0.5, FP32 and seed 42. The composite detection loss combines CIoU box regression, classification and distribution focal loss. The best checkpoint was selected on the common validation set.

## Held-out detection results

All configurations were evaluated on the same 1,537 held-out images (7,972 annotated objects). Precision, recall and F1 use confidence 0.25 and matching IoU 0.50. Latency was measured on the RTX 5070 Ti desktop.

| ID | Precision (%) | Recall (%) | F1 (%) | mAP@50 (%) | mAP@50–95 (%) | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| B1 | **82.95** | 38.27 | 52.38 | 51.83 | 34.27 | 12.75 |
| B2 | 80.37 | 47.96 | 60.07 | **60.55** | **41.03** | 14.04 |
| P1 | 80.75 | 25.36 | 38.60 | 42.16 | 28.23 | **12.43** |
| P2 | 77.86 | 30.48 | 43.81 | 47.87 | 32.32 | 13.32 |
| W1 | 53.45 | 36.11 | 43.11 | 37.33 | 20.50 | 34.05 |
| W2 | 69.57 | **54.28** | **60.98** | 59.52 | 38.48 | 14.85 |
| W3 | 69.50 | 54.23 | 60.92 | 59.71 | 38.62 | 16.33 |
| W4 | 61.70 | 36.34 | 45.74 | 40.65 | 22.64 | 31.57 |

Values are rounded from the committed [experiment summary](results/experiment_summary.csv).

B2 achieved the highest overall mAP, while W2 achieved the highest recall and F1. W2 improved mAP@50 in all five evaluated ACDC subsets, with the largest improvement at night (32.5% to 40.0%), but reduced mixed COCO performance (70.9% to 65.0%). Lower learning rates outperformed higher learning rates in the tested fine-tuning runs. Custom prompts reduced mAP relative to the original vocabulary.

![Environmental performance comparison](results/figures/environment.png)

[Overall metrics](results/experiment_summary.csv) · [Environmental metrics](results/environmental_comparison.csv) · [Training comparison](results/figures/training.png) · [W2 training records](results/W2/)

## Monocular distance and deployment

The ground-plane estimator uses a simplified two-point calibration at 1.10 m and 2.20 m, assuming a 30-degree downward pitch with a measured 1.10 m camera height. For the 1280 × 720 webcam, fitted vertical focal length and principal point were 951.2 px and 356.6 px, respectively.

Six stationary indoor bag placements (B2) over 1.25–2.27 m yielded reported MAE of 16.94 mm, RMSE of 18.55 mm and bias of +5.01 mm. Excluding the 2.20 m calibration distance gave MAE of 18.22 mm over five positions. These results are conditional on successful detection and limited to the tested indoor setup.

- Training/evaluation: Windows, Python 3.11.9, NVIDIA GeForce RTX 5070 Ti (16 GB VRAM), PyTorch, Ultralytics and OpenCV.
- Live demonstration: workstation laptop, NVIDIA RTX A1000 (6 GB VRAM), 1280 × 720 webcam, approximately 10 displayed FPS.
- The standalone application supported offline inference, model switching, detection overlays and distance visualization.

## Repository organization

| Path | Purpose |
|---|---|
| [src/](src/) | Dataset preparation, training, evaluation, detection, geometry and GUI source |
| [results/](results/) | Experiment records, dataset manifests, metrics and figures |
| [results/W1/](results/W1/)–[results/W4/](results/W4/) | Effective training arguments, epoch histories and validation plots |
| [docs/](docs/) | Project documentation |
| [requirements.txt](requirements.txt) | Recorded Python dependency versions |

Raw and processed datasets, model checkpoints, generated run folders and the packaged executable are not distributed in this repository. The committed metrics and plots can be reviewed without downloading the datasets or retraining.

## Reproduction workflow

The following commands follow the committed scripts and are intended to be run from the repository root in a fresh working copy. A complete clean-machine reproduction has not been independently tested.

1. Set up a Python 3.11 environment. Install the dependencies in `requirements.txt`, using a compatible CUDA-enabled PyTorch installation for the recorded CUDA 12.8 build. Git is required for the pinned CLIP dependency. For example, on Windows PowerShell:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
   ```

2. Download the original COCO 2017 training/validation images and instance annotations, and ACDC normal/adverse images and detection annotations from the official dataset links. Arrange them according to the paths in [src/prepare_dataset.py](src/prepare_dataset.py):

   ```text
   Training Datasets/
     COCO/extracted/
       annotations/
       train2017/
       val2017/
     ACDC/extracted/
       annotations/gt_detection/
       annotations_ref/gt_detection/
       images/rgb_anon/
   ```

3. Obtain the original YOLOv8s-WorldV2 pretrained checkpoint and save it at `models/pretrained/yolov8s-worldv2.pt`. Prepare the dataset and experimental partitions, generate the prompt checkpoint, and train:

   ```powershell
   python src/prepare_dataset.py
   python src/verify_dataset.py
   python src/prepare_experiments.py
   python src/prepare_prompt_checkpoint.py
   python src/train_experiments.py W1 --batch 16
   python src/train_experiments.py W2 --batch 16
   python src/train_experiments.py W3 --batch 16
   python src/train_experiments.py W4 --batch 16
   ```

   The prompt checkpoint is saved at `models/pretrained/yolov8s-worldv2-prompt.pt`; trained checkpoints are placed under `models/trained/`.

4. Run evaluation, representative error-case generation and the final export-enabled GUI:

   ```powershell
   python src/evaluate_experiments.py
   python src/generate_failure_cases.py
   python src/gui_export.py
   ```

   `src/gui_export.py` launches the final GUI with calibration, physical distance validation, persistent settings and result export. Training and held-out detection evaluation were performed on the RTX 5070 Ti desktop; webcam calibration and physical distance validation were performed using the packaged application on the workstation laptop.

   Scripts may regenerate result files; preserve the original committed results for comparison. The dataset preparation script requires an empty output directory. Historical training records contain paths from the original training machine.

## Limitations and future work

This prototype is not a safety-certified obstacle avoidance system. Missed detections remain a collision risk, and false positives can cause unnecessary stops. The evaluated object categories, single-seed experiments, limited physical validation and planar-ground assumptions restrict generalization. Future work includes sidewalk-specific data collection, complementary range sensing, camera-pose compensation, tracking, temporal filtering and end-to-end AGV testing.

## References

- T. Cheng et al., [YOLO-World: Real-Time Open-Vocabulary Object Detection](https://github.com/AILab-CVC/YOLO-World), CVPR 2024.
- T.-Y. Lin et al., [Microsoft COCO: Common Objects in Context](https://cocodataset.org/), ECCV 2014.
- C. Sakaridis, D. Dai and L. Van Gool, [ACDC: The Adverse Conditions Dataset with Correspondences for Semantic Driving Scene Understanding](https://acdc.vision.ee.ethz.ch/), ICCV 2021.

## AI assistance

ChatGPT and Google Gemini assisted with project planning, code development, technical discussion and presentation preparation. ChatGPT also assisted with report preparation, LaTeX formatting and repository documentation. The authors conducted the experiments and reviewed the reported results and implementation.
