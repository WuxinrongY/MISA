# MISA: Multi-Frame Infrared Spatiotemporal Aggregation for Small Target Detection under Imperfect Inter-Frame Correspondence

This repository contains the implementation of **"MISA: Multi-Frame Infrared Spatiotemporal Aggregation for Small Target Detection under Imperfect Inter-Frame Correspondence."**

![MISA framework overview with RTPG temporal-prior generation and PAF feature fusion](asset/MISA.png)

## Introduction

Infrared small targets provide weak appearance cues and are easily submerged by background clutter, sensor noise, and interference induced by platform motion. Although temporal information can complement insufficient single-frame evidence, its practical benefit depends on stable inter-frame correspondence. Misalignment may otherwise amplify residual clutter together with the target response.

**MISA** (Multi-Frame Infrared Spatiotemporal Aggregation) addresses this problem with two modules:

1. **Region-based Temporal Prior Generation (RTPG):** aggregates sparse observations into support regions, jointly tracks multiple regions, and fuses regional motion estimates according to reliability to generate a temporal prior.
2. **Prior-guided Asymmetric Fusion (PAF):** processes the temporal prior and appearance input through distinct branches and preserves temporal guidance while selectively incorporating appearance information.

The RTPG preprocessing pipeline is implemented by `RTPG.py` and `RTPG_tracking.py`.

## Results at a glance

| Model | Dataset | mAP50 | FLOPs | Parameters |
|---|---|---:|---:|---:|
| MISA-R18 | IRDST | 95.1% | 57.5G | 19.87M |
| MISA-YOLO11 | IRDST | 93.0% | 25.5G | 12.42M |
| MISA-R18 | 3rd Anti-UAV | 71.2% | 57.4G | 19.87M |
| MISA-YOLO11 | 3rd Anti-UAV | 66.0% | 25.5G | 12.42M |

The reported online pipeline uses only past and current frames. Its runtime includes both CPU-side RTPG and GPU-side detection.

## Pretrained weights

Download the paper checkpoints from [Google Drive](https://drive.google.com/drive/folders/1-DFRKTfrUFG-HUHdbCJQBLaH3VJBAJMV).

| Model | Dataset | Frame gap | Filename |
|---|---|---:|---|
| MISA-R18 | IRDST | 1 | `MISA-R18-IRDST-GAP1.pt` |
| MISA-YOLO11 | IRDST | 1 | `MISA-YOLO11-IRDST-GAP1.pt` |
| MISA-R18 | 3rd Anti-UAV | 2 | `MISA-R18-3rdUAV-GAP2.pt` |
| MISA-YOLO11 | 3rd Anti-UAV | 2 | `MISA-YOLO11-3rdUAV-GAP2.pt` |

## Installation

### Prerequisites

- Python >= 3.8
- PyTorch >= 1.8.0
- OpenCV >= 4.6.0

### Setup

1. Clone this repository:
   ```bash
   git clone https://github.com/WuxinrongY/MISA.git
   cd MISA
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   **Note for Windows Users:**
   If you are running on Windows, the code automatically sets `OMP_NUM_THREADS=1` to avoid potential conflicts with OpenCV and OpenMP.

## Dataset layout

MISA trains on a four-channel input: the three OpenCV image channels plus one RTPG temporal-prior channel. The loader matches files by directory and filename. Keep the literal directory names `images`, `labels`, and `masks` unless you configure an alternative mask directory as described below.

```text
dataset_root/
├── dataset.yaml
├── images/
│   ├── train/
│   │   └── sequence_01/
│   │       ├── 000001.jpg
│   │       └── 000002.jpg
│   ├── val/
│   │   └── sequence_02/...
│   └── test/
│       └── sequence_03/...
├── labels/
│   ├── train/
│   │   └── sequence_01/
│   │       ├── 000001.txt
│   │       └── 000002.txt
│   ├── val/...
│   └── test/...
└── masks/
    ├── train/
    │   └── sequence_01/
    │       └── 000002_mask.jpg
    ├── val/...
    └── test/...
```

For every `images/<split>/<sequence>/<stem>.<ext>`, the loader looks for `masks/<split>/<sequence>/<stem>_mask.<ext>`. The extension must match. Frame 1 normally has no prior because no preceding frame exists; the loader supplies a zero prior when its mask is absent. Labels use the standard YOLO detection format `class x_center y_center width height`, normalized to `[0, 1]`.

Example `dataset.yaml` for one class:

```yaml
path: /absolute/path/to/dataset_root
train: images/train
val: images/val
test: images/test
names:
  0: infrared_target
```

## Generate the RTPG temporal prior

`RTPG.py` is the public temporal-prior preprocessing CLI. Point it at a directory whose immediate children are sequence directories:

```bash
python RTPG.py \
    --input-dir /absolute/path/to/dataset_root/images/train \
    --gap 1
```

The default output for this example is `dataset_root/masks/train/<sequence>/`. Run the same command for `val` and `test`. RTPG preprocessing accepts BMP, JPEG, PNG, and TIFF images. It preserves the input extension and writes `<stem>_mask.<ext>` so the detector can load the result directly.

If the input directory itself contains frames, use `--single-sequence` and give the exact sequence output directory:

```bash
python RTPG.py \
    --input-dir /path/to/one_sequence \
    --output-dir /path/to/dataset_root/masks/train/one_sequence \
    --single-sequence \
    --gap 1
```

Use `--output-dir` for alternative priors such as `masks_gap2`. Select that directory during training with `MASK_DIRNAME=masks_gap2`. The `GAP` variable in `train.sh` names the experiment; `MASK_DIRNAME` determines which priors are actually loaded.

### Use the RTPG implementation as a library

Most users should run `RTPG.py`. For custom pipelines, `RTPG_tracking.py` exposes lower-level functions:

```python
import cv2
from RTPG_tracking import motion_compensate

previous = cv2.imread("previous.jpg", cv2.IMREAD_GRAYSCALE)
current = cv2.imread("current.jpg", cv2.IMREAD_GRAYSCALE)
compensated, invalid_mask, average_motion, tracking_boxes = motion_compensate(
    previous,
    current,
    n_clusters=None,  # automatic multi-region selection; or set an integer for ablations
)
```

`adaptive_fusion_strategy()` and `MultiTracker` are also available for research code. `RTPG_tracking.py` is a library module and is not intended to be run directly.

## Training and validation

`train.sh` resolves model and tool paths relative to its own location, so it can be launched from any working directory. Provide an absolute dataset YAML path:

```bash
DATA_YAML=/absolute/path/to/dataset_root/dataset.yaml \
DEVICE=0 \
GAP=1 \
bash train.sh
```

Defaults and overrides:

| Variable | Default | Purpose |
|---|---|---|
| `DATASET_NAME` | `IRDST` | Dataset/run label |
| `DATA_YAML` | `datasets/$DATASET_NAME/dataset.yaml` inside the repository | Dataset YAML |
| `DEVICE` | `0` | CUDA device or `cpu` |
| `GAP` | `1` | Experiment-name suffix; generate matching masks separately |
| `MASK_DIRNAME` | `masks` | Prior directory replacing the `images` path component |
| `PROJECT_DIR` | `runs/$DATASET_NAME` inside the repository | Training outputs |
| `RUN_VALIDATION` | `1` | Validate each model after training; set `0` to disable |

The script trains both `models/MISA-r18.yaml` and `models/MISA-YOLO11.yaml`, then validates their `best.pt` checkpoints. To run one model manually:

```bash
MISA_MASK_DIRNAME=masks python tools.py --mode train \
    --path_yaml /absolute/path/to/MISA/models/MISA-r18.yaml \
    --data_path /absolute/path/to/dataset_root/dataset.yaml \
    --device 0 \
    --project /absolute/path/to/output/runs \
    --name IRDST_MISA-r18-GAP1
```

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{wu2026misa,
  title={MISA: Multi-Frame Infrared Spatiotemporal Aggregation for Small Target Detection under Imperfect Inter-Frame Correspondence},
  author={Wu, Xinrong and Wang, Fan and Zhou, Ying and Hu, Xinggang and Nuo, Min and Sun, Yiheng and Hu, Xiaopeng},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year={2026},
  publisher={IEEE}
}
```

## Reproducibility notes

- Datasets are not included. Trained weights are available from the Google Drive link above.
- The bundled `ultralytics/` tree is a modified Ultralytics 8.0.201 codebase. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Generated masks, training runs, datasets, and model weights are excluded by `.gitignore`.

## License status

The bundled Ultralytics code declares the AGPL-3.0 license. Before publishing a release, the maintainers must add the complete applicable license text at the repository root and confirm that the selected project license is compatible with all bundled code. See [OPEN_SOURCE_CHECKLIST.md](OPEN_SOURCE_CHECKLIST.md).
