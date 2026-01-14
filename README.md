# MISA: Multi-frame Infrared Signal Accumulation for Small Target Detection in Low-Texture Scenes

This repository contains the implementation of the paper **"MISA: Multi-frame Infrared Signal Accumulation for Small Target Detection in Low-Texture Scenes"**.

![](asset/MISA.png)

## Introduction

Small infrared target detection remains inherently challenging due to the targets' small size and the absence of discriminative structural or textural features. **MISA** (Multi-frame Infrared Signal Accumulation) shifts the paradigm from background suppression to explicit target signal amplification. By robustly compensating for platform motion and coherently accumulating target energy across frames, MISA substantially improves the signal-to-noise ratio (SNR) in scenarios with relative motion.

The framework introduces two key modules:
1.  **Adaptive Multi-scale Suppression and Detection (AMSD)**: Employing a region-based alignment strategy to generate a reliable temporal prior even in texture-scarce scenes.
2.  **Adaptive Spatiotemporal Fusion (ASF)**: Using an asymmetric architecture to effectively integrate the amplified temporal prior with single-frame appearance features.




## Installation

### Prerequisites

- Python >= 3.8
- PyTorch >= 1.8.0
- OpenCV >= 4.6.0

### Setup

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/MISA.git
   cd MISA
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   **Note for Windows Users:**
   If you are running on Windows, the code automatically sets `OMP_NUM_THREADS=1` to avoid potential conflicts with OpenCV and OpenMP.

## Dataset Configuration (AMSD)

To use the Adaptive Multi-scale Suppression and Detection (AMSD) module, please organize your dataset according to the following structure. Each sequence should contain separate directories for `images` and `labels`.

```text
root_dir/
├── images/
│   ├── sequence_1/
│   │   ├── img_0001.png
│   │   ├── img_0002.png
│   │   └── ...
│   └── sequence_2/
│       ├── ...
├── labels/
│   ├── sequence_1/
│   │   ├── img_0001.txt
│   │   ├── img_0002.txt
│   │   └── ...
│   └── sequence_2/
│       ├── ...
```

- **images**: Contains the infrared image sequences.
- **labels**: Contains the corresponding label files (e.g., in YOLO format or other supported formats).

## Usage

### 1. Generate Temporal Prior (AMSD)

Before training, you must run the AMSD module to generate the motion-compensated masks (temporal prior).

```bash
python AMSD.py
```

Ensure you update the `root_dir` in `AMSD.py` to point to your dataset location.

### 2. Training

You can reproduce the training results using the provided `train.sh` script.

```bash
bash train.sh
```

Or run the training command manually:

```bash
python tools.py --mode train \
    --path_yaml MISA-r18.yaml \
    --data_path path/to/dataset.yaml \
    --device 0 \
    --project MISA_Project \
    --name MISA-Experiment
```

## Citation

If you find this work useful in your research, please cite:

```bibtex
---
```
