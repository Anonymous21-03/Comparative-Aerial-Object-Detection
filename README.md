# Comparative Analysis of Aerial Object Detectors

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/pytorch-1.12+-blue.svg)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/status-active-brightgreen.svg)]()

## Overview

This repository contains a comprehensive comparative analysis of three state-of-the-art object detection models—**Faster R-CNN**, **RetinaNet**, and **YOLOv3**—evaluated on three challenging satellite imagery datasets: **DIOR**, **DOTA**, and **NWPU-VHR10**.

The project evaluates these models based on critical performance metrics including mean Average Precision (mAP), Precision, Recall, and F1-Score, providing insights into their strengths, limitations, and real-world applicability in aerial image analysis.

### Key Findings

- **Faster R-CNN** emerged as the most consistent performer, achieving the highest overall mAP across all datasets (74.6% on NWPU-VHR10)
- **YOLOv3** demonstrated solid real-time performance with competitive accuracy, especially suited for speed-critical applications
- **RetinaNet** showed dataset-dependent performance, excelling on DIOR but struggling with dense object distributions in DOTA

## Project Motivation

Aerial object detection presents unique challenges:
- **Small, dense objects** across varying scales
- **Complex backgrounds** with occlusions
- **Inconsistent annotation formats** across datasets
- **Speed vs. Accuracy trade-offs** in real-world deployment

This project provides a **unified benchmark** for comparing detection models under standardized conditions, filling a critical gap in aerial imagery research.

## Dataset Information

### DIOR (Object Detection in Optical Remote Sensing Images)
- **Size:** ~23,000 images (2,000 used in this study)
- **Classes:** 20 object categories (vehicles, buildings, ships, etc.)
- **Format:** Original Pascal VOC XML → Converted to COCO JSON & YOLO format
- **Characteristics:** Geographically diverse, high intra-class variation

### DOTA (Dataset for Object Detection in Aerial Images)
- **Size:** 2,806 images (458 used in this study)
- **Classes:** 15 object categories (planes, ships, storage tanks, etc.)
- **Format:** Original rotated bounding boxes → Converted to axis-aligned boxes
- **Characteristics:** Densely distributed objects with orientation variations

### NWPU-VHR10 (Very High Resolution Aerial Image Dataset)
- **Size:** 800+ high-resolution images (650 used in this study)
- **Classes:** 10 object categories (airplanes, ships, vehicles, etc.)
- **Format:** Original TXT annotations → Converted to COCO JSON & YOLO format
- **Characteristics:** Small objects in complex scenes, rotation-invariant challenges

## Repository Structure

```
Aerial-Object-Detection-Analysis/
│
├── README.md                          # This file
├── project_report/
│   └── Report.pdf # Complete academic report
│             # COCO JSON & YOLO format
│
└── notebooks/
    ├── retinanet_dior.ipynb           # RetinaNet training on DIOR
    ├── retinanet_dota.ipynb           # RetinaNet training on DOTA
    ├── retinanet_nwpu.ipynb           # RetinaNet training on NWPU
    ├── yolov3_dior.ipynb              # YOLOv3 training on DIOR
    ├── yolov3_dota.ipynb              # YOLOv3 training on DOTA
    ├── yolov3_nwpu.ipynb              # YOLOv3 training on NWPU
    ├── faster_rcnn_dior.ipynb         # Faster R-CNN training on DIOR
    ├── faster_rcnn_dota.ipynb         # Faster R-CNN training on DOTA
    └── faster_rcnn_nwpu.ipynb         # Faster R-CNN training on NWPU
```

## Model Architectures

### Faster R-CNN
- **Framework:** Detectron2 + PyTorch
- **Backbone:** ResNet-101 + Feature Pyramid Network (FPN)
- **Type:** Two-stage detector
- **Strengths:** High precision, robust region proposal network, excellent recall
- **Best Performance:** 74.6% mAP on NWPU-VHR10

### YOLOv3
- **Framework:** Ultralytics YOLO (custom PyTorch implementation)
- **Backbone:** Darknet-53 with residual connections
- **Type:** Single-stage detector
- **Strengths:** Real-time inference speed, multi-scale detection, balanced performance
- **Best Performance:** 71.3% mAP on NWPU-VHR10

### RetinaNet
- **Framework:** Detectron2 + PyTorch
- **Backbone:** ResNet-50 + Feature Pyramid Network (FPN)
- **Type:** Single-stage detector with focal loss
- **Strengths:** Handles class imbalance, consistent on balanced datasets
- **Best Performance:** 73.2% mAP on DIOR

## Performance Comparison

### Overall Results

| Model | DIOR mAP | DOTA mAP | NWPU mAP | Avg Precision | Avg Recall | Best Use Case |
|-------|----------|----------|----------|---------------|-----------|---------------|
| **Faster R-CNN** | 74.5% | 70.2% | 74.6% | 72.0% | 58.5% | High-accuracy detection |
| **YOLOv3** | 70.5% | 67.1% | 71.3% | 72.7% | 47.3% | Real-time systems |
| **RetinaNet** | 73.2% | 3.63% | 66.5% | 31.9% | 9.6% | Balanced scenarios |

### Dataset-Wise Analysis

#### DIOR Dataset Performance
- **Winner:** Faster R-CNN (74.5% mAP)
- **Key Insight:** All models performed well on DIOR, suggesting diverse class distribution aids generalization
- **Object Sizes:** Better performance on large objects; small objects remained challenging

#### DOTA Dataset Performance  
- **Winner:** YOLOv3 (67.1% mAP)
- **Key Insight:** YOLOv3's multi-scale detection capabilities handled dense distributions better
- **Challenge:** Rotated bounding boxes required careful preprocessing; orientation variance affected all models

#### NWPU-VHR10 Dataset Performance
- **Winner:** Faster R-CNN (74.6% mAP)
- **Key Insight:** High-resolution data and diverse scales favored the two-stage approach
- **Object Sizes:** Significant performance drop on small objects across all models (AP: 0.19-0.44)

### Metric Breakdown

**Precision vs. Recall Trade-offs:**
- Faster R-CNN: 72% precision, 58.5% recall (balanced)
- YOLOv3: 72.7% precision, 47.3% recall (precision-focused)
- RetinaNet: 31.9% precision, 9.6% recall (inconsistent)

**F1-Score Analysis:**
- Faster R-CNN: 0.64 average F1-score
- YOLOv3: 0.55 average F1-score
- RetinaNet: 0.13 average F1-score

## Environment & Frameworks

### Software Requirements
```
Python 3.9+
PyTorch 1.12+
CUDA 11.3+ (optional, for GPU acceleration)
```

### Key Libraries
```
torch, torchvision          # Deep learning framework
detectron2                  # Object detection library (Faster R-CNN, RetinaNet)
ultralytics                 # YOLOv3 implementation
opencv-python              # Image processing
albumentations             # Data augmentation
pycocotools               # COCO dataset evaluation
matplotlib, seaborn       # Visualization
pandas, numpy             # Data processing
```

### Hardware Used
- **GPU:** NVIDIA Tesla T4 or P100 (16GB VRAM)
- **RAM:** 12-16GB
- **Storage:** 1TB SSD (for datasets + checkpoints)
- **Platform:** Google Colab (12-hour sessions with checkpointing)

## Data Preprocessing Pipeline

### Format Standardization
1. **Input Formats:** Pascal VOC XML, DOTA TXT, NWPU TXT
2. **Unified Format:** COCO JSON for Detectron2 models
3. **YOLO Format:** Normalized bounding boxes in TXT files for YOLOv3

### Augmentation Strategy
- Random horizontal/vertical flips
- Random rotations (±90°)
- Color jitter (brightness, contrast variations)
- Random crops and padding
- Multi-scale training (800px to 1333px)

### Train/Validation Split
- **80/20 split** stratified by object class
- Ensures rare class representation
- Prevents data leakage

## Training Details

### Hyperparameters

| Parameter | Faster R-CNN | YOLOv3 | RetinaNet |
|-----------|-------------|--------|-----------|
| Backbone | ResNet-101 | Darknet-53 | ResNet-50 |
| Learning Rate | 0.00025 | 0.001 → 0.0001 | 0.00025 |
| Batch Size | 4 | 16 | 4 |
| Epochs | 20 | 20 | 20 |
| Optimizer | SGD | SGD | SGD |
| Weight Decay | 0.0001 | 0.0005 | 0.0001 |

### Loss Functions

**Faster R-CNN:**
- Classification: Cross-entropy loss
- Localization: Smooth L1 loss
- Combined with RPN losses

**YOLOv3:**
- Objectness Loss (binary cross-entropy)
- Classification Loss (cross-entropy)
- Bounding Box Regression (MSE)

**RetinaNet:**
- Focal Loss for classification (addresses class imbalance)
- Smooth L1 Loss for bounding box regression

### Training Protocol
- **Checkpointing:** Every epoch with resume capability
- **Early Stopping:** If validation mAP plateaus for 5 consecutive epochs
- **Validation:** mAP, precision, recall computed after each epoch
- **Logging:** TensorBoard visualization + CSV exports

## Evaluation Metrics

### mAP (Mean Average Precision)
- Computed at IoU thresholds: 0.50 and 0.50:0.95
- Primary metric for model comparison
- Accounts for both precision and recall

### Per-Class Metrics
- Class-wise AP breakdown
- Identifies category-specific challenges
- Critical for imbalanced datasets

### Precision & Recall
- **Precision:** Ratio of true positives to all positive predictions
- **Recall:** Ratio of true positives to all ground truth objects
- **F1-Score:** Harmonic mean of precision and recall

### Object Size Analysis
- Performance stratified by object size (small, medium, large)
- Reveals model scalability challenges

## Key Findings & Insights

### 1. Model Consistency
**Faster R-CNN** maintained the most consistent performance across datasets, suggesting its two-stage architecture is robust to dataset variations and object distribution changes.

### 2. Speed vs. Accuracy Trade-off
**YOLOv3** offers ~10x faster inference than Faster R-CNN while maintaining competitive accuracy, making it ideal for real-time applications where slight precision loss is acceptable.

### 3. Small Object Detection Challenge
All models struggled with **small objects** (AP: 0.04-0.22 on DOTA). This is a fundamental challenge in aerial imagery and warrants specialized architectures or post-processing techniques.

### 4. Dataset Characteristics Impact
- **Diverse classes (DIOR):** All models performed well
- **Dense objects (DOTA):** Single-stage detectors (YOLOv3) fared better
- **High resolution (NWPU):** Two-stage detectors (Faster R-CNN) excelled

### 5. Focal Loss Effectiveness
**RetinaNet's inconsistent performance** suggests focal loss alone is insufficient for handling severe class imbalance in aerial datasets. Dataset-specific augmentation or class weighting is necessary.

## Challenges & Limitations

### 1. Hardware Constraints
- Limited to mid-tier GPU (16GB VRAM)
- Batch sizes restricted to 4-16 due to memory limitations
- Prevented exploration of larger models or batch sizes

### 2. Small Object Detection
- Consistent performance degradation on objects < 100 pixels
- Requires specialized approaches (e.g., Super-Resolution, specialized backbones)

### 3. Annotation Format Inconsistencies
- DOTA's rotated boxes required conversion to axis-aligned format
- Information loss during format conversion
- Manual validation needed to ensure consistency

### 4. Dataset Coverage
- Only three datasets evaluated
- Doesn't cover maritime, thermal, or nighttime imagery
- Geographic bias toward specific regions

### 5. Hyperparameter Tuning
- Limited to manual exploration due to computational constraints
- No systematic grid search or Bayesian optimization
- Results might improve with automated tuning

## Future Work Recommendations

### 1. **Advanced Architectures**
- **YOLOv8, YOLOv9:** Latest YOLO variants with improved small object detection
- **EfficientDet:** Better efficiency-accuracy trade-off
- **DETR/Swin Transformer:** Vision transformer-based detection

### 2. **Real-Time Deployment**
- Test on edge devices (Raspberry Pi, NVIDIA Jetson)
- Evaluate model quantization and pruning
- Measure inference time, power consumption, and memory footprint

### 3. **Model Ensembling**
- Combine predictions from multiple models
- Weighted averaging for improved robustness
- Expected improvement: 2-5% mAP

### 4. **Automated Hyperparameter Optimization**
- Implement Grid Search, Random Search, or Bayesian Optimization
- Use frameworks like Optuna or Ray Tune
- Expected improvement: 3-7% mAP

### 5. **Domain-Specific Enhancements**
- Fine-tune models on real-world aerial data
- Apply domain adaptation techniques (style transfer, synthetic data)
- Evaluate on thermal, multispectral, or SAR imagery

### 6. **Advanced Evaluation**
- Analyze inference time vs. accuracy Pareto frontier
- Compute energy efficiency metrics
- Implement rotation-invariant evaluation for DOTA

## Installation & Setup

### Prerequisites
```bash
# Clone the repository
git clone https://github.com/yourusername/Aerial-Object-Detection-Analysis.git
cd Aerial-Object-Detection-Analysis

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements File
Create `requirements.txt`:
```
torch==1.12.0
torchvision==0.13.0
detectron2==0.6
ultralytics
opencv-python==4.6.0.66
albumentations==1.3.0
pycocotools==2.0.4
matplotlib==3.5.2
seaborn==0.11.2
pandas==1.4.3
numpy==1.23.1
tensorboard==2.9.1
```

### Quick Start

1. **Download Datasets:**
   - Download DIOR, DOTA, NWPU-VHR10 from official sources
   - Place in `datasets/` folder following the repository structure

2. **Prepare Data:**
   - Run data conversion scripts to create COCO and YOLO formats
   - Verify with manual spot-checks on 5% of samples

3. **Run Training:**
   - Open corresponding Jupyter notebook from `notebooks/` folder
   - Update dataset paths in notebook
   - Execute cells sequentially
   - Monitor training via TensorBoard or loss curves

4. **Evaluate Results:**
   - Comparison tables and plots auto-generated after training
   - Results saved to `results/` directory
   - Visualizations include training curves and prediction overlays

## Notebook Descriptions

### RetinaNet Notebooks
- `retinanet_dior.ipynb`: Complete training pipeline for RetinaNet on DIOR
- `retinanet_dota.ipynb`: RetinaNet training with DOTA's rotated boxes
- `retinanet_nwpu.ipynb`: RetinaNet evaluation on high-resolution NWPU data

### YOLOv3 Notebooks
- `yolov3_dior.ipynb`: YOLOv3 training with multi-scale data augmentation
- `yolov3_dota.ipynb`: YOLOv3 on densely distributed objects
- `yolov3_nwpu.ipynb`: YOLOv3 performance on small-object-heavy NWPU

### Faster R-CNN Notebooks
- `faster_rcnn_dior.ipynb`: Full two-stage detection pipeline on DIOR
- `faster_rcnn_dota.ipynb`: Faster R-CNN handling of complex object distributions
- `faster_rcnn_nwpu.ipynb`: Best-performing model on NWPU-VHR10

## Results & Visualizations

All results are organized in the following structure:
```
results/
├── training_logs/           # TensorBoard logs
├── checkpoints/             # Saved model weights
├── evaluation_metrics/       # CSV files with per-epoch metrics
└── visualizations/
    ├── loss_curves/         # Training loss progression
    ├── precision_recall/    # PR curves per model/dataset
    ├── predictions/         # Bounding box overlays
    └── comparison_plots/    # Cross-model comparisons
```

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{aerial_object_detection_2025,
  title={Comparative Analysis of Aerial Object Detectors},
  author={Saumya Bansal and Tanya Sharma and Rahul Pardasani},
  year={2025},
  institution={Jaypee Institute of Information Technology},
  note={Supervised by Ms. Minal Tandekar}
}
```

## Contact & Contributions

For questions, improvements, or collaboration:
- **Issues:** Report bugs or request features via GitHub Issues
- **Pull Requests:** Submit improvements with clear descriptions
- **Email:** [Your contact email]

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Supervisor:** Ms. Minal Tandekar, Assistant Professor, JIIT Noida
- **Frameworks:** PyTorch, Detectron2, Ultralytics
- **Datasets:** DIOR, DOTA, NWPU-VHR10 authors and maintainers
- **References:** All 11 literature sources cited in the project report

## Related Resources

- **DIOR Dataset:** [https://gcheng-nwpu.github.io/](https://gcheng-nwpu.github.io/)
- **DOTA Dataset:** [https://captain-whu.github.io/DOTA/](https://captain-whu.github.io/DOTA/)
- **NWPU-VHR10 Dataset:** [https://github.com/chaozhong2010/NWPU_VHR-10_dataset](https://github.com/chaozhong2010/NWPU_VHR-10_dataset)
- **PyTorch:** [https://pytorch.org/](https://pytorch.org/)
- **Detectron2:** [https://github.com/facebookresearch/detectron2](https://github.com/facebookresearch/detectron2)
- **Ultralytics YOLO:** [https://github.com/ultralytics/yolov3](https://github.com/ultralytics/yolov3)

---

**Last Updated:** November 2025  
**Project Status:** Completed (Academic Research)  
**Maintainers:** Rahul Pardasani, Tanya Sharma, Saumya Bansal