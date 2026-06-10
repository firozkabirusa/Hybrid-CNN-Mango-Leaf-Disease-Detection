# Hybrid Convolutional Neural Networks for Enhanced Detection of Mango Leaf Diseases

**Author:** Md Firoz Kabir
**Affiliation:** Master's in Information Technology, University of the Cumberlands, USA
**Contact:** firozkabirusa@gmail.com

---

## Abstract

Effective disease control and guarantee of high-quality mango production depend on the classification of mango leaf diseases. This work leverages Convolutional Neural Networks (CNNs) and hybrid deep learning models to classify eight categories of mango leaf conditions: **Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy, Powdery Mildew, and Sooty Mould**.

The proposed pipeline:
1. Feature extraction using **VGG19** and **MobileNetB1**.
2. Hybrid architectures: **VGG16 + MobileNetB1** and **ResNet50V2 + EfficientNetB1**.
3. Data augmentation: random brightness (0.3), random rotation (20°), random flipping.
4. Hyperparameter tuning using **Hyperband** and **Bayesian Optimization**.

The hybrid **ResNet50V2 + EfficientNetB1** model achieved **100% test accuracy** across all eight classes.

---

## Dataset

| Property | Value |
|----------|-------|
| Total images | 7,525 |
| Training set | 4,000 |
| Testing set | 3,525 |
| Classes | 8 |
| Image size | 224 × 224 × 3 |

Classes: `Anthracnose`, `Bacterial Canker`, `Cutting Weevil`, `Die Back`, `Gall Midge`, `Healthy`, `Powdery Mildew`, `Sooty Mould`.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   ├── data_loader.py        # dataset loading + augmentation
│   ├── models.py             # VGG19, MobileNetB1, hybrid architectures
│   ├── train.py              # training loop with K-fold
│   ├── evaluate.py           # confusion matrix, classification report
│   ├── tuner.py              # Hyperband + Bayesian Optimization
│   └── utils.py              # plotting, metrics helpers
├── results/
│   ├── classification_report_efficientnetb1.txt
│   ├── classification_report_hybrid_resnet_efficientnet.txt
│   ├── classification_report_hybrid_vgg16_mobilenet.txt
│   └── metrics.json
└── docs/
    └── methodology.md
```

---

## Results

### EfficientNetB1 (standalone)

| Disease | Precision | Recall | F1 | Support |
|---------|-----------|--------|----|----|
| Anthracnose | 0.97 | 0.91 | 0.94 | 74 |
| Bacterial Canker | 0.99 | 0.99 | 0.99 | 79 |
| Cutting Weevil | 1.00 | 1.00 | 1.00 | 83 |
| Die Back | 0.97 | 1.00 | 0.99 | 73 |
| Gall Midge | 0.89 | 0.96 | 0.92 | 75 |
| Healthy | 0.97 | 0.99 | 0.98 | 77 |
| Powdery Mildew | 0.95 | 0.97 | 0.96 | 65 |
| Sooty Mould | 0.94 | 0.88 | 0.91 | 74 |
| **Accuracy** | | | **0.96** | 600 |

### Hybrid: ResNet50V2 + EfficientNetB1 (proposed)

| Disease | Precision | Recall | F1 | Support |
|---------|-----------|--------|----|----|
| Anthracnose | 1.00 | 1.00 | 1.00 | 98 |
| Bacterial Canker | 1.00 | 1.00 | 1.00 | 96 |
| Cutting Weevil | 1.00 | 1.00 | 1.00 | 102 |
| Die Back | 1.00 | 1.00 | 1.00 | 104 |
| Gall Midge | 1.00 | 1.00 | 1.00 | 101 |
| Healthy | 1.00 | 1.00 | 1.00 | 104 |
| Powdery Mildew | 0.99 | 1.00 | 0.99 | 99 |
| Sooty Mould | 1.00 | 0.99 | 0.99 | 96 |
| **Accuracy** | | | **1.00** | 800 |

### Comparison Summary

| Model | Accuracy |
|-------|----------|
| Multinomial Naive Bayes | 50.50% |
| Decision Tree | 57.63% |
| Voting Classifier | 61.75% |
| KNN | 64.63% |
| VGG-19 | 79.00% |
| EfficientNetB1 | 96.00% |
| Hybrid VGG16 + MobileNetB1 | 99.00% |
| **Hybrid ResNet50V2 + EfficientNetB1** | **100.00%** |

---

## Installation

```bash
git clone https://github.com/firozkabirusa/Hybrid-CNN-Mango-Leaf-Disease-Detection.git
cd Hybrid-CNN-Mango-Leaf-Disease-Detection
pip install -r requirements.txt
```

## Usage

```bash
# Train hybrid ResNet50V2 + EfficientNetB1
python src/train.py --model hybrid_resnet_efficientnet --epochs 50 --batch_size 32

# Evaluate
python src/evaluate.py --weights checkpoints/best.h5 --test_dir data/test

# Hyperparameter tuning
python src/tuner.py --method hyperband --max_epochs 50
```

---

## Citation

```bibtex
@article{kabir2024mango,
  title  = {Hybrid Convolutional Neural Networks for Enhanced Detection of Mango Leaf Diseases},
  author = {Kabir, Md Firoz},
  year   = {2024}
}
```

## License

MIT License — see [LICENSE](LICENSE).
