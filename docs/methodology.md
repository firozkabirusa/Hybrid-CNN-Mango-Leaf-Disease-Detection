# Methodology

**Author:** Md Firoz Kabir

## 1. Data Pipeline

1. **Acquisition.** 7,525 mango leaf images across 8 disease classes captured under controlled illumination and consistent background.
2. **Train/test split.** 4,000 training, 3,525 testing.
3. **Resize.** All images resized to 224 × 224.
4. **Normalisation.** Pixel intensities rescaled to [0, 1].
5. **Augmentation (training only):**
   - Random brightness (factor 0.3)
   - Random rotation (±20°)
   - Random horizontal + vertical flip

## 2. Backbones

| Backbone | Role |
|---|---|
| VGG19 | Standalone baseline |
| MobileNetB1 | Standalone baseline; classifier head in hybrid 1 |
| EfficientNetB1 | Standalone + branch in proposed hybrid |
| VGG16 | Feature extractor in hybrid 1 |
| ResNet50V2 | Branch in proposed hybrid (residual feature extraction) |

All backbones initialised with ImageNet weights with their convolutional layers frozen during the initial training stage.

## 3. Hybrid Architectures

### 3.1 Hybrid 1 — VGG16 + MobileNetB1
- Two parallel feature streams.
- Global Average Pooling on each.
- Concatenation → Dense(512, ReLU) → Dropout(0.4) → Dense(256, ReLU) → Dropout(0.3) → Softmax(8).

### 3.2 Hybrid 2 (proposed) — ResNet50V2 + EfficientNetB1
- ResNet50V2 captures residual / deep semantic features.
- EfficientNetB1 supplies compound-scaled efficient features.
- GAP + Concatenate → BatchNorm → Dense(512, ReLU) → Dropout(0.4) → Dense(256, ReLU) → Dropout(0.3) → Softmax(8).

## 4. Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimiser | Adam |
| Loss | Categorical cross-entropy |
| Batch size | 32 |
| Epochs | 50 (early stopping, patience 8) |
| Initial LR | 1e-4 |
| LR schedule | ReduceLROnPlateau (factor 0.5, patience 4) |
| Validation split | 15% of training set |

## 5. Hyperparameter Tuning

Two complementary strategies:

- **Hyperband.** Resource-allocation algorithm. Many configurations sampled with small budget; survivors get a larger budget. Tuned learning rate, batch size, epochs, dropout.
- **Bayesian Optimization.** Probabilistic surrogate model over the objective. Tuned learning rate, momentum, L2 regularisation strength, dense layer count.

## 6. Evaluation

- Per-class precision, recall, F1.
- Macro and weighted averages.
- Confusion matrix.
- Training / validation loss + accuracy curves.

## 7. Result

The proposed **ResNet50V2 + EfficientNetB1** hybrid achieves **100% test accuracy** across all 8 classes (800 test images), outperforming every standalone CNN baseline and every classical ML baseline (Naive Bayes, Decision Tree, KNN, Voting Classifier).
