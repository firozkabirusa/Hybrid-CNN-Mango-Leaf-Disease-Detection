"""
Data loading and augmentation for mango leaf disease classification.

Author: Md Firoz Kabir
"""

import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

CLASS_NAMES = [
    "Anthracnose",
    "Bacterial Canker",
    "Cutting Weevil",
    "Die Back",
    "Gall Midge",
    "Healthy",
    "Powdery Mildew",
    "Sooty Mould",
]

IMG_SIZE = (224, 224)


def build_train_generator(train_dir: str, batch_size: int = 32):
    """
    Augmented training generator.

    Augmentations match the paper:
      - random brightness adjustment (0.3)
      - random rotation (20 degrees)
      - random horizontal + vertical flipping
      - rescale pixel intensity to [0, 1]
    """
    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        brightness_range=(0.7, 1.3),
        horizontal_flip=True,
        vertical_flip=True,
        validation_split=0.15,
    )
    train_gen = datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        subset="training",
        shuffle=True,
    )
    val_gen = datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        subset="validation",
        shuffle=False,
    )
    return train_gen, val_gen


def build_test_generator(test_dir: str, batch_size: int = 32):
    """Test generator (no augmentation, only rescale)."""
    datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    return datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=False,
    )


def count_per_class(directory: str) -> dict:
    counts = {}
    for cls in CLASS_NAMES:
        path = os.path.join(directory, cls)
        if os.path.isdir(path):
            counts[cls] = len(os.listdir(path))
    return counts
