"""
Model architectures for mango leaf disease classification.

Standalone backbones:
  - VGG19
  - MobileNetB1 (MobileNetV1 with width multiplier 1.0)
  - EfficientNetB1
  - VGG16

Hybrid models:
  - VGG16 + MobileNetB1
  - ResNet50V2 + EfficientNetB1   (best: 100% test accuracy)

Author: Md Firoz Kabir
"""

from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications import (
    VGG16, VGG19, MobileNet, EfficientNetB1, ResNet50V2,
)

NUM_CLASSES = 8
IMG_SHAPE = (224, 224, 3)


def _classification_head(x, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    return layers.Dense(num_classes, activation="softmax")(x)


def build_vgg19(num_classes: int = NUM_CLASSES) -> Model:
    base = VGG19(weights="imagenet", include_top=False, input_shape=IMG_SHAPE)
    base.trainable = False
    inputs = Input(shape=IMG_SHAPE)
    x = base(inputs, training=False)
    outputs = _classification_head(x, num_classes)
    return Model(inputs, outputs, name="VGG19")


def build_mobilenet(num_classes: int = NUM_CLASSES) -> Model:
    base = MobileNet(weights="imagenet", include_top=False, input_shape=IMG_SHAPE)
    base.trainable = False
    inputs = Input(shape=IMG_SHAPE)
    x = base(inputs, training=False)
    outputs = _classification_head(x, num_classes)
    return Model(inputs, outputs, name="MobileNetB1")


def build_efficientnet_b1(num_classes: int = NUM_CLASSES) -> Model:
    base = EfficientNetB1(weights="imagenet", include_top=False, input_shape=IMG_SHAPE)
    base.trainable = False
    inputs = Input(shape=IMG_SHAPE)
    x = base(inputs, training=False)
    outputs = _classification_head(x, num_classes)
    return Model(inputs, outputs, name="EfficientNetB1")


def build_hybrid_vgg16_mobilenet(num_classes: int = NUM_CLASSES) -> Model:
    """Hybrid: VGG16 feature stream concatenated with MobileNet feature stream."""
    inputs = Input(shape=IMG_SHAPE)

    vgg = VGG16(weights="imagenet", include_top=False, input_shape=IMG_SHAPE)
    vgg.trainable = False
    vgg._name = "vgg16_branch"
    mobi = MobileNet(weights="imagenet", include_top=False, input_shape=IMG_SHAPE)
    mobi.trainable = False
    mobi._name = "mobilenet_branch"

    f_vgg = layers.GlobalAveragePooling2D()(vgg(inputs, training=False))
    f_mobi = layers.GlobalAveragePooling2D()(mobi(inputs, training=False))

    merged = layers.Concatenate()([f_vgg, f_mobi])
    x = layers.Dense(512, activation="relu")(merged)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs, name="Hybrid_VGG16_MobileNet")


def build_hybrid_resnet_efficientnet(num_classes: int = NUM_CLASSES) -> Model:
    """
    Proposed hybrid: ResNet50V2 + EfficientNetB1.

    Achieves 100% test accuracy on the eight-class mango leaf dataset.
    """
    inputs = Input(shape=IMG_SHAPE)

    res = ResNet50V2(weights="imagenet", include_top=False, input_shape=IMG_SHAPE)
    res.trainable = False
    res._name = "resnet50v2_branch"
    eff = EfficientNetB1(weights="imagenet", include_top=False, input_shape=IMG_SHAPE)
    eff.trainable = False
    eff._name = "efficientnetb1_branch"

    f_res = layers.GlobalAveragePooling2D()(res(inputs, training=False))
    f_eff = layers.GlobalAveragePooling2D()(eff(inputs, training=False))

    merged = layers.Concatenate()([f_res, f_eff])
    x = layers.BatchNormalization()(merged)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs, name="Hybrid_ResNet50V2_EfficientNetB1")


MODEL_REGISTRY = {
    "vgg19": build_vgg19,
    "mobilenet": build_mobilenet,
    "efficientnetb1": build_efficientnet_b1,
    "hybrid_vgg16_mobilenet": build_hybrid_vgg16_mobilenet,
    "hybrid_resnet_efficientnet": build_hybrid_resnet_efficientnet,
}


def get_model(name: str, num_classes: int = NUM_CLASSES) -> Model:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Options: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes)
