"""
Hyperparameter tuning with Hyperband and Bayesian Optimization.

Targets:
  - learning rate
  - batch size
  - dropout rate
  - dense unit count

Author: Md Firoz Kabir
"""

import argparse
import os

import keras_tuner as kt
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications import ResNet50V2, EfficientNetB1

from data_loader import build_train_generator

IMG_SHAPE = (224, 224, 3)
NUM_CLASSES = 8


def build_tunable_model(hp):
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

    units_1 = hp.Int("units_1", min_value=128, max_value=768, step=128)
    units_2 = hp.Int("units_2", min_value=64, max_value=384, step=64)
    dropout_1 = hp.Float("dropout_1", 0.2, 0.5, step=0.1)
    dropout_2 = hp.Float("dropout_2", 0.1, 0.4, step=0.1)
    lr = hp.Float("lr", 1e-5, 1e-3, sampling="log")

    x = layers.BatchNormalization()(merged)
    x = layers.Dense(units_1, activation="relu")(x)
    x = layers.Dropout(dropout_1)(x)
    x = layers.Dense(units_2, activation="relu")(x)
    x = layers.Dropout(dropout_2)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["hyperband", "bayesian"], default="hyperband")
    p.add_argument("--train_dir", default="data/train")
    p.add_argument("--max_epochs", type=int, default=50)
    p.add_argument("--max_trials", type=int, default=20)
    p.add_argument("--out_dir", default="tuner_results")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_gen, val_gen = build_train_generator(args.train_dir, batch_size=32)

    if args.method == "hyperband":
        tuner = kt.Hyperband(
            build_tunable_model,
            objective="val_accuracy",
            max_epochs=args.max_epochs,
            factor=3,
            directory=args.out_dir,
            project_name="mango_hyperband",
        )
    else:
        tuner = kt.BayesianOptimization(
            build_tunable_model,
            objective="val_accuracy",
            max_trials=args.max_trials,
            directory=args.out_dir,
            project_name="mango_bayesian",
        )

    tuner.search(
        train_gen,
        validation_data=val_gen,
        epochs=args.max_epochs,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
    )

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    print("Best hyperparameters:")
    for k, v in best_hp.values.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
