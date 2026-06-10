"""
Training entry point.

Author: Md Firoz Kabir
"""

import argparse
import os
import json

import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
)

from data_loader import build_train_generator
from models import get_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="hybrid_resnet_efficientnet",
                   choices=[
                       "vgg19", "mobilenet", "efficientnetb1",
                       "hybrid_vgg16_mobilenet", "hybrid_resnet_efficientnet",
                   ])
    p.add_argument("--train_dir", default="data/train")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out_dir", default="checkpoints")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_gen, val_gen = build_train_generator(args.train_dir, args.batch_size)
    model = get_model(args.model)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(args.out_dir, f"{args.model}_best.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-7),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    history_path = os.path.join(args.out_dir, f"{args.model}_history.json")
    with open(history_path, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    print(f"Saved best weights and history to {args.out_dir}/")


if __name__ == "__main__":
    main()
