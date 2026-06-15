#!/usr/bin/env python3
"""Neuro-C MNIST training and export — command-line interface.

Usage examples:
  python main.py --train
  python main.py --train --reg l1 --l1 1e-4
  python main.py --train --augment --epochs 50 --lr 1e-4
  python main.py --load best.keras --export model.json
  python main.py --load best.keras --export model.json --to-c firmware/Core/Inc/network_data.h
"""

import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from neuro_c.layers import TernaryDense
from neuro_c.export import save_ternary_model
from neuro_c.convert import json_to_c_header


def make_kernel_regularizer(kind="l1l2", l1=1e-4, l2=1e-4):
    kind = (kind or "none").lower()
    if kind == "none":
        return None
    if kind == "l1":
        return tf.keras.regularizers.L1(l1)
    if kind == "l2":
        return tf.keras.regularizers.L2(l2)
    if kind == "l1l2":
        return tf.keras.regularizers.L1L2(l1=l1, l2=l2)
    raise ValueError(f"Unknown regularizer: {kind!r}. Use none|l1|l2|l1l2")


class SparsityCallback(tf.keras.callbacks.Callback):
    """Prints ternary-weight sparsity at the end of each epoch."""

    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def on_epoch_end(self, epoch, logs=None):
        total_nz, total = 0, 0
        for layer in self.model.layers:
            if isinstance(layer, TernaryDense):
                W = layer.kernel.numpy()
                mask = np.abs(W) > self.threshold
                total_nz += int(mask.sum())
                total += int(W.size)
        sparsity = 100.0 * (1.0 - total_nz / max(total, 1))
        print(f"  non-zero {total_nz}/{total} ({sparsity:.1f}% sparsity)")


def build_model(hidden_units, threshold, reg_kind, l1, l2, activation):
    kernel_reg = make_kernel_regularizer(reg_kind, l1=l1, l2=l2)
    layers = [tf.keras.layers.Flatten(input_shape=(28, 28))]
    for h in hidden_units:
        layers.append(TernaryDense(h, threshold=threshold, kernel_regularizer=kernel_reg))
        layers.append(tf.keras.layers.Activation(activation))
    layers.append(TernaryDense(10, threshold=threshold, kernel_regularizer=kernel_reg))
    return tf.keras.Sequential(layers, name="neuroc_mlp")


def parse_hidden(s):
    return tuple(int(t) for t in s.replace(",", " ").split())


def main():
    ap = argparse.ArgumentParser(description="Neuro-C MNIST")
    ap.add_argument("--seed",      type=int,   default=123)
    ap.add_argument("--threshold", type=float, default=0.07)

    ap.add_argument("--hidden",     type=str,   default="128",
                    help='Hidden units, e.g. "128" or "256,256"')
    ap.add_argument("--activation", type=str,   default="relu")

    ap.add_argument("--reg",  type=str,   default="l1l2", help="none|l1|l2|l1l2")
    ap.add_argument("--l1",   type=float, default=1e-4)
    ap.add_argument("--l2",   type=float, default=1e-4)

    ap.add_argument("--train",   action="store_true")
    ap.add_argument("--epochs",  type=int,   default=50)
    ap.add_argument("--batch",   type=int,   default=64)
    ap.add_argument("--lr",      type=float, default=1e-4)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--rotation", type=float, default=10.0)
    ap.add_argument("--shift",    type=float, default=0.1)

    ap.add_argument("--save",   type=str, default="best.keras")
    ap.add_argument("--load",   type=str, default="")
    ap.add_argument("--export", type=str, default="")
    ap.add_argument("--to-c",   type=str, default="",
                    help="Also run convert.py on --export output to produce this C header")

    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    custom_objects = {"TernaryDense": TernaryDense}

    if args.load:
        model = tf.keras.models.load_model(args.load, custom_objects=custom_objects)
        print(f"Loaded model from {args.load}")
    else:
        model = build_model(
            hidden_units=parse_hidden(args.hidden),
            threshold=args.threshold,
            reg_kind=args.reg,
            l1=args.l1,
            l2=args.l2,
            activation=args.activation,
        )
        model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    if args.train:
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0

        ckpt = ModelCheckpoint(
            args.save, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1
        )
        sparsity = SparsityCallback(threshold=args.threshold)

        if args.augment:
            datagen = ImageDataGenerator(
                rotation_range=args.rotation,
                width_shift_range=args.shift,
                height_shift_range=args.shift,
            )
            datagen.fit(x_train)
            model.fit(
                datagen.flow(x_train, y_train, batch_size=args.batch),
                epochs=args.epochs,
                validation_data=(x_test, y_test),
                callbacks=[ckpt, sparsity],
            )
        else:
            model.fit(
                x_train, y_train,
                batch_size=args.batch,
                epochs=args.epochs,
                validation_data=(x_test, y_test),
                callbacks=[ckpt, sparsity],
            )

    if args.export:
        save_ternary_model(model, threshold=args.threshold, filename=args.export)
        if args.to_c:
            json_to_c_header(args.export, args.to_c)


if __name__ == "__main__":
    main()
