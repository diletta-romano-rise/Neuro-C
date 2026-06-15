"""TNN baseline on CIFAR-5 (no per-neuron scale; comparison against Neuro-C).

Architecture : 3072 -> 128 -> 128 -> 128 -> 256 -> 5
Threshold    : 0.04
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.datasets import cifar10
from tensorflow.keras import regularizers

from neuro_c.layers import TNNDense

THRESHOLD = 0.04
CHECKPOINT = "cifar5_tnn.keras"


def load_cifar5():
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    y_train, y_test = y_train.flatten(), y_test.flatten()

    selected = [0, 1, 2, 3, 4]
    train_mask = np.isin(y_train, selected)
    test_mask = np.isin(y_test, selected)
    x_train, y_train = x_train[train_mask], y_train[train_mask]
    x_test, y_test = x_test[test_mask], y_test[test_mask]

    label_map = {c: i for i, c in enumerate(sorted(selected))}
    y_train = np.vectorize(label_map.get)(y_train)
    y_test = np.vectorize(label_map.get)(y_test)

    return (x_train.astype("float32") / 255.0, y_train), (x_test.astype("float32") / 255.0, y_test)


def main():
    (x_train, y_train), (x_test, y_test) = load_cifar5()

    reg = regularizers.l2(1e-4)
    model = Sequential([
        Flatten(input_shape=(32, 32, 3)),
        TNNDense(128, threshold=THRESHOLD, kernel_regularizer=reg),
        Activation("relu"),
        TNNDense(128, threshold=THRESHOLD, kernel_regularizer=reg),
        Activation("relu"),
        TNNDense(128, threshold=THRESHOLD, kernel_regularizer=reg),
        Activation("relu"),
        TNNDense(256, threshold=THRESHOLD, kernel_regularizer=reg),
        Activation("relu"),
        TNNDense(5, threshold=THRESHOLD),
    ])

    checkpoint = ModelCheckpoint(
        CHECKPOINT, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1
    )

    for lr, epochs in [(1e-3, 20), (1e-4, 50), (1e-5, 60), (1e-6, 70)]:
        model.compile(
            optimizer=Adam(learning_rate=lr),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
        model.fit(
            x_train, y_train,
            batch_size=64,
            epochs=epochs,
            validation_data=(x_test, y_test),
            callbacks=[checkpoint],
        )

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"TNN CIFAR-5 test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
