"""TNN baseline on MNIST (no per-neuron scale; comparison against Neuro-C).

Architecture : 784 -> 128 -> 10
Threshold    : 0.07
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.datasets import mnist
from tensorflow.keras import regularizers

from neuro_c.layers import TNNDense

THRESHOLD = 0.07
CHECKPOINT = "mnist_tnn.keras"

CUSTOM_OBJECTS = {"TNNDense": TNNDense}

TRAINING_SCHEDULE = [
    (1e-3, 50),
    (1e-4, 100),
    (1e-5, 100),
    (1e-6, 100),
]


def main():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    reg = regularizers.L1L2(l1=1e-4, l2=1e-4)
    model = Sequential([
        Flatten(input_shape=(28, 28)),
        TNNDense(128, threshold=THRESHOLD, kernel_regularizer=reg),
        Activation("relu"),
        TNNDense(10, threshold=THRESHOLD),
    ])

    checkpoint = ModelCheckpoint(
        CHECKPOINT, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1
    )

    for lr, epochs in TRAINING_SCHEDULE:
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
    print(f"TNN MNIST test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
