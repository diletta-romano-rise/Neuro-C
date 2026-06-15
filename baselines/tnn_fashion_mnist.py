"""TNN baseline on FashionMNIST (no per-neuron scale; comparison against Neuro-C).

Architecture : 784 -> 512 -> 10
Threshold    : 0.05
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras import regularizers

from neuro_c.layers import TNNDense

THRESHOLD = 0.05
CHECKPOINT = "fashion_tnn.keras"

TRAINING_SCHEDULE = [
    (1e-3, 10),
    (1e-4, 50),
    (1e-5, 40),
    (1e-6, 10),
    (1e-7, 10),
    (1e-8, 10),
]


def main():
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    model = Sequential([
        Flatten(input_shape=(28, 28)),
        TNNDense(512, threshold=THRESHOLD, kernel_regularizer=regularizers.l2(3e-5)),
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
    print(f"TNN FashionMNIST test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
