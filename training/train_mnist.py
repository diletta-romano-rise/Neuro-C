"""Train a Neuro-C network on MNIST.

Architecture : 784 -> 128 -> 10
Threshold    : 0.07
Training     : cascading learning rates with checkpoint on val_accuracy
Export       : mnist_neuroc.json (ternary weights + float scales)

For a richer CLI interface (single-stage training, augmentation, custom hidden
size), see main.py in the repo root.
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.datasets import mnist
from tensorflow.keras import regularizers

from neuro_c.layers import TernaryDense
from neuro_c.export import save_ternary_model

THRESHOLD = 0.07
HIDDEN_SIZE = 128
CHECKPOINT = "mnist_neuroc.keras"
EXPORT_JSON = "mnist_neuroc.json"

TRAINING_SCHEDULE = [
    (1e-3, 50),
    (1e-4, 100),
    (1e-5, 100),
    (1e-6, 100),
]

CUSTOM_OBJECTS = {"TernaryDense": TernaryDense}


def build_model():
    reg = regularizers.L1L2(l1=1e-4, l2=1e-4)
    return Sequential([
        Flatten(input_shape=(28, 28)),
        TernaryDense(HIDDEN_SIZE, threshold=THRESHOLD, kernel_regularizer=reg),
        Activation("relu"),
        TernaryDense(10, threshold=THRESHOLD),
    ])


def main():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    model = build_model()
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

    model = tf.keras.models.load_model(CHECKPOINT, custom_objects=CUSTOM_OBJECTS)
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {acc:.4f}")

    save_ternary_model(model, threshold=THRESHOLD, filename=EXPORT_JSON)


if __name__ == "__main__":
    main()
