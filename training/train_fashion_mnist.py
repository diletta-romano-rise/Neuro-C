"""Train a Neuro-C network on FashionMNIST.

Architecture : 784 -> 256 -> 256 -> 10  (Dropout 0.2 after each hidden layer)
Threshold    : 0.05
Training     : cascading learning rates with checkpoint on val_accuracy
Export       : fashion_neuroc.json (ternary weights + float scales)
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Activation, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.datasets import fashion_mnist

from neuro_c.layers import TernaryDense
from neuro_c.export import save_ternary_model

THRESHOLD = 0.05
CHECKPOINT = "fashion_neuroc.keras"
EXPORT_JSON = "fashion_neuroc.json"

TRAINING_SCHEDULE = [
    (1e-3, 10),
    (1e-4, 50),
    (1e-5, 40),
    (1e-6, 10),
    (1e-7, 10),
    (1e-8, 10),
]

CUSTOM_OBJECTS = {"TernaryDense": TernaryDense}


def build_model():
    return Sequential([
        Flatten(input_shape=(28, 28)),
        TernaryDense(256, threshold=THRESHOLD),
        Activation("relu"),
        Dropout(0.2),
        TernaryDense(256, threshold=THRESHOLD),
        Activation("relu"),
        Dropout(0.2),
        TernaryDense(10, threshold=THRESHOLD),
    ])


def main():
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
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
