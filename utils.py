"""Utility helpers — kept for compatibility; prefer importing from neuro_c directly."""

import tensorflow as tf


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
