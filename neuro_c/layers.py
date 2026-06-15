import tensorflow as tf
from tensorflow.keras.initializers import Constant, GlorotUniform


@tf.custom_gradient
def ternary_quantizer(x, threshold):
    """Ternary quantization {-1, 0, +1} with straight-through estimator."""
    y = tf.where(x > threshold, 1.0, tf.where(x < -threshold, -1.0, 0.0))

    def grad(dy, variables=None):
        return dy, None

    return y, grad


class TernaryDense(tf.keras.layers.Layer):
    """Neuro-C layer: ternary adjacency matrix + per-neuron trainable scale.

    Forward pass:
        W_ternary = sign(kernel) where |kernel| > threshold, else 0
        output = (input @ W_ternary) * scale
    """

    def __init__(
        self,
        units,
        threshold=0.07,
        scale_init=0.1,
        kernel_regularizer=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units = int(units)
        self.threshold = float(threshold)
        self.scale_init = float(scale_init)
        self.kernel_regularizer = tf.keras.regularizers.get(kernel_regularizer)

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(in_dim, self.units),
            initializer=GlorotUniform(),
            regularizer=self.kernel_regularizer,
            trainable=True,
        )
        self.scale = self.add_weight(
            name="scale",
            shape=(self.units,),
            initializer=Constant(self.scale_init),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        th = tf.constant(self.threshold, dtype=self.kernel.dtype)
        w_tern = ternary_quantizer(self.kernel, th)
        return tf.matmul(inputs, w_tern) * self.scale

    def get_config(self):
        config = super().get_config()
        config.update(
            units=self.units,
            threshold=self.threshold,
            scale_init=self.scale_init,
            kernel_regularizer=tf.keras.regularizers.serialize(self.kernel_regularizer),
        )
        return config


class TNNDense(tf.keras.layers.Layer):
    """Standard TNN layer: ternary adjacency, no per-neuron scale (baseline)."""

    def __init__(self, units, threshold=0.07, kernel_regularizer=None, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.threshold = float(threshold)
        self.kernel_regularizer = tf.keras.regularizers.get(kernel_regularizer)

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(in_dim, self.units),
            initializer=GlorotUniform(),
            regularizer=self.kernel_regularizer,
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        th = tf.constant(self.threshold, dtype=self.kernel.dtype)
        w_tern = ternary_quantizer(self.kernel, th)
        return tf.matmul(inputs, w_tern)

    def get_config(self):
        config = super().get_config()
        config.update(
            units=self.units,
            threshold=self.threshold,
            kernel_regularizer=tf.keras.regularizers.serialize(self.kernel_regularizer),
        )
        return config
