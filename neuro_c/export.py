"""Export a trained Neuro-C model to JSON for downstream use.

JSON schema:
    {
        "threshold": float,
        "layers": [
            {
                "name":           str,
                "in_dim":         int,
                "out_dim":        int,
                "ternary_weights": [[int, ...], ...],   # shape (in_dim, out_dim)
                "scale":          [float, ...]           # shape (out_dim,)
            },
            ...
        ]
    }
"""

import json
import numpy as np
from .layers import TernaryDense


def save_ternary_model(model, threshold: float, filename: str = "model.json") -> None:
    """Export a Neuro-C model to JSON (ternary weights + float scales)."""
    out = {"threshold": float(threshold), "layers": []}

    for layer in model.layers:
        if not isinstance(layer, TernaryDense):
            continue
        W = layer.kernel.numpy()
        W_ternary = np.where(W > threshold, 1, np.where(W < -threshold, -1, 0)).astype(np.int8)
        entry = {
            "name":            layer.name,
            "in_dim":          int(W.shape[0]),
            "out_dim":         int(W.shape[1]),
            "ternary_weights": W_ternary.tolist(),
            "scale":           layer.scale.numpy().tolist(),
        }
        out["layers"].append(entry)

    with open(filename, "w") as f:
        json.dump(out, f)
    print(f"Saved ternary model to '{filename}'")
