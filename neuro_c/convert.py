"""Convert a Neuro-C JSON export to a C header for STM32 inference.

Encoding (block-based CSC):
  The input vector is split into 256-element blocks (up to 4 blocks, matching
  the firmware).  Within each block, positive and negative connections are stored
  as flat uint8 arrays of absolute indices.  A col-pointer array of size
  (output_size + 1) stores the *count* of connections per output neuron; index 0
  is a sentinel 0 and col_pointer[j+1] gives the count for neuron j.

  Scale values (float) are quantized to int8 via per-layer max-abs normalization.

Usage:
    python -m neuro_c.convert model.json firmware/Core/Inc/network_data.h
"""

import json
import sys
import numpy as np

BLOCK_SIZE = 256
MAX_BLOCKS = 4


def _quantize_scales(scale_float: np.ndarray, target_max: int = 100) -> np.ndarray:
    max_abs = float(np.max(np.abs(scale_float)))
    if max_abs == 0:
        return np.zeros_like(scale_float, dtype=np.int8)
    q = np.round(scale_float / max_abs * target_max).astype(np.int32)
    return np.clip(q, -127, 127).astype(np.int8)


def _encode_layer(W_ternary: np.ndarray, scale_float: np.ndarray, layer_idx: int):
    """Return (C-code string, n_in, n_out, n_blocks)."""
    n_in, n_out = W_ternary.shape
    n_blocks = min((n_in + BLOCK_SIZE - 1) // BLOCK_SIZE, MAX_BLOCKS)

    lines = []
    scale_i8 = _quantize_scales(scale_float)
    vals = ", ".join(str(int(v)) for v in scale_i8)
    lines.append(f"static const int8_t scale_layer{layer_idx}[{n_out}] = {{{vals}}};")

    for b in range(n_blocks):
        start = b * BLOCK_SIZE
        end = min(start + BLOCK_SIZE, n_in)
        W_block = W_ternary[start:end, :]

        pos_idx, neg_idx, pos_cnt, neg_cnt = [], [], [], []
        for col in range(n_out):
            col_w = W_block[:, col]
            p = np.where(col_w == 1)[0].tolist()
            n = np.where(col_w == -1)[0].tolist()
            pos_idx.extend(p)
            neg_idx.extend(n)
            pos_cnt.append(len(p))
            neg_cnt.append(len(n))

        pos_ptr = [0] + pos_cnt
        neg_ptr = [0] + neg_cnt

        def arr(name, dtype, values):
            sz = max(len(values), 1)
            body = ", ".join(str(v) for v in values) if values else "0"
            return f"static const {dtype} {name}[{sz}] = {{{body}}};"

        lines.append(arr(f"pos_index_{b}_layer{layer_idx}",       "uint8_t", pos_idx))
        lines.append(arr(f"pos_col_pointer_{b}_layer{layer_idx}", "uint8_t", pos_ptr))
        lines.append(arr(f"neg_index_{b}_layer{layer_idx}",       "uint8_t", neg_idx))
        lines.append(arr(f"neg_col_pointer_{b}_layer{layer_idx}", "uint8_t", neg_ptr))

    return "\n".join(lines), n_in, n_out, n_blocks


def json_to_c_header(json_path: str, output_path: str) -> None:
    """Generate network_data.h from a Neuro-C JSON export."""
    with open(json_path) as f:
        data = json.load(f)

    # Support both list format {"layers": [...]} and dict format {"name": {...}}
    if "layers" in data and isinstance(data["layers"], list):
        layer_records = [
            (entry["name"],
             np.array(entry["ternary_weights"]),
             np.array(entry["scale"]))
            for entry in data["layers"]
        ]
    else:
        layer_records = [
            (name,
             np.array(v["ternary_weights"]),
             np.array(v["scale_values"]))
            for name, v in data.items()
        ]

    n_layers = len(layer_records)
    if n_layers > 10:
        raise ValueError(f"Firmware supports up to 10 layers; got {n_layers}")

    out = [
        "#ifndef NETWORK_DATA_H",
        "#define NETWORK_DATA_H",
        "",
        "#include <stdint.h>",
        '#include "custom_layer.h"',
        '#include "custom_nn.h"',
        "",
        f"#define NUM_LAYERS {n_layers}",
        "",
    ]

    layer_meta = []
    weight_lines = []

    for idx, (name, W, scale) in enumerate(layer_records):
        code, n_in, n_out, n_blocks = _encode_layer(W, scale, idx)
        layer_meta.append((n_in, n_out, n_blocks))
        weight_lines.append(f"/* Layer {idx}: {name} ({n_in} -> {n_out}) */")
        weight_lines.append(code)

    for i, (n_in, n_out, _) in enumerate(layer_meta):
        out.append(f"#define LAYER{i}_INPUT_SIZE   {n_in}")
        out.append(f"#define LAYER{i}_OUTPUT_SIZE  {n_out}")
    out.append("")

    for i, (_, n_out, _) in enumerate(layer_meta):
        out.append(f"static int8_t output_buffer_layer{i}[LAYER{i}_OUTPUT_SIZE] = {{0}};")
    out.append("")
    out.append(f"static int8_t *output_buffers[NUM_LAYERS] = {{")
    for i in range(n_layers):
        out.append(f"    output_buffer_layer{i},")
    out.append("};")
    out.append("")

    out.extend(weight_lines)
    out.append("")

    for i, (_, n_out, n_blocks) in enumerate(layer_meta):
        out.append(f"static const CustomLayer layer{i} = {{")
        out.append(f"    .scale           = scale_layer{i},")
        out.append(f"    .input_size      = LAYER{i}_INPUT_SIZE,")
        out.append(f"    .output_size     = LAYER{i}_OUTPUT_SIZE,")
        for b in range(MAX_BLOCKS):
            if b < n_blocks:
                out.append(f"    .pos_index_{b}      = pos_index_{b}_layer{i},")
                out.append(f"    .neg_index_{b}      = neg_index_{b}_layer{i},")
                out.append(f"    .pos_col_pointer_{b} = pos_col_pointer_{b}_layer{i},")
                out.append(f"    .neg_col_pointer_{b} = neg_col_pointer_{b}_layer{i},")
            else:
                out.append(f"    .pos_index_{b}      = NULL,")
                out.append(f"    .neg_index_{b}      = NULL,")
                out.append(f"    .pos_col_pointer_{b} = NULL,")
                out.append(f"    .neg_col_pointer_{b} = NULL,")
        out.append(f"    .blocks          = {n_blocks},")
        out.append("};")
        out.append("")

    out.append("static const CustomNN network_static = {")
    out.append("    .layers = {")
    for i in range(n_layers):
        out.append(f"        &layer{i},")
    for _ in range(n_layers, 10):
        out.append("        NULL,")
    out.append("    },")
    out.append(f"    .num_layers = {n_layers},")
    out.append("};")
    out.append("")
    out.append("#endif /* NETWORK_DATA_H */")

    with open(output_path, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"Generated C header: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python -m neuro_c.convert <model.json> <network_data.h>")
        sys.exit(1)
    json_to_c_header(sys.argv[1], sys.argv[2])
