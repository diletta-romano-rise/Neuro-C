# Neuro-C

Code for the EuroSys '26 paper **"Neuro-C: Neural Inference Shaped by Hardware Limits"**.

Neuro-C is a neural network architecture designed for severely resource-constrained microcontrollers (MCUs). The key idea is to replace conventional weight matrices with a **ternary adjacency matrix** (±1, 0) plus a single **per-neuron scale factor**, so that inference reduces to integer additions and subtractions — no multiplications, no floating-point arithmetic.

---

## Overview

| Component | Description |
|-----------|-------------|
| `neuro_c/layers.py` | `TernaryDense` layer and `TNNDense` baseline (pure Keras) |
| `neuro_c/export.py` | Exports a trained model to JSON (ternary weights + float scales) |
| `neuro_c/convert.py` | Converts JSON → C header for STM32 firmware |
| `training/` | Training scripts for MNIST, FashionMNIST, CIFAR-5 |
| `baselines/` | TNN baselines (same architecture, no per-neuron scale) |
| `firmware/` | C inference kernel for STM32F072RB (Cortex-M0) |
| `main.py` | CLI entry point for MNIST training with full options |

---

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.8+, TensorFlow 2.10+.

---

## Training

Each script trains a Neuro-C model with a cascading learning-rate schedule (Adam), saves the best checkpoint, evaluates on the test set, and exports a JSON file ready for firmware conversion.

**MNIST** — 784 → 128 → 10, threshold 0.07
```bash
python training/train_mnist.py
```

**FashionMNIST** — 784 → 256 → 256 → 10, threshold 0.05
```bash
python training/train_fashion_mnist.py
```

**CIFAR-5** (first 5 classes of CIFAR-10) — 3072 → 256 → 256 → 5, threshold 0.04
```bash
python training/train_cifar5.py
```

For MNIST, `main.py` provides a richer CLI with configurable architecture, regularization, and data augmentation:

```bash
python main.py --train --hidden 128 --threshold 0.07 --epochs 50 --lr 1e-4
python main.py --train --augment --rotation 10 --shift 0.1
python main.py --load best.keras --export model.json
python main.py --load best.keras --export model.json --to-c firmware/Core/Inc/network_data.h
```

---

## Baselines (TNN)

Standard ternary networks without per-neuron scale, used as comparison in the paper.

```bash
python baselines/tnn_mnist.py
python baselines/tnn_fashion_mnist.py
python baselines/tnn_cifar5.py
```

---

## Firmware deployment

### 1. Export the model to JSON

```bash
python training/train_mnist.py        # produces mnist_neuroc.json
```

Or from an existing checkpoint:

```bash
python main.py --load best.keras --export model.json
```

### 2. Generate the C weight header

```bash
python -m neuro_c.convert model.json firmware/Core/Inc/network_data.h
```

### 3. Build and flash

Open the `firmware/` folder as a project in **STM32CubeIDE** (tested with 1.17.0). The project targets the **STM32F072RB** (Cortex-M0, 128 KB Flash, 16 KB SRAM) and requires the CMSIS-NN driver.

After flashing, the board runs 100 inference iterations and sends per-iteration cycle counts over **UART2 at 38400 baud** (8N1). Connect a serial terminal (e.g. `minicom`, `PuTTY`) to read the output.

> **Note:** The firmware measures **latency** only. Accuracy numbers reported in the paper are from the float Python model.

---

## Encoding: block-based CSC

The weight matrix is stored in a block-based compressed sparse column (CSC) format:

- The input vector is partitioned into **256-element blocks** (≤ 4 blocks).
- Within each block, positive and negative connections are stored as separate flat `uint8` arrays of absolute indices.
- A **count-based column pointer** array of size `(output_size + 1)` stores the number of connections per output neuron, with a sentinel `0` at index `0`.

This layout lets the Cortex-M0 kernel compute each output neuron using only `LDRB` + `ADD`/`SUB` instructions — no multiply, no FPU.

---

## Repository structure

```
Neuro-C/
├── neuro_c/
│   ├── __init__.py
│   ├── layers.py          # TernaryDense, TNNDense, ternary_quantizer
│   ├── export.py          # save_ternary_model → JSON
│   └── convert.py         # JSON → network_data.h
├── training/
│   ├── train_mnist.py
│   ├── train_fashion_mnist.py
│   └── train_cifar5.py
├── baselines/
│   ├── tnn_mnist.py
│   ├── tnn_fashion_mnist.py
│   └── tnn_cifar5.py
├── firmware/
│   └── Core/
│       ├── Inc/
│       │   ├── custom_layer.h
│       │   ├── custom_nn.h
│       │   └── network_data.h   ← generated, do not edit by hand
│       └── Src/
│           ├── custom_layer.c   # block-based CSC inference kernel
│           ├── custom_nn.c      # sequential forward pass
│           └── main.c           # STM32 entry point + TIM2 timing
├── main.py
├── requirements.txt
└── .gitignore
```

---

## Citation

```
@inproceedings{neuroc2026,
  title     = {Neuro-C: Neural Inference Shaped by Hardware Limits},
  author    = {Romano, Diletta and others},
  booktitle = {Proceedings of the ACM European Conference on Computer Systems (EuroSys)},
  year      = {2026}
}
```
