/*
 * network_data.h — weight file for the Neuro-C inference kernel.
 *
 * THIS FILE MUST BE GENERATED before building the firmware.
 *
 * Steps:
 *   1. Train a model and export JSON:
 *        python training/train_mnist.py         # -> mnist_neuroc.json
 *   2. Convert JSON to this C header:
 *        python -m neuro_c.convert mnist_neuroc.json firmware/Core/Inc/network_data.h
 *
 * The generated file defines:
 *   - NUM_LAYERS, LAYER{i}_INPUT_SIZE, LAYER{i}_OUTPUT_SIZE
 *   - output_buffer_layer{i}[]  and  output_buffers[]
 *   - scale_layer{i}[], pos/neg index and col-pointer arrays
 *   - CustomLayer layer{i}  and  CustomNN network_static
 *
 * To test with a specific input image add:
 *   static const int8_t input_data[LAYER0_INPUT_SIZE] = { ... };
 * (pixel values pre-quantized to int8, e.g. round(pixel/255.0*127))
 *
 * Target board: STM32F072RB (Cortex-M0, 128KB Flash, 16KB SRAM)
 * Build env:    STM32CubeIDE with CMSIS-NN driver
 */

#ifndef NETWORK_DATA_H
#define NETWORK_DATA_H

#include <stdint.h>
#include "custom_layer.h"
#include "custom_nn.h"

#error "network_data.h has not been generated yet. \
Run: python -m neuro_c.convert <model.json> firmware/Core/Inc/network_data.h"

#endif /* NETWORK_DATA_H */
