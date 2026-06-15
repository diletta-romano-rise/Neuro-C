#ifndef CUSTOM_LAYER_H
#define CUSTOM_LAYER_H

#include "arm_math.h"
#include <stdint.h>

/*
 * Block-based CSC representation of one Neuro-C layer.
 *
 * The input is partitioned into 256-element blocks (up to 4 blocks).
 * For each block, positive and negative connections are stored as separate
 * flat arrays of uint8 indices (absolute within the block).  The col-pointer
 * array has size (output_size + 1): index 0 is a sentinel 0; col_pointer[j+1]
 * gives the number of connections for output neuron j.
 *
 * scale[j] is the int8-quantized per-neuron scale factor for neuron j.
 */
typedef struct {
    const int8_t  *scale;

    int input_size;
    int output_size;

    const uint8_t *pos_index_0;
    const uint8_t *pos_index_1;
    const uint8_t *pos_index_2;
    const uint8_t *pos_index_3;

    const uint8_t *neg_index_0;
    const uint8_t *neg_index_1;
    const uint8_t *neg_index_2;
    const uint8_t *neg_index_3;

    const uint8_t *pos_col_pointer_0;
    const uint8_t *pos_col_pointer_1;
    const uint8_t *pos_col_pointer_2;
    const uint8_t *pos_col_pointer_3;

    const uint8_t *neg_col_pointer_0;
    const uint8_t *neg_col_pointer_1;
    const uint8_t *neg_col_pointer_2;
    const uint8_t *neg_col_pointer_3;

    uint8_t blocks;
} CustomLayer;


void CustomLayer_forward(const CustomLayer *layer, const int8_t *input, int8_t *output);

#endif /* CUSTOM_LAYER_H */
