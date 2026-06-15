#include "custom_layer.h"
#include <stdint.h>
#include <stdlib.h>
#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

/*
 * Forward pass for one Neuro-C layer.
 *
 * For each output neuron j the kernel accumulates:
 *   sum = Σ input[pos_idx] - Σ input[neg_idx]   (across all active blocks)
 *
 * Output quantization:
 *   result = sum * scale[j]
 *   result = arm_nn_requantize(result, 1, 1)
 *   output[j] = __SSAT(result, 8)
 *
 * Input blocks start at offsets 0, 256, 512, 768 within the input buffer.
 * The `blocks` field controls how many blocks are active for this layer.
 */
void CustomLayer_forward(const CustomLayer *layer, const int8_t *input, int8_t *output)
{
    if (!layer || !input || !output || !layer->scale)
        return;

    int8_t *restrict out = output;

    const uint8_t *restrict p_ptr0 = layer->pos_index_0;
    const uint8_t *restrict p_ptr1 = layer->pos_index_1;
    const uint8_t *restrict p_ptr2 = layer->pos_index_2;
    const uint8_t *restrict p_ptr3 = layer->pos_index_3;

    const uint8_t *restrict n_ptr0 = layer->neg_index_0;
    const uint8_t *restrict n_ptr1 = layer->neg_index_1;
    const uint8_t *restrict n_ptr2 = layer->neg_index_2;
    const uint8_t *restrict n_ptr3 = layer->neg_index_3;

    const uint8_t *restrict pos_ptr0 = layer->pos_col_pointer_0;
    const uint8_t *restrict pos_ptr1 = layer->pos_col_pointer_1;
    const uint8_t *restrict pos_ptr2 = layer->pos_col_pointer_2;
    const uint8_t *restrict pos_ptr3 = layer->pos_col_pointer_3;

    const uint8_t *restrict neg_ptr0 = layer->neg_col_pointer_0;
    const uint8_t *restrict neg_ptr1 = layer->neg_col_pointer_1;
    const uint8_t *restrict neg_ptr2 = layer->neg_col_pointer_2;
    const uint8_t *restrict neg_ptr3 = layer->neg_col_pointer_3;

    const uint8_t blocks = layer->blocks;

    const int8_t *restrict input_1 = input + 256;
    const int8_t *restrict input_2 = input + 512;
    const int8_t *restrict input_3 = input + 768;

    int delta = 0;
    int32_t sum = 0;

    for (int col = 0; col < layer->output_size; col++) {
        sum = 0;

        for (delta = pos_ptr0[col + 1]; delta > 0; delta--)
            sum += input[*p_ptr0++];
        for (delta = neg_ptr0[col + 1]; delta > 0; delta--)
            sum -= input[*n_ptr0++];

        if (blocks > 1) {
            for (delta = pos_ptr1[col + 1]; delta > 0; delta--)
                sum += input_1[*p_ptr1++];
            for (delta = neg_ptr1[col + 1]; delta > 0; delta--)
                sum -= input_1[*n_ptr1++];
        }

        if (blocks > 2) {
            for (delta = pos_ptr2[col + 1]; delta > 0; delta--)
                sum += input_2[*p_ptr2++];
            for (delta = neg_ptr2[col + 1]; delta > 0; delta--)
                sum -= input_2[*n_ptr2++];
        }

        if (blocks > 3) {
            for (delta = pos_ptr3[col + 1]; delta > 0; delta--)
                sum += input_3[*p_ptr3++];
            for (delta = neg_ptr3[col + 1]; delta > 0; delta--)
                sum -= input_3[*n_ptr3++];
        }

        int32_t result = sum * layer->scale[col];
        result = arm_nn_requantize(result, 1, 1);
        result = __SSAT(result, 8);
        out[col] = (int8_t)result;
    }
}
