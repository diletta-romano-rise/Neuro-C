#include "custom_nn.h"

void CustomNN_forward(const CustomNN *nn, const int8_t *input, int8_t *output_buffers[])
{
    const int8_t *current_input = input;
    for (int i = 0; i < nn->num_layers; i++) {
        if (nn->layers[i] != NULL) {
            CustomLayer_forward(nn->layers[i], current_input, output_buffers[i]);
            current_input = output_buffers[i];
        }
    }
}
