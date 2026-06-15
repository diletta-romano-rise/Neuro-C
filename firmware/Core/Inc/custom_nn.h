#ifndef CUSTOM_NN_H
#define CUSTOM_NN_H

#include "custom_layer.h"

#define MAX_LAYERS 10

typedef struct {
    const CustomLayer *layers[MAX_LAYERS];
    int num_layers;
} CustomNN;


void CustomNN_forward(const CustomNN *nn, const int8_t *input, int8_t *output_buffers[]);

#endif /* CUSTOM_NN_H */
