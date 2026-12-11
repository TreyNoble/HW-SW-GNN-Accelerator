#include "gnn_aggregate.h"

// Reconstructed synthetic full-pipeline kernel.
// Change PARALLEL_FACTOR and the pragma factor together.
#define PARALLEL_FACTOR 8

void gnn_aggregate(
    int node,
    int offsets[NODES + 1],
    int neighbors[EDGES],
    int features[NODES][FEAT_DIM],
    int weights[OUT_DIM][FEAT_DIM],
    int bias[OUT_DIM],
    int result[OUT_DIM]
) {
    #pragma HLS ARRAY_PARTITION variable=weights cyclic factor=8 dim=2

    int aggregated[FEAT_DIM];
    #pragma HLS ARRAY_PARTITION variable=aggregated complete

INIT_LOOP:
    for (int f = 0; f < FEAT_DIM; f++) {
        #pragma HLS UNROLL
        aggregated[f] = 0;
    }

    int start = offsets[node];
    int end = offsets[node + 1];

NEIGHBOR_LOOP:
    for (int n = start; n < end; n++) {
        int neighbor = neighbors[n];

FEATURE_LOOP:
        for (int f = 0; f < FEAT_DIM; f++) {
            aggregated[f] += features[neighbor][f];
        }
    }

OUTPUT_LOOP:
    for (int out = 0; out < OUT_DIM; out++) {
        int sum = 0;

CHUNK_LOOP:
        for (int chunk = 0; chunk < FEAT_DIM / PARALLEL_FACTOR; chunk++) {
            #pragma HLS PIPELINE II=1

LANE_LOOP:
            for (int lane = 0; lane < PARALLEL_FACTOR; lane++) {
                #pragma HLS UNROLL
                int in = chunk * PARALLEL_FACTOR + lane;
                sum += weights[out][in] * aggregated[in];
            }
        }

        sum += bias[out];

        if (sum < 0)
            sum = 0;

        result[out] = sum;
    }
}
