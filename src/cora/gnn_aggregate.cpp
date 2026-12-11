#include "gnn_aggregate.h"

void gnn_aggregate(
    int offsets[NUM_TARGETS + 1],
    int neighbors[NUM_NEIGHBOR_ENTRIES],
    int features[NUM_FEATURE_NODES][FEAT_DIM],
    int weights[FEAT_DIM][FEAT_DIM],
    int bias[FEAT_DIM],
    int result[NUM_TARGETS][FEAT_DIM]
) {

    // Split the 16 input weights into 8 banks.
    #pragma HLS ARRAY_PARTITION variable=weights cyclic factor=8 dim=2

TARGET_LOOP:
    for (int node = 0; node < NUM_TARGETS; node++) {

        int aggregated[FEAT_DIM];
        #pragma HLS ARRAY_PARTITION variable=aggregated complete

INIT_LOOP:
        for (int f = 0; f < FEAT_DIM; f++) {
            #pragma HLS UNROLL
            aggregated[f] = 0;
        }

        int start = offsets[node];
        int end   = offsets[node + 1];

        // ====================================================
        // AGGREGATION
        // ====================================================

NEIGHBOR_LOOP:
        for (int n = start; n < end; n++) {

            int neighbor = neighbors[n];

FEATURE_LOOP:
            for (int f = 0; f < FEAT_DIM; f++) {
                aggregated[f] += features[neighbor][f];
            }
        }

        // ====================================================
        // 16 x 16 MATRIX TRANSFORM
        //
        // Process 8 inputs in parallel, twice per output.
        // This explicitly preserves factor-8 parallelism.
        // ====================================================

OUTPUT_LOOP:
        for (int out = 0; out < FEAT_DIM; out++) {

            int sum = 0;

CHUNK_LOOP:
            for (int chunk = 0; chunk < 2; chunk++) {

                #pragma HLS PIPELINE II=1

LANE_LOOP:
                for (int lane = 0; lane < 8; lane++) {

                    #pragma HLS UNROLL

                    int in = chunk * 8 + lane;

                    sum += weights[out][in] * aggregated[in];
                }
            }

            sum += bias[out];

            if (sum < 0)
                sum = 0;

            result[node][out] = sum;
        }
    }
}
