#ifndef GNN_AGGREGATE_H
#define GNN_AGGREGATE_H

#define NUM_TARGETS 128
#define NUM_FEATURE_NODES 538
#define NUM_NEIGHBOR_ENTRIES 514
#define FEAT_DIM 16

void gnn_aggregate(
    int offsets[NUM_TARGETS + 1],
    int neighbors[NUM_NEIGHBOR_ENTRIES],
    int features[NUM_FEATURE_NODES][FEAT_DIM],
    int weights[FEAT_DIM][FEAT_DIM],
    int bias[FEAT_DIM],
    int result[NUM_TARGETS][FEAT_DIM]
);

#endif
