#ifndef GNN_AGGREGATE_H
#define GNN_AGGREGATE_H

#define NODES 4
#define EDGES 8
#define FEAT_DIM 16

void gnn_aggregate(
    int node,
    int offsets[NODES + 1],
    int neighbors[EDGES],
    int features[NODES][FEAT_DIM],
    int result[FEAT_DIM]
);

#endif
