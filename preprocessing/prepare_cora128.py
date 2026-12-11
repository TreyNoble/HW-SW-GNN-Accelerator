
import os
import numpy as np

from torch_geometric.datasets import CitationFull
from sklearn.decomposition import TruncatedSVD


# ============================================================
# SETTINGS
# ============================================================

NUM_TARGETS = 128
FEAT_DIM = 16
SEED = 20261127

OUT_DIR = "cora128_data"
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# LOAD CORA-ML
# ============================================================

print("Loading Cora-ML...")

dataset = CitationFull(
    root="./data/CoraML",
    name="Cora_ML",
    to_undirected=True
)

data = dataset[0]

x = data.x.cpu().numpy().astype(np.float32)
edge_index = data.edge_index.cpu().numpy()

num_nodes = x.shape[0]

print(f"Nodes: {num_nodes}")
print(f"Edges: {edge_index.shape[1]}")
print(f"Original features: {x.shape[1]}")


# ============================================================
# REDUCE FEATURES TO 16D
# ============================================================

print("Reducing features to 16 dimensions...")

svd = TruncatedSVD(
    n_components=FEAT_DIM,
    random_state=SEED
)

x16_float = svd.fit_transform(x)

# Scale to integer values for FPGA arithmetic
scale = 100.0
x16 = np.round(x16_float * scale).astype(np.int32)

print("Feature shape:", x16.shape)
print("Feature min:", x16.min())
print("Feature max:", x16.max())


# ============================================================
# BUILD ADJACENCY LIST
# ============================================================

adj = [[] for _ in range(num_nodes)]

src = edge_index[0]
dst = edge_index[1]

for s, d in zip(src, dst):
    adj[int(s)].append(int(d))

# Remove duplicates and keep deterministic ordering
for i in range(num_nodes):
    adj[i] = sorted(set(adj[i]))


# ============================================================
# SELECT 128 TARGET NODES
# ============================================================

rng = np.random.default_rng(SEED)

valid_nodes = np.array(
    [i for i in range(num_nodes) if len(adj[i]) > 0],
    dtype=np.int32
)

targets = rng.choice(
    valid_nodes,
    size=NUM_TARGETS,
    replace=False
)

targets = np.sort(targets)

print("\nSelected target nodes:")
print(targets)


# ============================================================
# FIND REQUIRED FEATURE NODES
# ============================================================

required_nodes = set()

for node in targets:
    required_nodes.add(int(node))

    for neighbor in adj[int(node)]:
        required_nodes.add(neighbor)

required_nodes = sorted(required_nodes)

print(f"\nUnique nodes required: {len(required_nodes)}")


# ============================================================
# GLOBAL -> LOCAL NODE ID MAPPING
# ============================================================

global_to_local = {
    global_id: local_id
    for local_id, global_id in enumerate(required_nodes)
}


# ============================================================
# BUILD COMPACT CSR FOR 128 TARGETS
# ============================================================

offsets = [0]
neighbors = []
degrees = []

for target in targets:

    nbrs = adj[int(target)]

    degrees.append(len(nbrs))

    for nbr in nbrs:
        neighbors.append(global_to_local[nbr])

    offsets.append(len(neighbors))

offsets = np.asarray(offsets, dtype=np.int32)
neighbors = np.asarray(neighbors, dtype=np.int32)

print("\nSubset statistics:")
print(f"Targets: {NUM_TARGETS}")
print(f"Required feature nodes: {len(required_nodes)}")
print(f"Neighbor entries: {len(neighbors)}")
print(f"Min degree: {min(degrees)}")
print(f"Max degree: {max(degrees)}")
print(f"Mean degree: {np.mean(degrees):.2f}")


# ============================================================
# BUILD COMPACT FEATURE MATRIX
# ============================================================

features = np.asarray(
    [x16[node] for node in required_nodes],
    dtype=np.int32
)

assert features.shape[1] == FEAT_DIM


# ============================================================
# 16x16 IDENTITY WEIGHTS
# ============================================================

weights = np.eye(FEAT_DIM, dtype=np.int32)

bias = np.zeros(FEAT_DIM, dtype=np.int32)


# ============================================================
# COMPUTE EXPECTED FPGA OUTPUT
#
# aggregation -> matrix -> bias -> ReLU
# ============================================================

expected = np.zeros(
    (NUM_TARGETS, FEAT_DIM),
    dtype=np.int32
)

for t in range(NUM_TARGETS):

    start = offsets[t]
    end = offsets[t + 1]

    aggregate = np.zeros(FEAT_DIM, dtype=np.int64)

    for j in range(start, end):

        neighbor_local = neighbors[j]

        aggregate += features[neighbor_local]

    transformed = weights @ aggregate

    transformed += bias

    transformed = np.maximum(transformed, 0)

    expected[t] = transformed.astype(np.int32)


# ============================================================
# SAVE NUMPY FILES
# ============================================================

np.save(
    os.path.join(OUT_DIR, "targets.npy"),
    targets
)

np.save(
    os.path.join(OUT_DIR, "required_nodes.npy"),
    np.asarray(required_nodes, dtype=np.int32)
)

np.save(
    os.path.join(OUT_DIR, "offsets.npy"),
    offsets
)

np.save(
    os.path.join(OUT_DIR, "neighbors.npy"),
    neighbors
)

np.save(
    os.path.join(OUT_DIR, "features.npy"),
    features
)

np.save(
    os.path.join(OUT_DIR, "weights.npy"),
    weights
)

np.save(
    os.path.join(OUT_DIR, "bias.npy"),
    bias
)

np.save(
    os.path.join(OUT_DIR, "expected.npy"),
    expected
)


# ============================================================
# SAVE HUMAN-READABLE TEXT FILES
# ============================================================

np.savetxt(
    os.path.join(OUT_DIR, "targets.txt"),
    targets,
    fmt="%d"
)

np.savetxt(
    os.path.join(OUT_DIR, "offsets.txt"),
    offsets,
    fmt="%d"
)

np.savetxt(
    os.path.join(OUT_DIR, "neighbors.txt"),
    neighbors,
    fmt="%d"
)

np.savetxt(
    os.path.join(OUT_DIR, "features.txt"),
    features.reshape(-1),
    fmt="%d"
)

np.savetxt(
    os.path.join(OUT_DIR, "weights.txt"),
    weights.reshape(-1),
    fmt="%d"
)

np.savetxt(
    os.path.join(OUT_DIR, "bias.txt"),
    bias,
    fmt="%d"
)

np.savetxt(
    os.path.join(OUT_DIR, "expected.txt"),
    expected.reshape(-1),
    fmt="%d"
)


# ============================================================
# GENERATE C HEADER
# ============================================================

header_path = os.path.join(
    OUT_DIR,
    "cora128_data.h"
)

with open(header_path, "w") as f:

    f.write("#ifndef CORA128_DATA_H\n")
    f.write("#define CORA128_DATA_H\n\n")

    f.write(f"#define NUM_TARGETS {NUM_TARGETS}\n")
    f.write(f"#define NUM_FEATURE_NODES {len(required_nodes)}\n")
    f.write(f"#define NUM_NEIGHBOR_ENTRIES {len(neighbors)}\n")
    f.write(f"#define FEAT_DIM {FEAT_DIM}\n\n")

    # --------------------------------------------------------
    # Offsets
    # --------------------------------------------------------

    f.write(
        f"static const int cora_offsets[{len(offsets)}] = {{\n"
    )

    for i, value in enumerate(offsets):

        f.write(str(int(value)))

        if i != len(offsets) - 1:
            f.write(", ")

        if (i + 1) % 16 == 0:
            f.write("\n")

    f.write("\n};\n\n")

    # --------------------------------------------------------
    # Neighbors
    # --------------------------------------------------------

    f.write(
        f"static const int cora_neighbors[{len(neighbors)}] = {{\n"
    )

    for i, value in enumerate(neighbors):

        f.write(str(int(value)))

        if i != len(neighbors) - 1:
            f.write(", ")

        if (i + 1) % 16 == 0:
            f.write("\n")

    f.write("\n};\n\n")

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    f.write(
        f"static const int "
        f"cora_features[{len(required_nodes)}][{FEAT_DIM}] = {{\n"
    )

    for row in features:

        f.write("    {")
        f.write(", ".join(str(int(v)) for v in row))
        f.write("},\n")

    f.write("};\n\n")

    # --------------------------------------------------------
    # Weights
    # --------------------------------------------------------

    f.write(
        f"static const int "
        f"cora_weights[{FEAT_DIM}][{FEAT_DIM}] = {{\n"
    )

    for row in weights:

        f.write("    {")
        f.write(", ".join(str(int(v)) for v in row))
        f.write("},\n")

    f.write("};\n\n")

    # --------------------------------------------------------
    # Bias
    # --------------------------------------------------------

    f.write(
        f"static const int cora_bias[{FEAT_DIM}] = {{"
    )

    f.write(
        ", ".join(
            str(int(v))
            for v in bias
        )
    )

    f.write("};\n\n")

    # --------------------------------------------------------
    # Expected
    # --------------------------------------------------------

    f.write(
        f"static const int "
        f"cora_expected[{NUM_TARGETS}][{FEAT_DIM}] = {{\n"
    )

    for row in expected:

        f.write("    {")
        f.write(", ".join(str(int(v)) for v in row))
        f.write("},\n")

    f.write("};\n\n")

    f.write("#endif\n")


# ============================================================
# GENERATE VIVADO .MEM FILES
# ============================================================

def write_mem(filename, array):

    flat = np.asarray(
        array,
        dtype=np.int64
    ).reshape(-1)

    path = os.path.join(
        OUT_DIR,
        filename
    )

    with open(path, "w") as f:

        for value in flat:

            # Write signed 32-bit values as two's complement hex
            value32 = int(value) & 0xFFFFFFFF

            f.write(
                f"{value32:08x}\n"
            )


write_mem(
    "offsets.mem",
    offsets
)

write_mem(
    "neighbors.mem",
    neighbors
)

write_mem(
    "features.mem",
    features
)

write_mem(
    "expected.mem",
    expected
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n====================================================")
print("Cora-ML 128-node FPGA dataset generated successfully")
print("====================================================")

print(f"\nOutput directory: {OUT_DIR}")

print("\nDataset:")
print(f"  Targets: {NUM_TARGETS}")
print(f"  Feature nodes: {len(required_nodes)}")
print(f"  Neighbor entries: {len(neighbors)}")
print(f"  Features per node: {FEAT_DIM}")

print("\nGenerated data files:")
print("  targets.npy")
print("  required_nodes.npy")
print("  offsets.npy")
print("  neighbors.npy")
print("  features.npy")
print("  weights.npy")
print("  bias.npy")
print("  expected.npy")

print("\nGenerated Vivado memory files:")
print("  offsets.mem")
print("  neighbors.mem")
print("  features.mem")
print("  expected.mem")

print("\nGenerated HLS header:")
print("  cora128_data.h")

print("\nDone.")
