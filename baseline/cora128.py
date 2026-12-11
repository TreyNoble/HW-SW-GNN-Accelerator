import time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

WARMUP = 100
RUNS = 1000

DATA_DIR = "cora128_data"

offsets = torch.from_numpy(
    np.load(f"{DATA_DIR}/offsets.npy")
).long()

neighbors = torch.from_numpy(
    np.load(f"{DATA_DIR}/neighbors.npy")
).long()

features = torch.from_numpy(
    np.load(f"{DATA_DIR}/features.npy")
).float()

weights = torch.from_numpy(
    np.load(f"{DATA_DIR}/weights.npy")
).float()

bias = torch.from_numpy(
    np.load(f"{DATA_DIR}/bias.npy")
).float()

expected = torch.from_numpy(
    np.load(f"{DATA_DIR}/expected.npy")
).float()

NUM_TARGETS = 128

def cora128_run():
    outputs = []

    for node in range(NUM_TARGETS):
        start_idx = int(offsets[node])
        end_idx = int(offsets[node + 1])

        nbrs = neighbors[start_idx:end_idx]

        aggregated = features[nbrs].sum(dim=0)

        out = torch.mv(weights, aggregated) + bias
        out = F.relu(out)

        outputs.append(out)

    return torch.stack(outputs)

# Correctness check
result = cora128_run()

print("Correct:", torch.allclose(result, expected))

# Warmup
for _ in range(WARMUP):
    cora128_run()

start = time.perf_counter()

for _ in range(RUNS):
    cora128_run()

end = time.perf_counter()

elapsed = end - start

total_batches = RUNS
total_nodes = RUNS * NUM_TARGETS

avg_batch_latency = elapsed / total_batches
avg_node_latency = elapsed / total_nodes
throughput = total_nodes / elapsed

print("\nCora-128 CPU baseline")
print(f"Runs: {RUNS}")
print(f"Total timed nodes: {total_nodes}")
print(f"Total time: {elapsed:.6f} s")
print(f"Average 128-node batch: {avg_batch_latency * 1e6:.3f} us")
print(f"Average latency/node: {avg_node_latency * 1e6:.3f} us")
print(f"Throughput: {throughput:.2f} nodes/sec")
