import time
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

WARMUP = 1000
RUNS = 10000

# Exact synthetic graph used by FPGA
# Node 0 -> neighbors 1 and 2
neighbors = torch.tensor([1, 2])

# 16-dimensional node features
features = torch.tensor([
    [0] * 16,
    [1] * 16,
    [2] * 16,
    [0] * 16
], dtype=torch.float32)

# Exact FPGA transformation
weights = torch.ones((16, 16), dtype=torch.float32)
bias = torch.arange(16, dtype=torch.float32)

def full_pipeline():
    aggregated = features[neighbors].sum(dim=0)

    out = torch.mv(weights, aggregated) + bias
    return F.relu(out)

# Correctness check
expected = torch.arange(48, 64, dtype=torch.float32)

result = full_pipeline()
print("Correct:", torch.equal(result, expected))
print("Result:", result.int().tolist())

# Warmup
for _ in range(WARMUP):
    full_pipeline()

# Timing
start = time.perf_counter()

for _ in range(RUNS):
    full_pipeline()

end = time.perf_counter()

elapsed = end - start
avg_latency = elapsed / RUNS
throughput = RUNS / elapsed

print("\nMatched full-pipeline baseline")
print(f"Runs: {RUNS}")
print(f"Total time: {elapsed:.6f} s")
print(f"Average latency: {avg_latency * 1e6:.3f} us")
print(f"Throughput: {throughput:.2f} ops/sec")
