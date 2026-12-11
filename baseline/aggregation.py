import time
import torch

torch.set_num_threads(1)

WARMUP = 1000
RUNS = 10000

offset_mem = torch.tensor([0, 2, 4, 6, 8])

neighbor_mem = torch.tensor([
    1, 2,
    0, 3,
    0, 3,
    1, 2
])

feature_mem = torch.tensor([
    [2,1,4,3, 1,0,2,5, 3,1,2,4, 0,1,3,2],
    [1,4,3,2, 2,1,0,3, 4,2,1,0, 3,2,1,4],
    [6,2,0,5, 1,3,2,1, 0,4,2,3, 1,0,2,5],
    [3,1,2,4, 0,2,4,1, 2,3,1,5, 4,1,0,2]
], dtype=torch.float32)

target_node = 0

start_idx = int(offset_mem[target_node])
end_idx = int(offset_mem[target_node + 1])
neighbors = neighbor_mem[start_idx:end_idx]

def aggregate_only():
    return feature_mem[neighbors].sum(dim=0)

for _ in range(WARMUP):
    aggregate_only()

start = time.perf_counter()

for _ in range(RUNS):
    aggregate_only()

end = time.perf_counter()

elapsed = end - start
avg_latency = elapsed / RUNS
throughput = RUNS / elapsed

print("Aggregation-only baseline")
print(f"Runs: {RUNS}")
print(f"Total time: {elapsed:.6f} s")
print(f"Average latency: {avg_latency * 1e6:.3f} us")
print(f"Throughput: {throughput:.2f} ops/sec")
print("Result:", aggregate_only().int().tolist())
