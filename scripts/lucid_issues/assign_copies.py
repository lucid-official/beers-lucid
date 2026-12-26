"""load_state_dict(assign=True) copies the tensor it is given instead of adopting it."""

import lucid, lucid.nn as nn

m = nn.Linear(8192, 8192, bias=False, device="metal")
w = lucid.ones(8192, 8192, device="metal")
lucid.eval(w, m.weight)
lucid.metal.empty_cache()
lucid.metal.reset_peak_memory_stats()
before = lucid.metal.memory_allocated()
m.load_state_dict({"weight": w}, assign=True)
lucid.eval(m.weight)
grew = lucid.metal.max_memory_allocated() - before
print(
    f"tensor {w.numel() * 4 / 2**20:.0f} MiB, peak grew by {grew / 2**20:.0f} MiB (0 if adopted)"
)
