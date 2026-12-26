"""bfloat16 conv2d on Metal against the same reduction as a matrix product."""

import numpy as np
import lucid, lucid.nn.functional as F

rng = np.random.default_rng(0)
for c in (3, 64, 512, 2048):
    x = lucid.tensor(rng.standard_normal((1, c, 16, 16), np.float32), device="metal")
    w = lucid.tensor(
        rng.standard_normal((64, c, 1, 1), np.float32) / c**0.5, device="metal"
    )
    want = F.conv2d(
        x.to(lucid.bfloat16).to(lucid.float32), w.to(lucid.bfloat16).to(lucid.float32)
    ).numpy()
    conv = (
        F.conv2d(x.to(lucid.bfloat16), w.to(lucid.bfloat16)).to(lucid.float32).numpy()
    )
    flat = F.linear(
        x.to(lucid.bfloat16).permute(0, 2, 3, 1), w.to(lucid.bfloat16).reshape(64, c)
    )
    flat = flat.permute(0, 3, 1, 2).to(lucid.float32).numpy()
    e = lambda a: np.linalg.norm(a - want) / np.linalg.norm(want)
    print(f"{c:>5} channels: conv2d {e(conv):.1e}, linear {e(flat):.1e}")
