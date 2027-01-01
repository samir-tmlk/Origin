import time

import cv2
import numpy as np
import pdqhash

r = np.random.default_rng(0)
g = cv2.resize(r.integers(0, 255, (20, 30), dtype=np.uint8), (512, 288), interpolation=cv2.INTER_CUBIC)
try:
    h, q = pdqhash.compute(g)
    print("gray ok", h.shape, h.dtype, q)
except ValueError as e:
    h = None
    print("gray fails", repr(e))
c = np.dstack([g] * 3)
t = time.time()
for _ in range(50):
    h2, q2 = pdqhash.compute(c)
print("sec/frame", (time.time() - t) / 50, "quality", q2)
if h is not None:
    print("gray vs rgb distance", (h != h2).sum())
title = np.zeros((288, 512), np.uint8)
cv2.putText(title, "The next morning", (60, 150), 0, 1.2, 255, 2)
frames = {
    "black": g * 0,
    "gradient": np.tile(np.linspace(0, 255, 512).astype(np.uint8), (288, 1)),
    "noise2": r.normal(128, 2, (288, 512)).astype(np.uint8),
    "title": title,
}
for k in (0.05, 0.1, 0.2, 0.5):
    frames[f"contrast{k}"] = (128 + (g - 128.0) * k).astype(np.uint8)
for name, f in frames.items():
    print(name, "quality", pdqhash.compute(np.dstack([f] * 3))[1], "std", round(float(f.std()), 2))
