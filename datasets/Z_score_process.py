import numpy as np
import os
from tqdm import tqdm

ROOT = r"XXXX"
mean, sq_sum, count = None, None, 0

for folder in os.listdir(ROOT):
    path = os.path.join(ROOT, folder)
    if not os.path.isdir(path) or not folder.endswith("_npy"):
        continue

    for file in tqdm(os.listdir(path), desc=f"Scanning {folder}"):
        arr = np.load(os.path.join(path, file))  # shape (12,4,16)
        arr = arr.astype(np.float64)

        if mean is None:
            mean = np.zeros_like(arr)
            sq_sum = np.zeros_like(arr)

        mean += arr
        sq_sum += arr * arr
        count += 1

mean /= count
std = np.sqrt(sq_sum / count - mean * mean)

np.save(os.path.join(ROOT, "global_mean.npy"), mean)
np.save(os.path.join(ROOT, "global_std.npy"), std)

print("\n✅ Global mean/std saved in dataset root folder.")
print(f"Total samples: {count}")
