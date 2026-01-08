import os
import numpy as np
from tqdm import tqdm

# ========= Setting =========
IN_ROOT  = r"XXX"
OUT_ROOT = r"XXXX"

TARGET_FOLDERS = [
    "XXX"
]

ENERGY_THRESH = 0.92
R_MIN, R_MAX  = 4, 16
DTYPE_COMPLEX = np.complex64

# ========= tool function =========
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def to_64x32(arr: np.ndarray) -> np.ndarray:
    assert np.iscomplexobj(arr), f"Expect complex array, got dtype={arr.dtype}"

    if arr.ndim == 2:
        if arr.shape == (64, 32):
            return arr.astype(DTYPE_COMPLEX, copy=False)
        if arr.shape == (32, 64):
            return arr.T.astype(DTYPE_COMPLEX, copy=False)

    elif arr.ndim == 3:
        if arr.shape[1:] == (64, 32):
            return arr.astype(DTYPE_COMPLEX, copy=False)
        if arr.shape[1:] == (32, 64):
            return np.transpose(arr, (0, 2, 1)).astype(DTYPE_COMPLEX, copy=False)

    raise ValueError(f"Unsupported shape {arr.shape}")

def svd_energy_project_one(H_64x32: np.ndarray,
                           energy_thresh=0.99,
                           r_min=1, r_max=32):

    U, S, Vh = np.linalg.svd(H_64x32, full_matrices=False)

    S2 = S**2
    ratio = np.cumsum(S2) / max(S2.sum(), 1e-12)
    r = int(np.argmax(ratio >= energy_thresh) + 1)
    r = max(r_min, min(r, r_max))

    Vr = Vh[:r, :].conj().T
    P  = Vr @ Vr.conj().T

    H_proj = (H_64x32 @ P).astype(DTYPE_COMPLEX, copy=False)
    return H_proj, r

def process_array_to_64x32(arr: np.ndarray):
    arr = to_64x32(arr)

    if arr.ndim == 2:
        out, r = svd_energy_project_one(arr, ENERGY_THRESH, R_MIN, R_MAX)
        return out, [r]

    else:
        N = arr.shape[0]
        out = np.empty_like(arr, dtype=DTYPE_COMPLEX)
        r_list = []

        for i in range(N):
            out[i], r = svd_energy_project_one(arr[i], ENERGY_THRESH, R_MIN, R_MAX)
            r_list.append(r)

        return out, r_list

# ========= Main Process =========
def main():

    global_r = []

    print("Processing Only These 10 Folders:")
    for f in TARGET_FOLDERS:
        print("  -", f)

    for folder in TARGET_FOLDERS:

        in_dir  = os.path.join(IN_ROOT,  folder)
        out_dir = os.path.join(OUT_ROOT, folder)

        if not os.path.exists(in_dir):
            print(f"[WARN] Folder not found: {in_dir}")
            continue

        ensure_dir(out_dir)

        npys = [f for f in os.listdir(in_dir) if f.lower().endswith(".npy")]
        if not npys:
            print(f"[EMPTY] No .npy files in {in_dir}")
            continue

        print(f"\n▶ Folder: {in_dir}  ({len(npys)} files)")
        r_all = []

        for fname in tqdm(npys, desc="Files"):
            in_path  = os.path.join(in_dir,  fname)
            out_path = os.path.join(out_dir, fname)

            try:
                arr = np.load(in_path)
            except Exception as e:
                print(f"[LOAD ERR] {fname}: {e}")
                continue

            try:
                arr_out, r_list = process_array_to_64x32(arr)
            except Exception as e:
                print(f"[PROC ERR] {fname}: {e}")
                continue

            np.save(out_path, arr_out.astype(DTYPE_COMPLEX, copy=False))
            r_all.extend(r_list)

        if r_all:
            r_arr = np.array(r_all, dtype=np.int32)
            print(f"   r stats -> min:{r_arr.min()}  max:{r_arr.max()}  mean:{r_arr.mean():.2f}  median:{np.median(r_arr):.2f}")

            np.savetxt(os.path.join(out_dir, "r_log.csv"), r_arr, fmt="%d", delimiter=",")

            global_r.extend(r_all)

    # Global Statistics
    if global_r:
        g = np.array(global_r, dtype=np.int32)
        print("\n==============================")
        print("Global r summary over ALL 10 folders:")
        print(f"  count = {g.size}")
        print(f"  min   = {g.min()}")
        print(f"  max   = {g.max()}")
        print(f"  mean  = {g.mean():.2f}")
        print(f"  median= {np.median(g):.2f}")
        print("==============================")

    print("\nDone. Saved to:", OUT_ROOT)

if __name__ == "__main__":
    main()
