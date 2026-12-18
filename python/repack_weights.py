"""
Repack weights_pe<A>.bin into weights_pe<B>.bin for another PE count, using
layers.txt from the same data folder. No PyTorch or download needed.

  python repack_weights.py --pe 1              (from weights_pe8.bin)
  python repack_weights.py --pe 4 --from-pe 8 --data data

Packed layout (see alexnet_engine.h): per layer, for each group of PE output
channels, for each tap (ci, ky, kx), PE int8 weights. Output channels past
Cout (padding of the last group) are zero.
"""
import argparse
import os

import numpy as np


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--pe", type=int, required=True, help="new PE count")
    ap.add_argument("--from-pe", type=int, default=8, help="PE of the existing file (default 8)")
    ap.add_argument("--data", default=os.path.join(here, "data"))
    a = ap.parse_args()

    layers = []
    with open(os.path.join(a.data, "layers.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            v = line.split()
            layers.append((v[0], int(v[1]), int(v[4]), int(v[5])))   # name, Cin, Cout, K

    src = np.fromfile(os.path.join(a.data, f"weights_pe{a.from_pe}.bin"), dtype=np.int8)
    out, pos = [], 0
    for name, cin, cout, k in layers:
        n = cin * k * k
        g_old = (cout + a.from_pe - 1) // a.from_pe
        blk = src[pos:pos + g_old * n * a.from_pe].reshape(g_old, n, a.from_pe)
        pos += g_old * n * a.from_pe
        w = blk.transpose(0, 2, 1).reshape(g_old * a.from_pe, n)[:cout]       # [co][tap]
        g_new = (cout + a.pe - 1) // a.pe
        wp = np.zeros((g_new * a.pe, n), dtype=np.int8)
        wp[:cout] = w
        out.append(wp.reshape(g_new, a.pe, n).transpose(0, 2, 1).reshape(-1))
        print(f"{name}: {cout} x {n} weights, {g_new} groups of {a.pe}")
    assert pos == src.size, "layers.txt does not match the weight file"
    dst = os.path.join(a.data, f"weights_pe{a.pe}.bin")
    np.concatenate(out).tofile(dst)
    print("wrote", dst)


if __name__ == "__main__":
    main()
