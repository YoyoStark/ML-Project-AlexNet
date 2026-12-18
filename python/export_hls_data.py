"""
Export everything the HLS testbench needs for ONE image, for the single-engine
AlexNet design in this folder (alexnet_engine.cpp).

Writes into --out (default: ./data next to this script):
  layers.txt           one line per layer: shapes, flags, shift, offsets
  weights_pe<P>.bin    packed int8 weights, P bytes per word (P = --pe)
  bias.bin             int16 biases, already aligned to the accumulator scale
  image.bin            input image, int8, ap_fixed<8,3> (3x224x224, CHW)
  golden_q_<layer>.bin bit-exact expected output of the fixed-point engine
  golden_f_<layer>.bin float32 output of the real PyTorch model (for error)
  classes.txt          ImageNet class names (for printing the top-5)

Usage (Windows, CPU torch is fine; the pretrained weights are cached after
the first run of quantize_alexnet.py):
  python export_hls_data.py --image ..\\imagenet-sample-images-master\\n01440764_tench.JPEG
  python export_hls_data.py --image cat.jpg --pe 16

Number formats are in FORMATS below (ap_fixed<W,I>, F = W - I fractional
bits), taken from quantize_alexnet.py's 8-bit report with conv2 weights
<8,2> (top-1 75.0 % vs 75.3 % float). Edit them there if you change the study.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image
from torchvision.models import alexnet, AlexNet_Weights

# name, torch module, (W,I) weights, (W,I) bias, (W,I,signed) input, (W,I,signed) output
FORMATS = [
    ("conv1", "features.0",   (8, 1),  (16, 3),  (8, 3, True),  (8, 5, False)),
    ("conv2", "features.3",   (8, 2),  (16, 0),  (8, 5, False), (8, 6, False)),
    ("conv3", "features.6",   (8, 1),  (16, 1),  (8, 6, False), (8, 5, False)),
    ("conv4", "features.8",   (8, 0),  (16, 2),  (8, 5, False), (8, 5, False)),
    ("conv5", "features.10",  (8, -1), (16, 3),  (8, 5, False), (8, 5, False)),
    ("fc6",   "classifier.1", (8, -2), (16, -2), (8, 5, False), (8, 5, False)),
    ("fc7",   "classifier.4", (8, -2), (16, -1), (8, 5, False), (8, 5, False)),
    ("fc8",   "classifier.6", (8, -1), (16, -1), (8, 5, False), (8, 6, True)),
]
# conv geometry: K, stride, pad, pool (maxpool 3x3 s2 after conv1, conv2, conv5)
GEOM = {
    "conv1": (11, 4, 2, True), "conv2": (5, 1, 2, True), "conv3": (3, 1, 1, False),
    "conv4": (3, 1, 1, False), "conv5": (3, 1, 1, True),
    "fc6": (1, 1, 0, False), "fc7": (1, 1, 0, False), "fc8": (1, 1, 0, False),
}


def qint(x, F, bits, signed):
    """Round to nearest (ties up, like AP_RND) and saturate to an integer."""
    q = torch.floor(x.double() * (2.0 ** F) + 0.5)
    lo, hi = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
    return torch.clamp(q, lo, hi).to(torch.int64)


def rshift_round(v, s):
    """(v + 2^(s-1)) >> s on int64 tensors, s >= 0 (arithmetic shift)."""
    if s <= 0:
        return v << (-s)
    return (v + (1 << (s - 1))) >> s


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="input image (any size; resized 256, center crop 224)")
    ap.add_argument("--pe", type=int, default=8, help="PE count, must match #define PE (default 8)")
    ap.add_argument("--out", default=os.path.join(here, "data"))
    ap.add_argument("--random-weights", action="store_true",
                    help="testing only: random weights and random image, no download")
    args = ap.parse_args()
    P = args.pe
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)

    if args.random_weights:
        torch.manual_seed(0)
        model = alexnet().eval()
        classes = [f"class{i}" for i in range(1000)]
        x = torch.randn(1, 3, 224, 224)
    else:
        if not args.image:
            raise SystemExit("--image is required")
        w = AlexNet_Weights.IMAGENET1K_V1
        model = alexnet(weights=w).eval()
        classes = w.meta["categories"]
        x = w.transforms()(Image.open(args.image).convert("RGB")).unsqueeze(0)
    mods = dict(model.named_modules())

    # ---- float reference outputs (what PyTorch gives after ReLU / pool) ----
    gold_f = {}
    h = x
    for i, layer in enumerate(model.features):
        h = layer(h)
        if i == 2:  gold_f["conv1"] = h
        if i == 5:  gold_f["conv2"] = h
        if i == 7:  gold_f["conv3"] = h
        if i == 9:  gold_f["conv4"] = h
        if i == 12: gold_f["conv5"] = h
    h = torch.flatten(model.avgpool(h), 1)
    c = model.classifier
    h = c[2](c[1](h)); gold_f["fc6"] = h
    h = c[5](c[4](h)); gold_f["fc7"] = h
    h = c[6](h);       gold_f["fc8"] = h
    logits_f = h[0]

    # ---- fixed-point model, exactly as the engine computes it ----
    Win, Iin, _ = FORMATS[0][4]
    xq = qint(x, Win - Iin, 8, True)                      # image, ap_fixed<8,3>
    xq.to(torch.int8).numpy().astype(np.int8).tofile(os.path.join(args.out, "image.bin"))

    wfile = open(os.path.join(args.out, f"weights_pe{P}.bin"), "wb")
    bias_all, lines = [], []
    w_off = b_off = 0
    act = xq.double()                                     # integer activations
    C, H, Wd = 3, 224, 224
    for name, mod, (ww, wi), (bw, bi), (aw, ai, asg), (ow, oi, osg) in FORMATS:
        m = mods[mod]
        K, S, pad, pool = GEOM[name]
        Fw, Fb, Fa, Fo = ww - wi, bw - bi, aw - ai, ow - oi
        Fp = Fw + Fa                                      # accumulator scale
        shift = Fp - Fo
        assert 0 <= shift <= 31, (name, shift)

        wt = m.weight.detach()
        if wt.dim() == 2:                                 # FC: 1x1 conv on CxHxW vector
            if act.dim() == 4 and act.shape[2] > 1:
                act = act.reshape(1, -1, 1, 1)
            wt = wt.reshape(wt.shape[0], wt.shape[1], 1, 1)
            C, H, Wd = wt.shape[1], 1, 1
            act = act.reshape(1, C, 1, 1)
        Cout = wt.shape[0]
        wq = qint(wt, Fw, 8, True)                        # int8 weights
        bq16 = qint(m.bias.detach(), Fb, 16, True)        # 16-bit bias (ap_fixed<16,I>)
        bq = rshift_round(bq16, Fb - Fp)                  # aligned to accumulator
        if bq.abs().max() > 32767:
            print(f"WARNING {name}: aligned bias saturates int16")
            bq = bq.clamp(-32768, 32767)

        # integer conv (float64 is exact here: |sum| < 2^31 << 2^53)
        acc = Fn.conv2d(act, wq.double(), stride=S, padding=pad)
        assert acc.abs().max() < 2 ** 31, f"{name}: accumulator overflow"
        if pool:
            acc = Fn.max_pool2d(acc, 3, 2)                 # max on raw sums, like the engine
        v = acc.to(torch.int64) + bq.view(1, -1, 1, 1)
        if name != "fc8":
            v = v.clamp(min=0)                            # ReLU
        v = rshift_round(v, shift)
        v = v.clamp(-128, 127) if osg else v.clamp(0, 255)
        out_dtype = np.int8 if osg else np.uint8
        v.numpy().astype(out_dtype).tofile(os.path.join(args.out, f"golden_q_{name}.bin"))
        gold_f[name].numpy().astype(np.float32).tofile(os.path.join(args.out, f"golden_f_{name}.bin"))

        # pack weights: group of P output channels, taps in (ci, ky, kx) order
        groups = (Cout + P - 1) // P
        wpad = torch.zeros(groups * P, *wq.shape[1:], dtype=torch.int64)
        wpad[:Cout] = wq
        packed = wpad.reshape(groups, P, -1).permute(0, 2, 1).contiguous()   # [g][tap][p]
        packed.numpy().astype(np.int8).tofile(wfile)
        bias_all.append(bq.numpy().astype(np.int16))

        Ho, Wo = v.shape[2], v.shape[3]
        flags = (0 if name == "fc8" else 1) | (2 if asg else 0) | (4 if osg else 0)
        N = C * K * K
        lines.append(f"{name} {C} {H} {Wd} {Cout} {K} {S} {pad} {3 if pool else 1} "
                     f"{2 if pool else 1} {Ho} {Wo} {flags} {shift} {Fo} {w_off} {b_off}")
        print(f"{name:6s} in {C}x{H}x{Wd} -> out {Cout}x{Ho}x{Wo}  Fw={Fw} Fin={Fa} Fout={Fo} "
              f"shift={shift}  weight words={groups * N}")
        w_off += groups * N
        b_off += Cout
        act = v.double()
        C, H, Wd = Cout, Ho, Wo
    wfile.close()
    np.concatenate(bias_all).tofile(os.path.join(args.out, "bias.bin"))
    with open(os.path.join(args.out, "layers.txt"), "w") as f:
        f.write(f"# pe {P}\n# name Cin H W Cout K S pad poolk pools Ho Wo flags shift Fout w_off b_off\n")
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(classes) + "\n")

    # summary: fixed-point top-5 vs float top-5
    lq = torch.from_numpy(np.fromfile(os.path.join(args.out, "golden_q_fc8.bin"), dtype=np.int8)).float() / 4
    tf = logits_f.topk(5).indices.tolist()
    tq = lq.topk(5).indices.tolist()
    print("float top-5      :", [(i, classes[i]) for i in tf])
    print("fixed-point top-5:", [(i, classes[i]) for i in tq])
    print(f"Wrote {args.out}  (weights {w_off} words of {P} bytes, {b_off} biases)")


if __name__ == "__main__":
    main()
