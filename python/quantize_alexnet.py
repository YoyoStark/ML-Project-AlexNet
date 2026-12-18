"""
Fixed-point study for torchvision's pretrained AlexNet (for a Vivado HLS design).

What it does
  1. Calibration: runs the float model on some images and records, for every
     conv/fc layer, the range of its INPUT activation (min, max, 99.99th
     percentile of |x|), its weights and its biases, plus the output logits.
  2. Simulation: for each bit width (default 16, 12 and 8) it quantizes the
     weights, biases and the input activation of every conv/fc layer the way
     ap_fixed<W,I,AP_RND,AP_SAT> would (round to nearest, saturate), runs the
     images again and reports top-1 / top-5 accuracy next to the float model.
  3. Prints and saves a suggested ap_fixed<W,I> (or ap_ufixed for activations
     that are never negative, i.e. everything after a ReLU) per layer.

Usage (Windows, CPU torch is fine)
  pip install torch torchvision pillow
  python quantize_alexnet.py --data path\\to\\images
  python quantize_alexnet.py --data imgs --bits 16 12 8 --keep16 conv2 --bias16
  python quantize_alexnet.py --data imgs --act-range max      (no clipping)

Image folder formats accepted by --data
  a) Class subfolders (ImageFolder style). Folder names can be the class index
     0..999 (e.g. ImageNetV2) or the WordNet id (e.g. n01440764).
  b) A flat folder where each file name starts with the WordNet id, e.g.
     n01440764_tench.JPEG (the "imagenet-sample-images" set on GitHub:
     https://github.com/EliSchwartz/imagenet-sample-images, 1000 images,
     one per class).
  c) A flat folder plus --labels file.txt with lines "filename label", where
     label is the class index 0..999 or a WordNet id.
  d) Any images with no labels: accuracy is then reported as agreement with
     the float model's own predictions (top-1 match and "float top-1 inside
     quantized top-5").
  ImageNet class index = position of the WordNet id in the sorted list of the
  1000 ids. If your images cover fewer than 1000 classes, pass --wnids with a
  file listing all 1000 ids in order (e.g. LOC_synset_mapping.txt from the
  Kaggle ImageNet challenge; only the first word of each line is used).
"""
import argparse
import math
import os
import random
import re

import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import alexnet, AlexNet_Weights

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
WNID_RE = re.compile(r"^(n\d{8})")
LAYER_NAMES = {
    "features.0": "conv1", "features.3": "conv2", "features.6": "conv3",
    "features.8": "conv4", "features.10": "conv5",
    "classifier.1": "fc6", "classifier.4": "fc7", "classifier.6": "fc8",
}


# --------------------------------------------------------------------------- data
def list_images(folder):
    out = []
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.lower().endswith(IMG_EXT):
                out.append(os.path.join(root, fn))
    return sorted(out)


def load_wnid_list(path):
    with open(path) as f:
        ids = [line.split()[0] for line in f if line.strip()]
    if len(ids) != 1000:
        raise SystemExit(f"--wnids file has {len(ids)} ids, expected 1000")
    return {w: i for i, w in enumerate(ids)}


def build_samples(args):
    """Return a list of (path, label) where label is 0..999 or None."""
    paths = list_images(args.data)
    if not paths:
        raise SystemExit(f"No images found under {args.data}")

    labels = {}
    if args.labels:
        with open(args.labels) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    labels[os.path.basename(parts[0])] = parts[1]

    raw = []
    for p in paths:
        rel = os.path.relpath(p, args.data)
        parent = rel.split(os.sep)[0] if os.sep in rel else None
        if args.labels:
            raw.append((p, labels.get(os.path.basename(p))))
        elif parent is not None:
            raw.append((p, parent))
        else:
            m = WNID_RE.match(os.path.basename(p))
            raw.append((p, m.group(1) if m else None))

    wnid_index = load_wnid_list(args.wnids) if args.wnids else None
    found_wnids = sorted({l for _, l in raw if l and WNID_RE.match(l)})
    if found_wnids and wnid_index is None:
        if len(found_wnids) == 1000:
            wnid_index = {w: i for i, w in enumerate(found_wnids)}
        else:
            print(f"WARNING: found {len(found_wnids)} WordNet ids (< 1000) and no --wnids "
                  "file, so their class indices are unknown. Falling back to agreement "
                  "with the float model.")

    samples = []
    for p, l in raw:
        idx = None
        if l is not None:
            if l.isdigit() and 0 <= int(l) < 1000:
                idx = int(l)
            elif wnid_index is not None and l in wnid_index:
                idx = wnid_index[l]
        samples.append((p, idx))

    random.Random(0).shuffle(samples)
    if args.limit:
        samples = samples[:args.limit]
    return samples


def batches(samples, transform, batch_size):
    for i in range(0, len(samples), batch_size):
        chunk = samples[i:i + batch_size]
        x = torch.stack([transform(Image.open(p).convert("RGB")) for p, _ in chunk])
        y = torch.tensor([-1 if l is None else l for _, l in chunk])
        yield x, y


# ---------------------------------------------------------------- fixed point
def int_bits(max_abs, signed):
    """Integer bits I for ap_fixed<W,I> (sign bit included when signed)."""
    if max_abs <= 0:
        return 1 if signed else 0
    i = math.floor(math.log2(max_abs)) + 1       # bits to hold the integer part
    return i + 1 if signed else i


def quantize(x, W, I, signed):
    F = W - I                                     # fractional bits (may be > W or < 0)
    scale = 2.0 ** F
    if signed:
        qmin, qmax = -(2 ** (W - 1)), 2 ** (W - 1) - 1
    else:
        qmin, qmax = 0, 2 ** W - 1
    return torch.clamp(torch.round(x * scale), qmin, qmax) / scale


def fmt(W, I, signed):
    return f"ap_fixed<{W},{I}>" if signed else f"ap_ufixed<{W},{I}>"


# ---------------------------------------------------------------- calibration
class RangeStats:
    def __init__(self, sample=200_000):
        self.min, self.max, self.sample, self.vals = float("inf"), float("-inf"), sample, []

    def update(self, t):
        t = t.detach().flatten().float()
        self.min = min(self.min, t.min().item())
        self.max = max(self.max, t.max().item())
        if t.numel() > self.sample:
            t = t[torch.randint(0, t.numel(), (self.sample,))]
        self.vals.append(t.abs())

    def pct(self, q):
        v = torch.cat(self.vals)
        if v.numel() > 16_000_000:
            v = v[torch.randint(0, v.numel(), (16_000_000,))]
        return torch.quantile(v, q / 100.0).item()


def layers_of(model):
    return [(LAYER_NAMES[n], m) for n, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.Linear)) and n in LAYER_NAMES]


@torch.no_grad()
def calibrate(model, samples, transform, args):
    stats = {name: RangeStats() for name, _ in layers_of(model)}
    stats["logits"] = RangeStats()
    hooks = [m.register_forward_pre_hook(lambda m, inp, n=name: stats[n].update(inp[0]))
             for name, m in layers_of(model)]
    for x, _ in batches(samples[:args.calib], transform, args.batch):
        stats["logits"].update(model(x))
    for h in hooks:
        h.remove()
    return stats


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, samples, transform, args, ref_preds=None, act_q=None):
    """act_q: {layer_name: (W, I, signed)} applied to each layer input, and 'logits'."""
    hooks = []
    if act_q:
        for name, m in layers_of(model):
            W, I, s = act_q[name]
            hooks.append(m.register_forward_pre_hook(
                lambda m, inp, W=W, I=I, s=s: (quantize(inp[0], W, I, s),)))
    n = t1 = t5 = a1 = a5 = 0
    preds = []
    for x, y in batches(samples, transform, args.batch):
        out = model(x)
        if act_q:
            W, I, s = act_q["logits"]
            out = quantize(out, W, I, s)
        top5 = out.topk(5, dim=1).indices
        preds.append(top5[:, 0])
        lab = y >= 0
        n += lab.sum().item()
        t1 += (top5[lab, 0] == y[lab]).sum().item()
        t5 += (top5[lab] == y[lab, None]).any(1).sum().item()
        if ref_preds is not None:
            r = ref_preds[len(torch.cat(preds)) - len(y):len(torch.cat(preds))]
            a1 += (top5[:, 0] == r).sum().item()
            a5 += (top5 == r[:, None]).any(1).sum().item()
    for h in hooks:
        h.remove()
    total = len(samples)
    res = {"n_labeled": n, "top1": t1 / n if n else None, "top5": t5 / n if n else None,
           "agree1": a1 / total if ref_preds is not None else None,
           "agree5": a5 / total if ref_preds is not None else None}
    return res, torch.cat(preds)


def pct_str(v):
    return "   n/a" if v is None else f"{100 * v:6.2f}"


# ---------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="image folder (see formats above)")
    ap.add_argument("--labels", help="optional 'filename label' file")
    ap.add_argument("--wnids", help="optional file with the 1000 WordNet ids in class order")
    ap.add_argument("--limit", type=int, default=0, help="use at most N images (0 = all)")
    ap.add_argument("--calib", type=int, default=200, help="images used to measure ranges")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bits", type=int, nargs="+", default=[16, 12, 8])
    ap.add_argument("--act-range", choices=["pct", "max"], default="pct",
                    help="size activation integer bits from the percentile or the true max")
    ap.add_argument("--pct", type=float, default=99.99, help="percentile of |x| for --act-range pct")
    ap.add_argument("--keep16", nargs="*", default=[],
                    help="layers whose weights stay 16-bit at every width, e.g. conv2")
    ap.add_argument("--bias16", action="store_true", help="keep all biases 16-bit")
    ap.add_argument("--wint", nargs="*", default=[],
                    help="override weight integer bits per layer, e.g. conv2=1 "
                         "(weights outside the range saturate)")
    ap.add_argument("--out", default=os.path.join(here, "quantization_report.txt"))
    args = ap.parse_args()

    wint = {k: int(v) for k, v in (x.split("=") for x in args.wint)}
    torch.set_grad_enabled(False)
    weights = AlexNet_Weights.IMAGENET1K_V1
    transform = weights.transforms()          # resize 256, center crop 224, normalize
    float_model = alexnet(weights=weights).eval()
    float_state = {k: v.clone() for k, v in float_model.state_dict().items()}

    samples = build_samples(args)
    n_lab = sum(l is not None for _, l in samples)
    print(f"{len(samples)} images, {n_lab} with labels. Calibrating on {min(args.calib, len(samples))}...")

    stats = calibrate(float_model, samples, transform, args)
    float_res, float_preds = evaluate(float_model, samples, transform, args)

    report = []
    P = report.append
    P(f"AlexNet fixed-point study  |  images: {len(samples)} ({n_lab} labeled)  |  "
      f"calibration images: {min(args.calib, len(samples))}  |  activation range: "
      f"{'max' if args.act_range == 'max' else f'{args.pct}th pct of |x|'}")
    P("")
    P("Measured ranges (activation = INPUT of the layer; logits = fc8 output)")
    P(f"{'layer':<7}{'act min':>11}{'act max':>11}{'act pct':>11}{'max|w|':>10}{'w std':>9}{'max|b|':>9}")
    for name, m in layers_of(float_model):
        s = stats[name]
        P(f"{name:<7}{s.min:>11.4f}{s.max:>11.4f}{s.pct(args.pct):>11.4f}"
          f"{m.weight.abs().max().item():>10.4f}{m.weight.std().item():>9.4f}"
          f"{m.bias.abs().max().item():>9.4f}")
    s = stats["logits"]
    P(f"{'logits':<7}{s.min:>11.4f}{s.max:>11.4f}{s.pct(args.pct):>11.4f}")
    P("")

    results = [("float32", float_res)]
    suggestions = {}
    for W in args.bits:
        model = alexnet().eval()
        model.load_state_dict(float_state)
        act_q, sug = {}, {}
        for name, m in layers_of(model):
            Ww = 16 if name in args.keep16 else W
            Wb = 16 if args.bias16 else W
            Iw = wint.get(name, int_bits(m.weight.abs().max().item(), True))
            Ib = int_bits(m.bias.abs().max().item(), True)
            m.weight.copy_(quantize(m.weight, Ww, Iw, True))
            m.bias.copy_(quantize(m.bias, Wb, Ib, True))
            st = stats[name]
            signed = st.min < 0
            rng = st.pct(args.pct) if args.act_range == "pct" else max(abs(st.min), abs(st.max))
            Ia = int_bits(rng, signed)
            act_q[name] = (W, Ia, signed)
            sug[name] = (fmt(Ww, Iw, True), fmt(Wb, Ib, True), fmt(W, Ia, signed))
        st = stats["logits"]
        rng = st.pct(args.pct) if args.act_range == "pct" else max(abs(st.min), abs(st.max))
        act_q["logits"] = (W, int_bits(rng, True), True)
        sug["logits"] = ("", "", fmt(W, act_q["logits"][1], True))
        suggestions[W] = sug
        print(f"Evaluating {W}-bit...")
        res, _ = evaluate(model, samples, transform, args, ref_preds=float_preds, act_q=act_q)
        tag = f"{W}-bit" + (f" (16-bit weights: {','.join(args.keep16)})" if args.keep16 else "") \
              + (" (16-bit biases)" if args.bias16 else "") \
              + (f" (weight I: {' '.join(args.wint)})" if args.wint else "")
        results.append((tag, res))

    P("Accuracy (top-1/top-5 on labeled images; agreement = same answer as float model)")
    P(f"{'config':<50}{'top-1 %':>8}{'top-5 %':>8}{'agree1 %':>10}{'agree5 %':>10}")
    for tag, r in results:
        P(f"{tag:<50}{pct_str(r['top1']):>8}{pct_str(r['top5']):>8}"
          f"{pct_str(r['agree1']):>10}{pct_str(r['agree5']):>10}")
    P("")
    for W, sug in suggestions.items():
        P(f"Suggested types for {W}-bit (ap_fixed<W,I>: W total bits, I integer bits incl. sign; "
          f"use AP_RND, AP_SAT on activations)")
        P(f"{'layer':<7}{'weights':<20}{'bias':<20}{'input activation':<20}")
        for name, (w, b, a) in sug.items():
            P(f"{name:<7}{w:<20}{b:<20}{a:<20}")
        P("")
    P("Notes: accumulators should be wider than the operands (e.g. ap_fixed<32,I+8> or more) "
      "so that sums of many products do not overflow; only stored values are quantized here.")
    P("A negative I (e.g. ap_fixed<16,-4>) means the values are below 2^-5, so every bit is "
      "fractional; if your HLS version rejects it, use I=1 and add the missing bits to W.")

    text = "\n".join(report)
    print("\n" + text)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
