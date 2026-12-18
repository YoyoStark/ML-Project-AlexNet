"""
Export the weights and biases of torchvision's pretrained AlexNet to a text file.

Usage:
    pip install torch torchvision
    python export_alexnet_weights.py                  # writes alexnet_weights.txt
    python export_alexnet_weights.py --out my.txt     # custom output name
    python export_alexnet_weights.py --summary-only   # shapes and stats only (small file)

The full file is large (about 61 million numbers, roughly 0.7 GB of text),
because AlexNet's fully connected layers hold most of the parameters.
"""
import argparse
import os

import numpy as np
import torch
from torchvision.models import alexnet, AlexNet_Weights


def main():
    parser = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--out", default=os.path.join(here, "alexnet_weights.txt"))
    parser.add_argument("--summary-only", action="store_true",
                        help="write only shapes and statistics, not every value")
    parser.add_argument("--fmt", default="%.8e", help="number format for each value")
    args = parser.parse_args()

    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    model.eval()

    # Human readable layer names, keyed by the module index in torchvision
    names = {
        "features.0": "conv1", "features.3": "conv2", "features.6": "conv3",
        "features.8": "conv4", "features.10": "conv5",
        "classifier.1": "fc6", "classifier.4": "fc7", "classifier.6": "fc8",
    }

    total = 0
    with open(args.out, "w") as f:
        f.write("# torchvision AlexNet, weights = AlexNet_Weights.IMAGENET1K_V1\n")
        f.write(f"# torch {torch.__version__}\n")
        f.write("# Conv weight shape: [out_channels][in_channels][kH][kW]\n")
        f.write("# FC weight shape:   [out_features][in_features]\n")
        f.write("# Values are written flattened in row-major (C) order, one row per line.\n\n")
        f.write("# Architecture:\n")
        for line in str(model).splitlines():
            f.write("#   " + line + "\n")
        f.write("\n")

        for pname, p in model.state_dict().items():
            module, kind = pname.rsplit(".", 1)          # e.g. features.0, weight
            layer = names.get(module, module)
            arr = p.detach().cpu().numpy().astype(np.float32)
            total += arr.size
            f.write(f"===== {layer}.{kind}  ({pname})  shape={list(arr.shape)}  "
                    f"count={arr.size}  min={arr.min():.6g}  max={arr.max():.6g}  "
                    f"mean={arr.mean():.6g}  std={arr.std():.6g}\n")
            if args.summary_only:
                continue
            # one line per output channel / output neuron
            rows = arr.reshape(arr.shape[0], -1) if arr.ndim > 1 else arr.reshape(1, -1)
            np.savetxt(f, rows, fmt=args.fmt, delimiter=" ")
            f.write("\n")

        f.write(f"# Total parameters: {total}\n")

    print(f"Wrote {args.out}  ({total:,} parameters)")


if __name__ == "__main__":
    main()
