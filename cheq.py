"""
CHEQ: Channel-normalized Histogram-Entropy Quantization

Decide which Conv layers to quantize first with symmetric per-channel INT8.

For each layer with weight W (C output channels, n weights in total):
    1. q  = round(W_c / max|W_c| * 127)      each output channel c on its own scale
    2. H  = -sum_k p_k ln(p_k)               p = histogram of q over the whole layer
    3. s  = 2H + ln(n)
Sort by s, high to low. High s = little weight noise per quantized parameter
= quantize first.

Command line:
    python cheq.py --model yolo26n-seg.onnx
    python cheq.py --model yolo26n-seg.onnx --ratio 0.5
    python cheq.py --model yolo26n-seg.onnx --output arr_cheq.py

Notebook:
    from cheq import rank_layers, group_blocks, select_nodes
    layers, total = rank_layers("yolo26n-seg.onnx")
    arr_new = [[x["node"], x["params"]] for x in layers]
    nodes, actual_ratio = select_nodes(layers, total, 0.5)
"""
import argparse
import re
from itertools import groupby

import numpy as np
import onnx
from onnx import numpy_helper


def channel_normalized_entropy(w):
    """Entropy (nats) of the per-channel symmetric INT8 codes of a Conv weight."""
    w = w.reshape(w.shape[0], -1).astype(np.float64)    # axis 0 = output channel
    peak = np.abs(w).max(axis=1, keepdims=True)
    peak[peak == 0] = 1                                 # all-zero channel stays zero
    codes = np.rint(w / peak * 127).astype(int)         # -127 ... 127
    counts = np.bincount(codes.ravel() + 127, minlength=255)
    p = counts[counts > 0] / codes.size
    return float(-(p * np.log(p)).sum())


def rank_layers(model_path):
    """
    Return (layers, total_params).
    layers: dicts with node, params, entropy, score; quantize-first order.
    total_params: all initializer parameters, the ratio denominator of full_compare.py.
    """
    graph = onnx.load(model_path).graph
    node_of = {inp: node.name for node in graph.node for inp in node.input}

    layers = []
    for init in graph.initializer:
        # same candidate definition as ewq.ipynb and full_compare.py
        if "weight" in init.name and "conv" in init.name:
            w = numpy_helper.to_array(init)
            h = channel_normalized_entropy(w)
            layers.append({
                "node": node_of[init.name],
                "params": int(w.size),
                "entropy": h,
                "score": 2 * h + float(np.log(w.size)),
            })

    layers.sort(key=lambda x: -x["score"])
    total_params = sum(int(np.prod(init.dims)) for init in graph.initializer)
    return layers, total_params


def select_nodes(layers, total_params, ratio):
    """Ranking prefix whose parameter share is closest to ratio (rule of full_compare.py)."""
    share = np.cumsum([0] + [x["params"] for x in layers]) / total_params
    k = int(np.abs(share - ratio).argmin())
    return [x["node"] for x in layers[:k]], float(share[k])


def group_blocks(arr):
    """Put neighbouring [node, params] entries of the same model.X into one list."""
    def block(item):
        return re.search(r"model\.(\d+)/", item[0]).group(1)
    return [list(g) for _, g in groupby(arr, key=block)]


def main():
    parser = argparse.ArgumentParser(description="CHEQ layer ranking for per-channel INT8")
    parser.add_argument("--model", default="yolo26n-seg.onnx")
    parser.add_argument("--ratio", type=float, help="parameter share to quantize, e.g. 0.5")
    parser.add_argument("--output", help="write arr_cheq and arr_cheq_block to this .py file")
    args = parser.parse_args()

    layers, total = rank_layers(args.model)
    arr = [[x["node"], x["params"]] for x in layers]

    print(f"{'rank':>4} {'score':>8} {'H':>7} {'params':>9}  node")
    for i, x in enumerate(layers, 1):
        print(f"{i:>4} {x['score']:>8.4f} {x['entropy']:>7.4f} {x['params']:>9}  {x['node']}")
    print(f"\n{len(layers)} layers, {sum(p for _, p in arr)} of {total} parameters")

    if args.ratio is not None:
        nodes, actual = select_nodes(layers, total, args.ratio)
        print(f"\nratio {args.ratio} -> {len(nodes)} layers, actual {actual:.4%}\n{nodes}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(f"# CHEQ ranking of {args.model}, quantize first -> last\n")
            f.write("arr_cheq = [\n" + "".join(f"    {x},\n" for x in arr) + "]\n\n")
            f.write("# neighbouring layers of the same block in one list\n")
            f.write("arr_cheq_block = [\n")
            f.write("".join(f"    {g},\n" for g in group_blocks(arr)) + "]\n")
        print(f"\nsaved to {args.output}")


if __name__ == "__main__":
    main()
