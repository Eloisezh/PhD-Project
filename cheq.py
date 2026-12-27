"""
CHEQ: Channel-normalized Histogram-Entropy Quantization

Decide which Conv / MatMul layers to quantize first with symmetric per-channel INT8.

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

SAM3 (several ONNX files, one ranking, node names become module::node):
    python cheq.py --model sam3_vision_encoder.onnx sam3_text_encoder.onnx
        sam3_decoder_text.onnx --ops Conv MatMul --output arr_cheq_sam3.py

Without --ops the layers are chosen by name, as in ewq.ipynb (YOLO).
With --ops they are chosen by operator type, and --ratio counts only their parameters.
The scores assume quantization with per_channel=True, weight_type=QuantType.QInt8.

Notebook:
    from cheq import rank_layers, group_blocks, select_nodes
    layers, total = rank_layers("yolo26n-seg.onnx")
    arr_new = [[x["node"], x["params"]] for x in layers]
    nodes, actual_ratio = select_nodes(layers, total, 0.5)
    layers, total = rank_layers([vision, text, decoder], ops=["Conv", "MatMul"])
"""
import argparse
import os
import re
from itertools import groupby
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


# output channel axis of the weight, the one ORT uses for per-channel quantization
CHANNEL_AXIS = {"Conv": 0, "MatMul": -1}


def candidates(graph, ops=None):
    """
    Return [(node name, weight initializer, channel axis)] of the layers to score.
    ops=None: chosen by weight name. Otherwise: every node of these operator types
    whose second input is a stored weight with at least 2 dimensions.
    """
    if ops is None:
        # same candidate definition as ewq.ipynb and full_compare.py
        node_of = {inp: node.name for node in graph.node for inp in node.input}
        return [(node_of[init.name], init, 0) for init in graph.initializer
                if "weight" in init.name and "conv" in init.name]

    inits = {init.name: init for init in graph.initializer}
    found = {}
    for node in graph.node:
        if node.op_type not in ops or len(node.input) < 2:
            continue
        init = inits.get(node.input[1])
        if init is None or len(init.dims) < 2:
            continue
        if init.name in found:
            raise ValueError(f"{init.name} is shared by {found[init.name][0]} and {node.name}")
        found[init.name] = (node.name, init, CHANNEL_AXIS[node.op_type])
    return list(found.values())


def channel_normalized_entropy(w, axis=0, debug=False):
    """Entropy (nats) of the per-channel symmetric INT8 codes; axis = output channel."""
    w = np.moveaxis(w, axis, 0)
    if debug:
        print(w.reshape(w.shape[0], -1)[0])
    w = w.reshape(w.shape[0], -1).astype(np.float64)    # one row per output channel
    if debug:
        print('//////', w.shape)
    peak = np.abs(w).max(axis=1, keepdims=True)
    peak[peak == 0] = 1                                 # all-zero channel stays zero
    if debug:
        print('yyy', peak[0])
    codes = np.rint(w / peak * 127).astype(int)         # -127 ... 127
    if debug:
        print('xxx', codes.ravel().shape)
    counts = np.bincount(codes.ravel() + 127, minlength=255)
    if debug:
        print('ccc', counts)
    p = counts[counts > 0] / codes.size
    return float(-(p * np.log(p)).sum())


def rank_layers(model_path, ops=None, debug=False):
    """
    Return (layers, total_params). model_path: one ONNX path or a list of them.
    layers: dicts with node, params, entropy, score; quantize-first order.
    total_params: the ratio denominator. ops=None: all initializer parameters, as in
    full_compare.py. Otherwise: the parameters of the candidate layers.
    """
    paths = [model_path] if isinstance(model_path, (str, os.PathLike)) else list(model_path)

    layers = []
    total_params = 0
    for path in paths:
        graph = onnx.load(path).graph
        prefix = f"{Path(path).stem}::" if len(paths) > 1 else ""
        found = candidates(graph, ops)
        for name, init, axis in found:
            w = numpy_helper.to_array(init)
            h = channel_normalized_entropy(w, axis, debug)
            layers.append({
                "node": prefix + name,
                "params": int(w.size),
                "entropy": h,
                "score": 2 * h + float(np.log(w.size)),
            })
        counted = graph.initializer if ops is None else [init for _, init, _ in found]
        total_params += sum(int(np.prod(init.dims)) for init in counted)
        # any reference keeps the whole model in memory; drop all before the next load
        graph = found = counted = init = None

    layers.sort(key=lambda x: -x["score"])
    return layers, total_params


def select_nodes(layers, total_params, ratio):
    """Ranking prefix whose parameter share is closest to ratio (rule of full_compare.py)."""
    share = np.cumsum([0] + [x["params"] for x in layers]) / total_params
    k = int(np.abs(share - ratio).argmin())
    return [x["node"] for x in layers[:k]], float(share[k])


def group_blocks(arr):
    """
    Put neighbouring [node, params] entries of the same block into one list.
    A block is model.X (YOLO), blocks.X or layers.X (SAM3); other layers stand alone.
    """
    def block(item):
        m = re.search(r"model\.\d+/|(?:blocks|layers)\.\d+", item[0])
        return item[0][:m.end()] if m else item[0]
    return [list(g) for _, g in groupby(arr, key=block)]


def main():
    parser = argparse.ArgumentParser(description="CHEQ layer ranking for per-channel INT8")
    parser.add_argument("--model", nargs="+", default=["yolo26n-seg.onnx"],
                        help="one or more ONNX files, ranked together")
    parser.add_argument("--ops", nargs="+", choices=list(CHANNEL_AXIS),
                        help="choose layers by operator type (SAM3); default: by weight name")
    parser.add_argument("--ratio", type=float, help="parameter share to quantize, e.g. 0.5")
    parser.add_argument("--output", help="write arr_cheq and arr_cheq_block to this .py file")
    parser.add_argument("--debug", action="store_true", help="print the steps of every layer")
    args = parser.parse_args()

    layers, total = rank_layers(args.model, args.ops, args.debug)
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
            f.write(f"# CHEQ ranking of {' '.join(args.model)}, quantize first -> last\n")
            f.write("arr_cheq = [\n" + "".join(f"    {x},\n" for x in arr) + "]\n\n")
            f.write("# neighbouring layers of the same block in one list\n")
            f.write("arr_cheq_block = [\n")
            f.write("".join(f"    {g},\n" for g in group_blocks(arr)) + "]\n")
        print(f"\nsaved to {args.output}")


if __name__ == "__main__":
    main()
