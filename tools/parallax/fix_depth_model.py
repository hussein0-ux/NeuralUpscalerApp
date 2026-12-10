#!/usr/bin/env python3
"""Fix Depth Anything V2 Small to a static 1x3x224x392 input (the NPU needs static shapes), simplify the graph,
and fail unless the result matches the original model.

Usage: python fix_depth_model.py model.onnx [output.onnx]   (without output.onnx the file is replaced)
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import onnxslim

HEIGHT, WIDTH = 224, 392
MAX_ERROR = 1e-3  # largest allowed difference, as a fraction of the original's depth range


def run(path, image):
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run(None, {session.get_inputs()[0].name: image})[0]


def test_images():
    """Two deterministic inputs in the range of ImageNet-normalised pixels: smooth gradients and noise."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    gradients = np.stack([x / WIDTH, y / HEIGHT, (x + y) / (WIDTH + HEIGHT)])[None] * 4 - 2
    noise = np.random.default_rng(1).uniform(-2, 2, (1, 3, HEIGHT, WIDTH))
    return [gradients.astype(np.float32), noise.astype(np.float32)]


def main(source, target):
    model = onnx.load(source)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    for dim, value in zip(dims, (1, 3, HEIGHT, WIDTH)):
        dim.Clear()
        dim.dim_value = value
    del model.graph.value_info[:]

    slim = onnxslim.slim(model)
    temporary = target + ".tmp"
    onnx.save(slim, temporary)
    onnx.checker.check_model(temporary)

    for image in test_images():
        expected, actual = run(source, image), run(temporary, image)
        if actual.shape != (1, HEIGHT, WIDTH):
            sys.exit(f"wrong output shape {actual.shape}")
        error = np.abs(expected - actual).max() / (expected.max() - expected.min())
        print(f"max error {error:.2e} of depth range")
        if not error <= MAX_ERROR:
            sys.exit("fixed model does not match the original")

    shape_ops = sum(node.op_type == "Shape" for node in slim.graph.node)
    print(f"nodes {len(model.graph.node)} -> {len(slim.graph.node)}, Shape ops left: {shape_ops}")
    os.replace(temporary, target)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[-1])
