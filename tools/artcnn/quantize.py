"""Quantises the wrapped ArtCNN model for the Hexagon NPU (QDQ, uint8 image in and out, scale 1/255).

Usage: python3 quantize.py ArtCNN_C4F16.onnx frames.npy out.onnx [8|16]   (activation bits)
frames.npy: (N, H, W, 3) uint8 video frames used for calibration.
"""
import os
import sys
import tempfile
import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_luma_model import H, W, build  # noqa: E402


def float_io(m):
    """The same wrapper with float 0..1 in and out, which is what the quantiser needs."""
    g = m.graph
    last = next(n for n in g.node if n.output[0] == "m255").input[0]   # the picture before it becomes 0..255
    nodes = [n for n in g.node if not (n.op_type == "Cast" and n.input[0] in ("image", "clipped"))
             and n.output[0] not in ("rgb", "m255", "rounded", "clipped")]
    for n in nodes:
        for i, name in enumerate(n.input):
            if name == "rgb":
                n.input[i] = "image"
    nodes.append(helper.make_node("Clip", [last, "w_zero", "w_one"], ["upscaled"]))
    inits = [t for t in g.initializer if t.name not in ("w_in", "w_255", "w_half")]
    inits.append(helper.make_tensor("w_one", TensorProto.FLOAT, [], [1.0]))
    graph = helper.make_graph(nodes, g.name,
                              [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, H, W])],
                              [helper.make_tensor_value_info("upscaled", TensorProto.FLOAT, [1, 1, 2 * H, 2 * W])], inits)
    out = helper.make_model(graph, opset_imports=m.opset_import)
    out.ir_version = m.ir_version
    onnx.checker.check_model(out)
    return out


class Frames(CalibrationDataReader):
    def __init__(self, path):
        f = np.load(path)
        imgs = [cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC) for x in f[1::4]]   # odd frames only
        black, white = np.zeros_like(imgs[0]), np.full_like(imgs[0], 255)                # pin the range to 0..1
        self.it = iter([{"image": (x.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)} for x in imgs + [black, white]])

    def get_next(self):
        return next(self.it, None)


def uint8_edges(m):
    """For 16-bit activations: 8-bit pixels in and out, converted at the two ends."""
    g = m.graph
    g.initializer.extend([helper.make_tensor("px_scale", TensorProto.FLOAT, [], [1 / 255]),
                          helper.make_tensor("px_zero", TensorProto.UINT8, [], [0])])
    for n in g.node:
        for i, name in enumerate(n.input):
            if name == "image":
                n.input[i] = "image_f"
        for i, name in enumerate(n.output):
            if name == "upscaled":
                n.output[i] = "upscaled_f"
    g.node.insert(0, helper.make_node("DequantizeLinear", ["image", "px_scale", "px_zero"], ["image_f"], name="px_in"))
    g.node.append(helper.make_node("QuantizeLinear", ["upscaled_f", "px_scale", "px_zero"], ["upscaled"], name="px_out"))
    for v in list(g.input) + list(g.output):
        v.type.tensor_type.elem_type = TensorProto.UINT8
    del g.value_info[:]
    onnx.checker.check_model(m)
    return m


def uint8_io(m):
    """Drops the first QuantizeLinear and last DequantizeLinear so the model takes and returns 8-bit pixels."""
    g = m.graph
    const = {t.name: onnx.numpy_helper.to_array(t) for t in g.initializer}
    first = next(n for n in g.node if n.op_type == "QuantizeLinear" and n.input[0] == "image")
    last = next(n for n in g.node if n.op_type == "DequantizeLinear" and n.output[0] == "upscaled")
    for n in (first, last):
        scale, zp = float(const[n.input[1]]), int(const[n.input[2]])
        assert abs(scale * 255 - 1) < 0.02 and zp == 0 and const[n.input[2]].dtype == np.uint8, (n.name, scale, zp)
    q_in, q_out = first.output[0], last.input[0]
    g.node.remove(first)
    g.node.remove(last)
    for n in g.node:
        for i, name in enumerate(n.input):
            if name == q_in:
                n.input[i] = "image"
        for i, name in enumerate(n.output):
            if name == q_out:
                n.output[i] = "upscaled"
    for v in list(g.input) + list(g.output):
        v.type.tensor_type.elem_type = TensorProto.UINT8
    del g.value_info[:]   # stale sizes would fight OnnxSize's rewrite
    used = {i for n in g.node for i in n.input}
    for t in [t for t in g.initializer if t.name not in used]:
        g.initializer.remove(t)
    onnx.checker.check_model(m)
    return m


if __name__ == "__main__":
    src, frames, dst = sys.argv[1:4]
    bits = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    with tempfile.TemporaryDirectory() as d:
        f32, pre, q = (os.path.join(d, n) for n in ("f.onnx", "p.onnx", "q.onnx"))
        onnx.save(float_io(build(src)), f32)
        model = pre if qnn_preprocess_model(f32, pre) else f32
        cfg = get_qnn_qdq_config(model, Frames(frames), per_channel=True,
                                 activation_type=QuantType.QUInt16 if bits == 16 else QuantType.QUInt8,
                                 weight_type=QuantType.QUInt8)
        quantize(model, q, cfg)
        m = onnx.load(q)
        m = uint8_io(m) if bits == 8 else uint8_edges(m)
        onnx.save(m, dst)
    print("wrote", dst)
