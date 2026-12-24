"""Wraps ArtCNN (luma in, luma x2 out; MIT, github.com/Artoriuz/ArtCNN) as an 8-bit RGB model for the app's NPU path.

input  uint8 [1,3,H,W]  ->  output uint8 [1,3,2H,2W]
New luma from ArtCNN, colour upsampled bilinearly. The spatial size here (400x720) is only a template:
OnnxSize.java rewrites it for each video, so no operator may hold a size constant.

Usage: python3 make_rgb_model.py ArtCNN_C4F16.onnx ../../app/src/main/assets/models/ArtCNN_C4F16_rgb.onnx
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, version_converter

H, W = 400, 720


def build(src):
    core = onnx.load(src)
    opset = max(o.version for o in core.opset_import if o.domain in ("", "ai.onnx"))
    g = core.graph
    cin, cout = g.input[0].name, g.output[0].name
    k = np.array([0.2126, 0.7152, 0.0722], np.float32).reshape(1, 3, 1, 1)
    const = lambda n, a: numpy_helper.from_array(np.asarray(a), n)
    init = [const("w_luma", k), const("w_in", np.float32(1 / 255)), const("w_255", np.float32(255)),
            const("w_half", np.float32(0.5)), const("w_zero", np.float32(0)),
            const("w_scales", np.array([1, 1, 2, 2], np.float32))]
    pre = [helper.make_node("Cast", ["image"], ["image_f"], to=TensorProto.FLOAT),
           helper.make_node("Mul", ["image_f", "w_in"], ["rgb"]),
           helper.make_node("Conv", ["rgb", "w_luma"], [cin])]
    post = [helper.make_node("Resize", ["rgb", "", "w_scales"], ["rgb_up"], mode="linear",
                             coordinate_transformation_mode="half_pixel"),
            helper.make_node("Conv", ["rgb_up", "w_luma"], ["y_up"]),
            helper.make_node("Sub", [cout, "y_up"], ["delta"]),
            helper.make_node("Add", ["rgb_up", "delta"], ["merged"]),
            helper.make_node("Mul", ["merged", "w_255"], ["m255"]),
            helper.make_node("Add", ["m255", "w_half"], ["rounded"]),
            helper.make_node("Clip", ["rounded", "w_zero", "w_255"], ["clipped"]),
            helper.make_node("Cast", ["clipped"], ["upscaled"], to=TensorProto.UINT8)]
    graph = helper.make_graph(
        pre + list(g.node) + post, "artcnn_rgb",
        [helper.make_tensor_value_info("image", TensorProto.UINT8, [1, 3, H, W])],
        [helper.make_tensor_value_info("upscaled", TensorProto.UINT8, [1, 3, 2 * H, 2 * W])],
        list(g.initializer) + init)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], producer_name="neuralupscaler")
    m.ir_version = min(core.ir_version, 9)
    onnx.checker.check_model(m)
    return m


if __name__ == "__main__":
    onnx.save(build(sys.argv[1]), sys.argv[2])
    print("wrote", sys.argv[2])
