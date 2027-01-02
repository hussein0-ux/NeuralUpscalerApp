"""Checks the wrapped model against bicubic on real frames. Usage: test_model.py model.onnx frames.npy (N,400,720,3 uint8 RGB or BGR)."""
import sys
import cv2
import numpy as np
import onnx
import onnxruntime as ort

K = np.array([0.2126, 0.7152, 0.0722], np.float32)
m = onnx.load(sys.argv[1])
frames = np.load(sys.argv[2])
for v, k in ((m.graph.input[0], 1), (m.graph.output[0], 2)):   # size the model for the half-size test input
    d = v.type.tensor_type.shape.dim
    d[2].dim_value, d[3].dim_value = frames.shape[1] // 2 * k, frames.shape[2] // 2 * k
s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
psnr = lambda a, b: 10 * np.log10(255.0 ** 2 / np.mean((a.astype(np.float64) - b) ** 2))
for i in (0, 24, 40):
    hr = frames[i]
    h, w = hr.shape[:2]
    lr = cv2.resize(hr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    out = s.run(None, {"image": lr.transpose(2, 0, 1)[None]})[0][0].transpose(1, 2, 0)
    if out.shape[2] == 1:   # brightness only: the colour comes from the input, as the app's shader adds it
        up = cv2.resize(lr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        out = np.clip(up + (out[..., 0] - up @ K)[..., None] + 0.5, 0, 255).astype(np.uint8)
    bic = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)
    print(f"frame {i}: in {lr.shape[1]}x{lr.shape[0]} out {out.shape[1]}x{out.shape[0]}  bicubic {psnr(bic, hr):.2f}  model {psnr(out, hr):.2f}")
    assert out.shape == hr.shape and psnr(out, hr) > psnr(bic, hr) + 0.5
