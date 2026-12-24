"""Checks the wrapped model against bicubic on real frames. Usage: test_model.py model.onnx frames.npy (N,400,720,3 uint8 RGB or BGR)."""
import sys
import cv2
import numpy as np
import onnxruntime as ort

s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
frames = np.load(sys.argv[2])
psnr = lambda a, b: 10 * np.log10(255.0 ** 2 / np.mean((a.astype(np.float64) - b) ** 2))
for i in (0, 24, 40):
    hr = frames[i]
    h, w = hr.shape[:2]
    lr = cv2.resize(hr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    out = s.run(None, {"image": lr.transpose(2, 0, 1)[None]})[0][0].transpose(1, 2, 0)
    bic = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)
    print(f"frame {i}: in {lr.shape[1]}x{lr.shape[0]} out {out.shape[1]}x{out.shape[0]}  bicubic {psnr(bic, hr):.2f}  model {psnr(out, hr):.2f}")
    assert out.shape == hr.shape and psnr(out, hr) > psnr(bic, hr) + 0.5
