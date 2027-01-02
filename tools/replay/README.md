# Face overlay replay

Offline replica of the live face overlay, used to look at real frames and to measure ghosting (a second face drawn over the real one).
It runs the app's own `FaceMath` / `FaceTracks` (Java) with the real YuNet and GFPGAN v1.4 weights (Python), and scores every displayed
frame by how far the overlay moved the low-frequency picture (`lowDev`, 0..1; below ~0.15 shows no duplicate contour, the same restoration
drawn with perfect timing scores about 0.03).

1. Frames: `ffmpeg -i clip.mp4 -vf fps=24000/1001 seg/f_%04d.png` (number from 0000).
2. `python3 detall.py` (YuNet detections `seg/dets_*.txt`; needs `opencv-python` and `face_detection_yunet_2023mar.onnx`).
3. `java ... com.neuralupscaler.app.MotionReplay prep seg` writes each face's 512x512 crop.
4. `python3 restoreall.py` runs GFPGAN on every crop (needs `GFPGANv1.4.pth` and the `gfpgan` package's `archs`).
5. `java ... MotionReplay sim seg <gapMs> <trueLagMs> <assumedLagMs> <detMs> <restoreMs> <amt> <rep> <none|cut> [worst.png]`.

`-Dt0=.. -Dt1=..` override the trust thresholds to sweep them; `-Dnogate=1` switches the display-time check off.
`PipelineReplay` composites one frame; `FaceOverlayGhostTest` is the unit-test version of the same check on synthetic pictures.
