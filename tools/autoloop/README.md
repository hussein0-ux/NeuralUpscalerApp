# autoloop: self-improving upscaler loop

One file, `autoloop.py`. Tests: `python -m pytest tools/autoloop -q` (16 tests, written first).

## Run (Colab T4 or any GPU)
    pip install torch opencv-python-headless scikit-image onnx
    python autoloop.py run --video a.mp4 --video b.mp4 --state loop --iters 1500 --budget-gmac 300
Stops when `loop/STOP` exists, or by `--max-gens N` / `--hours H`. Re-running resumes from `loop/state.json`.
Read `loop/scoreboard.md`; the champion is `loop/champion.pt` and `loop/champion.onnx` (960x540 input, 2x).
Give it 2+ videos: the last one is held out. With one video the last 20% is held out but it is the same scene.

## What the feedback is
Ground truth: the original frames are the target, the input is a 2x area-downscaled JPEG copy. Q (0..1) =
.25 SSIM + .25 gradient similarity + .15 detail gain + .15 temporal steadiness + .10 PSNR/50 + .10 halo-free.
Detail gain, temporal error (change between frames vs the truth's own change) and halo (pixels outside the truth's
local range) exist so that blur, shimmer and over-sharpening all lose. Fresh held-out clips every generation.

## Promotion gate
A challenger replaces the champion only if finite, inside the GMAC budget, Q better by 0.003+, flicker no more than
10% worse, halos no more than 1.5x. The champion is re-scored on the same clips each generation, so it cannot regress.

## Comparing with FSR / DLSS
Built in: nearest, bicubic, Lanczos, `fsr1_style` (Lanczos + EASU-style clamp + RCAS; not bit-exact FSR 1).
DLSS 5 and FSR 4 take engine motion vectors, depth/jitter or carried state, which a video file does not have, so they cannot be run on video.
For any other tool (mpv FSR shader, Upscayl, an FSR4/DLSS capture):
    python autoloop.py dump-bench --video a.mp4 --out bench      # writes clipN_000_lr.png and _truth.png
    # upscale each *_lr.png 2x with the tool, save as clipN_000.png in a folder
    python autoloop.py run ... --engine mytool=THAT_FOLDER
Use the same --video/--seed/--eval-clips/--eval-len for both commands so the clips match.

## Limits
Q is a proxy for eyes; the loop can only be as good as it. Look at the output. Real phone latency is not measured here:
GMAC is the cost model, so send `champion.onnx` through AI Hub before trusting the budget.
