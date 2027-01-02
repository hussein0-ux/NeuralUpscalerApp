#!/usr/bin/env python3
"""Offline test of the "holographic window" idea: monocular depth -> off-axis parallax view, on real footage.

It answers, before any NPU or camera work is spent:
  depth_flicker        how much the depth map of the same surface changes from frame to frame (0..1, per-frame normalised)
  scale_jitter         how much the raw depth range pumps between frames (0 = steady; Depth Anything gives arbitrary scale per frame)
  view_flicker_excess  shimmer the parallax view ADDS on top of the video's own motion (0..1 of full scale)
  hole_frac            share of the picture interior the video never showed but a head movement reveals (1 px cracks and the border strip ignored)
  face_relief          depth spread across the middle of detected faces relative to the face-to-surroundings step (a face should be nearly flat)
  cuts                 shot changes found; transitions across them are left out of the three temporal numbers
and it writes contact sheets: frame | depth | view from the left | view from the right | revealed holes.

Run on Colab (needs the model download):
    pip install transformers torch opencv-python-headless pillow
    python parallax_test.py --video clip.mp4 --start 300 --count 48 --depth da2s --out out
`--depth fake` uses a blurred-luminance stand-in so the plumbing can be exercised offline; its numbers say nothing about Depth Anything.
"""
import argparse, json, math, os
import cv2
import numpy as np


# ------------------------------------------------------------------------------------------------ depth helpers
def norm_depth(d):
    """Per-frame 0..1 (1 = near) using the 2nd and 98th percentiles, so arbitrary scale and offset drop out."""
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    return np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)


def fake_depth(frame):
    """NOT a depth model. Blurred brightness plus a floor ramp; steady in time so it only exercises the plumbing."""
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 12)
    ramp = np.linspace(0, 1, frame.shape[0], dtype=np.float32)[:, None] * 60
    return g + ramp


_PIPE = {}


def da2s_depth(frame):
    """Depth Anything V2 Small through transformers. Output is relative inverse depth (larger = nearer)."""
    if "p" not in _PIPE:
        import torch
        from transformers import pipeline
        _PIPE["p"] = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=0 if torch.cuda.is_available() else -1)
    from PIL import Image
    out = _PIPE["p"](Image.fromarray(frame))["predicted_depth"]
    d = out.squeeze().cpu().numpy().astype(np.float32)
    return cv2.resize(d, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_CUBIC)


def local_depth_fn(weights, repo):
    """Depth Anything V2 Small from a local state_dict file plus a clone of github.com/DepthAnything/Depth-Anything-V2 (model code only)."""
    import sys, torch
    sys.path.insert(0, repo)
    from depth_anything_v2.dpt import DepthAnythingV2
    m = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    m = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return lambda frame: m.infer_image(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 518).astype(np.float32)


# ------------------------------------------------------------------------------------------------ the view
def render_view(frame, depth, ex, ey, max_shift_px, screen_depth=0.5, fill=True):
    """View from an eye offset (ex, ey in -1..1 units). depth is 0..1, 1 = near. A point at the screen depth does not move; nearer
    points move against the eye, farther ones with it, by up to max_shift_px * |d - screen_depth|. Nearer points win overlaps.
    Returns (image, holes) where holes marks pixels no source point landed on (before filling)."""
    h, w = depth.shape
    sx = np.rint(-max_shift_px * ex * (depth - screen_depth)).astype(np.int32)
    sy = np.rint(-max_shift_px * ey * (depth - screen_depth)).astype(np.int32)
    out = np.zeros_like(frame)
    filled = np.zeros((h, w), bool)
    q = np.clip(np.rint(depth * 63), 0, 63).astype(np.int32)
    for b in range(64):                                   # far first, so nearer points overwrite
        ys, xs = np.nonzero(q == b)
        if ys.size == 0:
            continue
        nx, ny = xs + sx[ys, xs], ys + sy[ys, xs]
        ok = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
        out[ny[ok], nx[ok]] = frame[ys[ok], xs[ok]]
        filled[ny[ok], nx[ok]] = True
    holes = ~filled
    if fill and holes.any():
        out = cv2.inpaint(out, holes.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    return out, holes


def hole_stats(holes, margin=0):
    """Revealed area: holes at least 2x2 pixels. One-pixel cracks from rounding are not what the eye would see as a gap.
    margin ignores that many pixels at every border: the whole background sliding exposes a strip there (hidden by a slight zoom
    or a bezel), which is separate from the gaps objects open up inside the picture."""
    m = holes.astype(np.uint8)
    if margin:
        m = m.copy(); m[:margin] = 0; m[-margin:] = 0; m[:, :margin] = 0; m[:, -margin:] = 0
    rev = cv2.dilate(cv2.erode(m, np.ones((2, 2), np.uint8)), np.ones((2, 2), np.uint8)) & m
    return dict(frac=float(rev.mean()))


# ------------------------------------------------------------------------------------------------ motion + metrics
def flow_to_prev(cur, prev):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    return dis.calc(g(cur), g(prev), None)


def warp(img, flow):
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def find_cuts(frames, min_corr=0.5):
    """Indices t where frame t starts a new shot: correlation of tiny grey versions with frame t-1 falls below min_corr.
    Comparing a frame with the one before a cut is meaningless, so the temporal metrics skip these transitions."""
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for f in frames]
    cuts = set()
    for t in range(1, len(small)):
        a, b = small[t - 1], small[t]
        sa, sb = a.std(), b.std()
        if sa < 1e-6 and sb < 1e-6:
            continue
        if sa < 1e-6 or sb < 1e-6 or float(np.corrcoef(a, b)[0, 1]) < min_corr:
            cuts.add(t)
    return cuts


def depth_flicker(depths, flows, skip=frozenset(), frames=None, tol=0.05):
    """Mean |norm(d_t) - norm(d_{t-1}) carried along the video's own motion|. Steady depth on a moving scene scores near 0.
    skip lists transitions to leave out (cuts). With frames, only pixels where the flow explains the picture count (the carried
    previous frame is within tol of the current one), so whip pans and motion blur, where flow is wrong and depth really
    changes, are not reported as flicker."""
    v = []
    for t in range(1, len(depths)):
        if t in skip:
            continue
        diff = np.abs(norm_depth(depths[t]) - warp(norm_depth(depths[t - 1]), flows[t]))
        if frames is not None:
            carried = warp(frames[t - 1].astype(np.float32), flows[t])
            ok = np.abs(frames[t].astype(np.float32) - carried).mean(2) < tol * 255.0
            if ok.mean() < 0.02:
                continue
            diff = diff[ok]
        v.append(float(diff.mean()))
    return float(np.mean(v)) if v else 0.0


def scale_jitter(depths, skip=frozenset()):
    r = [max(np.percentile(d, 98) - np.percentile(d, 2), 1e-9) for d in depths]
    v = [abs(math.log(r[i] / r[i - 1])) for i in range(1, len(r)) if i not in skip]
    return float(np.mean(v)) if v else 0.0


def _temporal(frames, flows, skip=frozenset()):
    v = []
    for t in range(1, len(frames)):
        if t in skip:
            continue
        v.append(float(np.abs(frames[t].astype(np.float32) - warp(frames[t - 1].astype(np.float32), flows[t])).mean()) / 255.0)
    return float(np.mean(v)) if v else 0.0


def view_flicker_excess(frames, views, flows, skip=frozenset()):
    """Shimmer the parallax view adds: its warp-compensated frame difference minus the source video's own."""
    return _temporal(views, flows, skip) - _temporal(frames, flows, skip)


_CASCADE = {}


def detect_faces(frame):
    """Face boxes, or None when this OpenCV build has no cascade file (so "no faces" is never confused with "could not look")."""
    if "c" not in _CASCADE:
        try:
            c = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        except Exception:
            c = None
        _CASCADE["c"] = c if (c is not None and not c.empty()) else None
    c = _CASCADE["c"]
    if c is None:
        return None
    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return [tuple(int(v) for v in b) for b in c.detectMultiScale(g, 1.1, 5, minSize=(24, 24))]


def face_relief(depth, boxes):
    """Depth spread across the middle of each face (an ellipse over eyes, nose and mouth, so box corners and hair edges do not
    count), divided by the depth step between the face and the ring around its box. A face is a few centimetres deep and a
    wall behind it metres, so this should be small; large means the depth map is bulging or tearing the face.
    Dividing by the face-to-surroundings step, not the scene range, keeps close-ups comparable with wide shots."""
    H, W = depth.shape
    d = norm_depth(depth)
    yy, xx = np.mgrid[0:H, 0:W]
    out = []
    for (x, y, w, h) in boxes:
        cx, cy = x + w / 2.0, y + h / 2.0
        inner = ((xx - cx) / (0.3 * w)) ** 2 + ((yy - cy) / (0.35 * h)) ** 2 <= 1.0
        ring = np.zeros((H, W), bool)
        ring[max(0, int(cy - 0.8 * h)):min(H, int(cy + 0.8 * h)), max(0, int(cx - 0.8 * w)):min(W, int(cx + 0.8 * w))] = True
        ring[y:y + h, x:x + w] = False
        if inner.sum() < 9 or ring.sum() < 9:
            continue
        step = abs(float(np.median(d[inner])) - float(np.median(d[ring])))
        out.append(float(np.percentile(d[inner], 95) - np.percentile(d[inner], 5)) / max(step, 0.05))
    return float(np.mean(out)) if out else float("nan")


# ------------------------------------------------------------------------------------------------ the experiment
def analyse(frames, depth_fn, out_dir, eye=1.0, max_shift_px=12, screen_depth=0.5, save_depth=False):
    os.makedirs(out_dir, exist_ok=True)
    depths = [depth_fn(f) for f in frames]
    if save_depth:
        np.savez_compressed(os.path.join(out_dir, "depth.npz"), depth=np.stack(depths).astype(np.float16))
    cuts = find_cuts(frames)
    nd = [norm_depth(d) for d in depths]
    flows = [None] + [flow_to_prev(frames[t], frames[t - 1]) for t in range(1, len(frames))]
    left = [render_view(f, d, -eye, 0.0, max_shift_px, screen_depth) for f, d in zip(frames, nd)]
    right = [render_view(f, d, eye, 0.0, max_shift_px, screen_depth) for f, d in zip(frames, nd)]
    hole = float(np.mean([hole_stats(h, margin=max_shift_px)["frac"] for _, h in left + right]))
    fr, skipped = [], False
    for f, d in zip(frames, depths):
        b = detect_faces(f)
        if b is None:
            skipped = True; break
        if b:
            fr.append(face_relief(d, b))
    res = dict(depth_flicker=depth_flicker(depths, flows, cuts, frames), depth_flicker_unmasked=depth_flicker(depths, flows, cuts), scale_jitter=scale_jitter(depths, cuts),
               view_flicker_excess=view_flicker_excess(frames, [v for v, _ in right], flows, cuts), hole_frac=hole,
               face_relief=float(np.nanmean(fr)) if fr and not np.all(np.isnan(fr)) else None, faces_seen=len(fr), cuts=sorted(cuts),
               face_check="skipped: no face cascade file in this OpenCV build" if skipped else "ok", frames=len(frames),
               eye=eye, max_shift_px=max_shift_px)
    idx = sorted({0, len(frames) // 2, len(frames) - 1})
    for k, i in enumerate(idx):
        dmap = cv2.applyColorMap((nd[i] * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        dmap = cv2.cvtColor(dmap, cv2.COLOR_BGR2RGB)
        holes = np.repeat((left[i][1] | right[i][1])[..., None] * 255, 3, 2).astype(np.uint8)
        sheet = np.concatenate([frames[i], dmap, left[i][0], right[i][0], holes], 1)
        cv2.imwrite(os.path.join(out_dir, f"sheet_{k:03d}.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=48)
    ap.add_argument("--depth", choices=["da2s", "local", "fake"], default="da2s")
    ap.add_argument("--weights", help="with --depth local: the depth_anything_v2_vits state_dict file")
    ap.add_argument("--repo", help="with --depth local: a clone of Depth-Anything-V2")
    ap.add_argument("--eye", type=float, default=1.0, help="head offset in units where 1 = about 3 cm")
    ap.add_argument("--shift", type=int, default=12, help="pixels a full-depth point moves at eye offset 1")
    ap.add_argument("--out", default="parallax_out")
    ap.add_argument("--save-depth", action="store_true", help="also write depth.npz (float16) so the maps can be analysed elsewhere")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video); cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    frames = []
    while len(frames) < a.count:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if len(frames) < 3:
        raise SystemExit(f"read {len(frames)} frames from {a.video} starting at {a.start}; pick an earlier --start")
    fn = {"da2s": lambda: da2s_depth, "fake": lambda: fake_depth, "local": lambda: local_depth_fn(a.weights, a.repo)}[a.depth]()
    res = analyse(frames, fn, a.out, a.eye, a.shift, save_depth=a.save_depth)
    print(json.dumps(res, indent=1))
    print(f"sheets and result.json are in {a.out}. Look at the sheets first: frame | depth | left view | right view | holes.")


if __name__ == "__main__":
    main()
