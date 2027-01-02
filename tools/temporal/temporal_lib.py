"""Temporal student: a small 2x upscaler that also sees the previous output carried forward by optical flow.

This is the blueprint of DLSS-style neural rendering (current frame + motion vectors + carried state) at a size the phone's NPU can run.
Flow is estimated from the video itself with DIS, the same method the app already uses for frame interpolation.
"""
import glob, math, os, random, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ----------------------------------------------------------------------------------------------- motion
def flow_to_prev(cur, prev):
    """Backward flow for RGB uint8 frames: cur(x) ~ prev(x + flow[x]). Shape (H, W, 2), float32, in pixels."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    return dis.calc(g(cur), g(prev), None)


def warp(img, flow):
    """Resample [img] (H, W, C) so that out(x) = img(x + flow[x]). Flow must have the same H, W."""
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def warp_hr(prev_hr, flow_lr, scale=2):
    """Carry the previous high resolution output to the current frame using the low resolution flow."""
    h, w = prev_hr.shape[:2]
    f = cv2.resize(flow_lr, (w, h), interpolation=cv2.INTER_LINEAR) * scale
    return warp(prev_hr, f)


def confidence(prev_lr, cur_lr, flow):
    """1 where the carried-forward pixel agrees with the current frame, 0 where it does not (occlusions, bad flow)."""
    d = np.abs(warp(prev_lr.astype(np.float32), flow) - cur_lr.astype(np.float32)).mean(2) / 255.0
    c = np.exp(-d / 0.04)
    return cv2.blur(c, (3, 3)).astype(np.float32)


# ----------------------------------------------------------------------------------------------- model
STATE_CH = 13      # 12 = the previous output (3 channels at 2x) folded into 4x the channels at input size, 1 = confidence


def pack_state(prev_hr, conf):
    """prev_hr (B,3,2h,2w) in 0..1, conf (B,1,h,w) -> (B,13,h,w). Same size as the input, so the net stays fully convolutional."""
    return torch.cat([F.pixel_unshuffle(prev_hr, 2), conf], 1)


class Student(nn.Module):
    """Plain 3x3 convs and PReLU, one pixel shuffle, nearest-neighbour residual: the layout the NPU already runs well.
    temporal=True adds the 13 state channels at the input."""

    def __init__(self, feat=48, convs=12, upscale=2, temporal=True):
        super().__init__()
        self.upscale, self.temporal = upscale, temporal
        cin = 3 + (STATE_CH if temporal else 0)
        body = [nn.Conv2d(cin, feat, 3, 1, 1), nn.PReLU(num_parameters=feat)]
        for _ in range(convs):
            body += [nn.Conv2d(feat, feat, 3, 1, 1), nn.PReLU(num_parameters=feat)]
        body.append(nn.Conv2d(feat, 3 * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.up = nn.PixelShuffle(upscale)

    def forward(self, x, state=None):
        out = torch.cat([x, state], 1) if self.temporal else x
        for layer in self.body:
            out = layer(out)
        return self.up(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def gmacs(feat, convs, temporal=True, upscale=2, w=720, h=400):
    cin = 3 + (STATE_CH if temporal else 0)
    per_px = cin * feat * 9 + convs * feat * feat * 9 + feat * 3 * upscale * upscale * 9
    return per_px * w * h / 1e9


class ExportWrapper(nn.Module):
    """Two inputs for the phone: the frame and the 13 state channels (the app packs them, see pack_state)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, image, state):
        return self.m(image, state)


def export_onnx(model, path, h, w):
    model = model.eval().cpu()
    if model.temporal:
        wrapped = ExportWrapper(model)
        args = (torch.zeros(1, 3, h, w), torch.zeros(1, STATE_CH, h, w))
        names = ["image", "state"]
    else:
        wrapped, args, names = model, (torch.zeros(1, 3, h, w),), ["image"]
    torch.onnx.export(wrapped, args, path, input_names=names, output_names=["output"], opset_version=17, dynamo=False)
    return path


# ----------------------------------------------------------------------------------------------- data
def read(p):
    return np.array(Image.open(p).convert("RGB"))


def load_sequences(lr_dir, hr_dir, suffix="_out"):
    """{sequence name: [(lr_path, teacher_path), ...] in time order}. Files are named <seq>_<frame>.png."""
    seqs = {}
    for lp in sorted(glob.glob(os.path.join(lr_dir, "*.png"))):
        stem = os.path.splitext(os.path.basename(lp))[0]
        hp = os.path.join(hr_dir, stem + suffix + ".png")
        if os.path.exists(hp):
            seqs.setdefault(stem.rsplit("_", 1)[0], []).append((lp, hp))
    return seqs


def build_samples(seqs, crop=96, per_frame=10, seed=0):
    """Training crops: (lr_t, teacher_{t-1} carried to t, confidence, teacher_t). The carried frame comes from the teacher so
    it is clean; training degrades it on the fly to look like the student's own imperfect output."""
    rng = np.random.default_rng(seed)
    X, P, C, Y = [], [], [], []
    for frames in seqs.values():
        prev_lr = prev_hr = None
        for lp, hp in frames:
            lr, hr = read(lp), read(hp)
            if prev_lr is not None:
                fl = flow_to_prev(lr, prev_lr)
                carried = warp_hr(prev_hr, fl)
                conf = confidence(prev_lr, lr, fl)
                h, w = lr.shape[:2]
                for _ in range(per_frame):
                    best = None
                    for _ in range(2):          # prefer busy regions (faces, hair, edges) over flat walls
                        y = int(rng.integers(0, h - crop + 1)); x = int(rng.integers(0, w - crop + 1))
                        s = float(hr[2 * y:2 * (y + crop), 2 * x:2 * (x + crop), 1].astype(np.float32).std())
                        if best is None or s > best[0]:
                            best = (s, y, x)
                    _, y, x = best
                    X.append(lr[y:y + crop, x:x + crop]); Y.append(hr[2 * y:2 * (y + crop), 2 * x:2 * (x + crop)])
                    P.append(carried[2 * y:2 * (y + crop), 2 * x:2 * (x + crop)]); C.append(conf[y:y + crop, x:x + crop])
            prev_lr, prev_hr = lr, hr
    return dict(x=np.stack(X), prev=np.stack(P), conf=np.stack(C)[..., None], y=np.stack(Y))


def tens(a, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev).permute(0, 3, 1, 2).float() / (255.0 if a.dtype == np.uint8 else 1.0)


def degrade(prev):
    """Make the clean carried-forward teacher frame look like what the student will really carry: softer and slightly noisy."""
    b = prev.shape[0]
    r = torch.rand(b, 1, 1, 1, device=prev.device) * (torch.rand(b, 1, 1, 1, device=prev.device) < 0.7)
    soft = F.avg_pool2d(F.pad(prev, (1, 1, 1, 1), mode="replicate"), 3, 1)
    out = prev * (1 - r) + soft * r
    return out + torch.randn_like(out) * (torch.rand(b, 1, 1, 1, device=prev.device) * 0.02)


def grad_l1(p, y):
    dx = lambda a: a[..., :, 1:] - a[..., :, :-1]
    dy = lambda a: a[..., 1:, :] - a[..., :-1, :]
    return F.l1_loss(dx(p), dx(y)) + F.l1_loss(dy(p), dy(y))


def train(model, data, iters, dev, ckpt_path=None, batch=16, lr=2e-4, log_every=200, save_every=2000):
    """Resumable. Same loss and budget for both variants so the comparison is fair."""
    cuda = dev == "cuda"
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    start = 0
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); start = ck["it"]
        print("resuming at iteration", start)
    n = len(data["x"]); t0 = time.time(); run = 0.0
    model.train()
    for it in range(start, iters):
        idx = np.random.randint(0, n, batch)
        x, y = tens(data["x"][idx], dev), tens(data["y"][idx], dev)
        prev, conf = tens(data["prev"][idx], dev), tens(data["conf"][idx], dev)
        if random.random() < 0.5: x, y, prev, conf = x.flip(3), y.flip(3), prev.flip(3), conf.flip(3)
        if random.random() < 0.5: x, y, prev, conf = x.flip(2), y.flip(2), prev.flip(2), conf.flip(2)
        with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=torch.float16, enabled=cuda):
            p = model(x, pack_state(degrade(prev), conf)) if model.temporal else model(x)
            loss = F.l1_loss(p, y) + 0.5 * grad_l1(p, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        run = loss.item() if it == start else 0.98 * run + 0.02 * loss.item()
        if (it + 1) % log_every == 0:
            print(f"it {it + 1}/{iters}  loss {run:.4f}  {(time.time() - t0) / (it + 1 - start):.2f} s/it", flush=True)
        if ckpt_path and ((it + 1) % save_every == 0 or it + 1 == iters):
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "it": it + 1}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
    model.eval()
    return model


# ----------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def run_sequence(model, frames_lr, dev, flows=None, confs=None):
    """Recurrent playback, as the phone does it: each output is carried into the next frame. Returns uint8 HR frames."""
    outs, prev_hr = [], None
    for t, lr in enumerate(frames_lr):
        x = tens(lr[None], dev)
        if model.temporal:
            if t == 0:
                up = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)
                state = pack_state(up, torch.zeros_like(x[:, :1]))
            else:
                carried = warp_hr(prev_hr, flows[t])
                state = pack_state(tens(carried[None], dev), torch.from_numpy(confs[t])[None, None].to(dev))
            y = model(x, state)
        else:
            y = model(x)
        out = (y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        outs.append(out); prev_hr = out
    return outs


def sequence_motion(frames_lr):
    flows, confs = [None], [None]
    for t in range(1, len(frames_lr)):
        fl = flow_to_prev(frames_lr[t], frames_lr[t - 1])
        flows.append(fl); confs.append(confidence(frames_lr[t - 1], frames_lr[t], fl))
    return flows, confs


def flicker(outs, flows, confs, thr=0.8):
    """Mean |out_t - out_{t-1} carried along the flow| (0..1) where the flow is trustworthy. Lower = steadier picture."""
    vals = []
    for t in range(1, len(outs)):
        carried = warp_hr(outs[t - 1], flows[t]).astype(np.float32)
        d = np.abs(outs[t].astype(np.float32) - carried).mean(2) / 255.0
        m = cv2.resize(confs[t], (d.shape[1], d.shape[0])) > thr
        if m.any():
            vals.append(float(d[m].mean()))
    return float(np.mean(vals)) if vals else 0.0


def sharpness(outs):
    """Mean gradient magnitude (0..1): a blurry result scores lower than a crisp one."""
    s = []
    for o in outs:
        g = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        s.append(float(np.sqrt(gx * gx + gy * gy).mean()))
    return float(np.mean(s))


def psnr_u8(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 10 * math.log10(255.0 ** 2 / max(mse, 1e-9))


def evaluate(models, frames_lr, teacher_hr, dev):
    """Table of PSNR against the teacher, flicker and sharpness for bicubic, the teacher and every model, on one held-out sequence."""
    flows, confs = sequence_motion(frames_lr)
    rows = {}
    bic = [cv2.resize(f, (f.shape[1] * 2, f.shape[0] * 2), interpolation=cv2.INTER_CUBIC) for f in frames_lr]
    rows["bicubic"] = bic
    rows["teacher"] = teacher_hr
    for name, m in models.items():
        rows[name] = run_sequence(m, frames_lr, dev, flows, confs)
    table = {}
    for name, outs in rows.items():
        table[name] = dict(psnr=float(np.mean([psnr_u8(o, t) for o, t in zip(outs, teacher_hr)])),
                           flicker=flicker(outs, flows, confs), sharp=sharpness(outs))
    return table, rows
