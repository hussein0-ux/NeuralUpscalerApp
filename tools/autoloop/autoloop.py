#!/usr/bin/env python3
"""Self-improving upscaler loop.

Every generation it:
  1. draws fresh training frames and FRESH held-out clips (so the search cannot memorise a fixed test),
  2. continues training the best pool members and trains new mutants (width, depth, loss weights, learning rate)
     under a hard compute budget for the phone's NPU,
  3. scores the champion and every challenger on the same clips against GROUND TRUTH (the original frames; the
     input is a degraded copy), with a quality formula that punishes blur, halos, flicker and over-sharpening,
  4. promotes a challenger only if it wins by a margin and does not regress flicker or halos (gate: `promote`),
  5. scores it on a fixed bench next to bicubic, Lanczos, an FSR 1 style upscaler and any external engine frames,
  6. writes state, history, scoreboard and an ONNX file, then starts the next generation.
It resumes from the state directory, runs until a STOP file appears (or --max-gens / --hours), and the champion
can never get worse on the clips of the same generation.

What it cannot do: run DLSS 5 or FSR 4. They need engine motion vectors, depth/jitter or carried engine state that a
video file does not have. The `--engine NAME=DIR` slot scores frames you produce with any other tool by the same formula.
"""
import argparse, dataclasses, json, math, os, random, shutil, sys, time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 2


# ============================================================================================ data
def synthetic_video(n, h, w, seed=0):
    """Moving fine texture with a parallax layer, sharp-edged objects and a grating: enough detail to tell upscalers apart."""
    rng = np.random.default_rng(seed)
    H, W = h + 64, w + 64
    base = np.zeros((H, W, 3), np.float32)
    for sig, wt in ((0.6, 0.5), (1.4, 0.35), (4.0, 0.6)):
        for c in range(3):
            base[..., c] += wt * cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), sig) / (1.0 / (2.0 * sig + 1.0))
    base = (base - base.min()) / (np.ptp(base) + 1e-6) * 200 + 25
    yy, xx = np.mgrid[0:H, 0:W]
    grating = (np.sin(xx * 0.9 + yy * 0.35) > 0).astype(np.float32) * 70
    vx, vy = rng.uniform(-2.2, 2.2), rng.uniform(-1.6, 1.6)
    objs = [(rng.uniform(10, w - 40), rng.uniform(10, h - 30), rng.uniform(16, 36), rng.uniform(12, 26),
             rng.uniform(-3, 3), rng.uniform(-2, 2), rng.integers(40, 230, 3)) for _ in range(3)]
    out = []
    for t in range(n):
        m = np.float32([[1, 0, -(32 + vx * t)], [0, 1, -(32 + vy * t)]])
        fr = cv2.warpAffine(base, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        g = cv2.warpAffine(grating, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        fr[h // 2:, : w // 3] += g[h // 2:, : w // 3, None]
        for (x, y, bw, bh, ox, oy, col) in objs:
            x0, y0 = int(x + ox * t) % (w - int(bw)), int(y + oy * t) % (h - int(bh))
            fr[y0:y0 + int(bh), x0:x0 + int(bw)] = col
        out.append(np.clip(fr, 0, 255).astype(np.uint8))
    return out


def degrade_lr(hr, jpeg=85):
    """Ground-truth degradation: area downscale by 2 then JPEG, deterministic."""
    h, w = hr.shape[0] // SCALE, hr.shape[1] // SCALE
    lr = cv2.resize(hr, (w, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(lr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def read_frames(path, start, count, max_h=0):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for _ in range(count):
        ok, bgr = cap.read()
        if not ok:
            break
        f = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if max_h and f.shape[0] > max_h:
            s = max_h / f.shape[0]
            f = cv2.resize(f, (int(f.shape[1] * s) // 2 * 2, max_h), interpolation=cv2.INTER_AREA)
        out.append(f[: f.shape[0] // 2 * 2, : f.shape[1] // 2 * 2])
    cap.release()
    return out


class Source:
    """Where frames come from. Several videos: the last one is held out. One video: its last 20% is held out
    (same scene, so for a trustworthy verdict give it more than one video)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.vids = []
        if not cfg.synthetic:
            for p in cfg.videos:
                cap = cv2.VideoCapture(p); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
                if n < cfg.eval_len + 2:
                    raise SystemExit(f"{p}: only {n} frames, need at least {cfg.eval_len + 2}")
                self.vids.append((p, n))
            if not self.vids:
                raise SystemExit("give --video PATH (repeat for more) or --synthetic")

    def _regions(self):
        if len(self.vids) >= 2:
            return self.vids[:-1], [(self.vids[-1][0], 0, self.vids[-1][1])], [(p, 0, n) for p, n in self.vids[:-1]]
        p, n = self.vids[0]
        cut = int(n * 0.8)
        return None, [(p, cut, n)], [(p, 0, cut)]

    def train_frames(self, rng, n):
        if self.cfg.synthetic:
            return synthetic_video(n, self.cfg.h, self.cfg.w, seed=rng.randrange(1 << 30))
        _, _, tr = self._regions()
        frames = []
        while len(frames) < n:
            p, a, b = rng.choice(tr)
            got = read_frames(p, rng.randrange(a, max(a + 1, b - 1)), 1, self.cfg.max_h)
            frames += got
        return frames

    def eval_clip(self, rng, length):
        if self.cfg.synthetic:
            return synthetic_video(length, self.cfg.h, self.cfg.w, seed=rng.randrange(1 << 30))
        _, ev, _ = self._regions()
        p, a, b = rng.choice(ev)
        return read_frames(p, rng.randrange(a, max(a + 1, b - length)), length, self.cfg.max_h)


def make_clip(name, hr):
    return dict(name=name, hr=hr, lr=[degrade_lr(f) for f in hr])


def make_pairs(frames, crop, n, rng, batch):
    lrs = [degrade_lr(f) for f in frames]
    crop = min(crop, min(min(l.shape[:2]) for l in lrs))      # small videos: never ask for a crop larger than the frame
    L, Hh = [], []
    for _ in range(n):
        best = None
        for _ in range(2):                       # prefer busy regions over flat ones
            i = rng.randrange(len(frames)); lr = lrs[i]
            y, x = rng.randrange(0, lr.shape[0] - crop + 1), rng.randrange(0, lr.shape[1] - crop + 1)
            hrc = frames[i][SCALE * y:SCALE * (y + crop), SCALE * x:SCALE * (x + crop)]
            s = float(hrc[..., 1].std())
            if best is None or s > best[0]:
                best = (s, lr[y:y + crop, x:x + crop], hrc)
        L.append(best[1]); Hh.append(best[2])
    return dict(lr=np.stack(L), hr=np.stack(Hh), batch=batch)


def load_engine(directory, clip, n):
    """Frames an external tool produced from the bench LR frames: <dir>/<clip>_<000>.png."""
    out = []
    for i in range(n):
        p = os.path.join(directory, f"{clip}_{i:03d}.png")
        im = cv2.imread(p)
        if im is None:
            raise SystemExit(f"missing engine frame {p}")
        out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return out


# ============================================================================================ reference upscalers
def up_nearest(lr):
    return cv2.resize(lr, (lr.shape[1] * SCALE, lr.shape[0] * SCALE), interpolation=cv2.INTER_NEAREST)


def up_bicubic(lr):
    return cv2.resize(lr, (lr.shape[1] * SCALE, lr.shape[0] * SCALE), interpolation=cv2.INTER_CUBIC)


def up_lanczos(lr):
    return cv2.resize(lr, (lr.shape[1] * SCALE, lr.shape[0] * SCALE), interpolation=cv2.INTER_LANCZOS4)


def up_fsr1(lr, sharpness_stops=0.2):
    """FSR 1 style: Lanczos upscale clamped to the range of the four nearest input pixels (what EASU does against ringing),
    then RCAS (AMD's published contrast adaptive sharpen formula). EASU's edge-direction kernel is NOT ported, so this is a
    stand-in for FSR 1, not bit-exact."""
    base = cv2.resize(lr, (lr.shape[1] * SCALE, lr.shape[0] * SCALE), interpolation=cv2.INTER_LANCZOS4).astype(np.float32) / 255.0
    f = lr.astype(np.float32) / 255.0
    k = np.ones((2, 2), np.uint8)
    lo = cv2.resize(cv2.erode(f, k, anchor=(0, 0)), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
    hi = cv2.resize(cv2.dilate(f, k, anchor=(0, 0)), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
    e = np.clip(base, np.minimum(lo, hi), np.maximum(lo, hi))
    p = np.pad(e, ((1, 1), (1, 1), (0, 0)), mode="edge")
    b, d, fm, h = p[:-2, 1:-1], p[1:-1, :-2], p[1:-1, 2:], p[2:, 1:-1]
    mn = np.minimum(np.minimum(b, d), np.minimum(fm, h)); mx = np.maximum(np.maximum(b, d), np.maximum(fm, h))
    eps = 1e-5
    hit_min = mn / (4.0 * mx + eps)
    hit_max = (1.0 - mx) / (4.0 * mn - 4.0 - eps)
    lobe = np.maximum(-hit_min, hit_max)
    lobe = np.maximum(-(0.25 - 1.0 / 16.0), np.minimum(lobe, 0.0)) * (2.0 ** -sharpness_stops)
    out = (lobe * (b + d + fm + h) + e) / (4.0 * lobe + 1.0)
    return (np.clip(out, 0, 1) * 255.0 + 0.5).astype(np.uint8)


# ============================================================================================ quality (the feedback signal)
def _y(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def _grad(g):
    return np.sqrt(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2)


def sharpness(outs):
    return float(np.mean([_grad(_y(o)).mean() for o in outs]))


def quality(outs, hrs):
    """Score a picture sequence against ground truth, 0..1, higher is better.
    Q = .25 SSIM + .25 gradient similarity + .15 crispness match + .15 temporal steadiness + .10 PSNR/50 + .10 halo-free
    Crispness is the DETAIL GAIN: how much of the truth's fine-detail band the output reproduces (regression of its high-pass onto the truth's, 1 = right amount; too soft and too sharp both lose, and blocky or invented energy that does not match the truth does not count); halo counts pixels that
    leave the truth's local range; temporal error compares frame-to-frame change with the truth's own change."""
    from skimage.metrics import structural_similarity
    ss, gm, ps, ha, gain = [], [], [], [], []
    k = np.ones((5, 5), np.uint8)
    hf = lambda g: g - cv2.GaussianBlur(g, (0, 0), 1.0)
    for o, t in zip(outs, hrs):
        go, gt = _y(o), _y(t)
        ss.append(structural_similarity((go * 255).astype(np.uint8), (gt * 255).astype(np.uint8), data_range=255))
        a, b = _grad(go), _grad(gt)
        gm.append(float(np.mean((2 * a * b + 0.002) / (a * a + b * b + 0.002))))
        mse = float(np.mean((o.astype(np.float32) - t.astype(np.float32)) ** 2))
        ps.append(10 * math.log10(255.0 ** 2 / max(mse, 1e-9)))
        ho, ht = hf(go), hf(gt)
        gain.append(float((ho * ht).sum() / max(float((ht * ht).sum()), 1e-9)))
        lo, hi = cv2.erode(gt, k) - 0.04, cv2.dilate(gt, k) + 0.04
        ha.append(float(((go < lo) | (go > hi)).mean()))
    so, st = sharpness(outs), sharpness(hrs)
    crisp = max(0.0, 1.0 - abs(float(np.mean(gain)) - 1.0))
    te = [float(np.abs((_y(outs[i]) - _y(outs[i - 1])) - (_y(hrs[i]) - _y(hrs[i - 1]))).mean()) for i in range(1, len(outs))]
    terr = float(np.mean(te)) if te else 0.0
    tq = math.exp(-terr * 40.0)
    halo = float(np.mean(ha))
    ssim, gms, psnr = float(np.mean(ss)), float(np.mean(gm)), float(np.mean(ps))
    q = 0.25 * ssim + 0.25 * gms + 0.15 * crisp + 0.15 * tq + 0.10 * min(1.0, psnr / 50.0) + 0.10 * (1.0 - min(1.0, halo * 10.0))
    return dict(Q=float(q), ssim=ssim, gms=gms, crisp=float(crisp), temporal_err=terr, psnr=psnr, halo=halo, sharp=so)


# ============================================================================================ search space, model, cost
BOUNDS = dict(feat=(8, 96), convs=(2, 16), w_pyr=(0.2, 2.0), w_grad=(0.0, 1.5), w_fft=(0.0, 0.5), lr=(5e-5, 1e-3))


@dataclass(frozen=True)
class Genome:
    feat: int = 32
    convs: int = 6
    w_pyr: float = 1.0
    w_grad: float = 0.5
    w_fft: float = 0.1
    lr: float = 2e-4


def mutate(g, rng, strength=1.0):
    d = dataclasses.asdict(g)
    for name in rng.sample(list(BOUNDS), k=rng.choice((1, 2))):
        lo, hi = BOUNDS[name]
        if name == "feat":
            d[name] = int(d[name] + 4 * rng.choice((-2, -1, 1, 2)) * max(1, round(strength)))
        elif name == "convs":
            d[name] = int(d[name] + rng.choice((-2, -1, 1, 2)) * max(1, round(strength)))
        elif name in ("w_grad", "w_fft"):
            d[name] = d[name] * math.exp(rng.gauss(0, 0.4 * strength)) + rng.uniform(0, 0.05 * strength)
        else:
            d[name] = d[name] * math.exp(rng.gauss(0, 0.4 * strength))
        d[name] = min(hi, max(lo, d[name]))
    d["feat"] = int(min(BOUNDS["feat"][1], max(BOUNDS["feat"][0], round(d["feat"] / 4) * 4)))
    d["convs"] = int(d["convs"])
    return Genome(**d)


def gmac(g, w, h):
    per_px = 3 * g.feat * 9 + g.convs * g.feat * g.feat * 9 + g.feat * 3 * SCALE * SCALE * 9
    return per_px * w * h / 1e9


class Net(nn.Module):
    """Plain 3x3 convs and PReLU, one pixel shuffle, bicubic residual: the layout the NPU runs well. The last conv starts at
    zero, so a fresh net equals bicubic and training can only add detail to it."""

    def __init__(self, g):
        super().__init__()
        L = [nn.Conv2d(3, g.feat, 3, 1, 1), nn.PReLU(g.feat)]
        for _ in range(g.convs):
            L += [nn.Conv2d(g.feat, g.feat, 3, 1, 1), nn.PReLU(g.feat)]
        last = nn.Conv2d(g.feat, 3 * SCALE * SCALE, 3, 1, 1)
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        L.append(last)
        self.body = nn.Sequential(*L)
        self.up = nn.PixelShuffle(SCALE)

    def forward(self, x):
        return self.up(self.body(x)) + F.interpolate(x, scale_factor=SCALE, mode="bicubic", align_corners=False)


def loss_fn(p, y, g):
    pyr = sum(F.l1_loss(F.avg_pool2d(p, s) if s > 1 else p, F.avg_pool2d(y, s) if s > 1 else y) for s in (1, 2, 4)) / 3.0
    dx = lambda a: a[..., :, 1:] - a[..., :, :-1]
    dy = lambda a: a[..., 1:, :] - a[..., :-1, :]
    grad = F.l1_loss(dx(p), dx(y)) + F.l1_loss(dy(p), dy(y))
    gp, gy = p.mean(1), y.mean(1)
    fft = F.l1_loss(torch.log1p(10 * torch.fft.rfft2(gp).abs()), torch.log1p(10 * torch.fft.rfft2(gy).abs()))
    return g.w_pyr * pyr + g.w_grad * grad + g.w_fft * fft


def _t(a, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev).permute(0, 3, 1, 2).float() / 255.0


def train(model, genome, pairs, iters, dev, seed, init=None):
    if init is not None:
        model.load_state_dict(init)
    model.to(dev).train()
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=genome.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, iters), eta_min=genome.lr * 0.02)
    n = len(pairs["lr"])
    for _ in range(iters):
        idx = rng.integers(0, n, pairs["batch"])
        x, y = _t(pairs["lr"][idx], dev), _t(pairs["hr"][idx], dev)
        if rng.random() < 0.5: x, y = x.flip(3), y.flip(3)
        if rng.random() < 0.5: x, y = x.flip(2), y.flip(2)
        loss = loss_fn(model(x), y, genome)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    model.eval()
    return model


@torch.no_grad()
def upscale_all(model, lrs, dev):
    model.to(dev).eval()
    return [(model(_t(f[None], dev)).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8) for f in lrs]


def evaluate_model(model, clips, dev):
    rows = [quality(upscale_all(model, c["lr"], dev), c["hr"]) for c in clips]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def evaluate_fn(fn, clips):
    rows = [quality([fn(f) for f in c["lr"]], c["hr"]) for c in clips]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


# ============================================================================================ promotion gate
def promote(champ, cand, budget, eps=0.003, flicker_tol=1.10, halo_tol=1.5):
    """A challenger takes over only if it is finite, inside the compute budget, better by a margin that exceeds noise, and
    not worse on flicker or halos. A higher score bought with shimmer or ringing is refused."""
    if not all(math.isfinite(cand[k]) for k in ("Q", "temporal_err", "halo")):
        return False
    if cand["gmac"] > budget:
        return False
    if cand["Q"] - champ["Q"] < eps:
        return False
    if cand["temporal_err"] > champ["temporal_err"] * flicker_tol + 1e-4:
        return False
    if cand["halo"] > champ["halo"] * halo_tol + 0.005:
        return False
    return True


# ============================================================================================ the loop
@dataclass
class Config:
    state: str = "autoloop_state"
    videos: list = field(default_factory=list)
    synthetic: bool = False
    engines: dict = field(default_factory=dict)
    budget_gmac: float = 300.0
    cost_w: int = 960
    cost_h: int = 540
    iters: int = 1500
    crop: int = 64
    batch: int = 16
    pairs: int = 1500
    train_frames: int = 24
    mutants: int = 4
    keep: int = 3
    seed: int = 0
    eval_clips: int = 3
    eval_len: int = 8
    max_h: int = 0
    dev: str = "auto"
    w: int = 128
    h: int = 96
    max_gens: int = 0       # total generations to reach, 0 = until STOP
    hours: float = 0.0


def _atomic_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def _load_state(d):
    p = os.path.join(d, "state.json")
    if os.path.exists(p):
        return json.load(open(p))
    return dict(gen=0, champion=None, pool=[], next_id=0, stall=0)


def _model(genome_dict, ckpt, dev):
    m = Net(Genome(**genome_dict))
    if ckpt and os.path.exists(ckpt):
        m.load_state_dict(torch.load(ckpt, map_location=dev))
    return m.to(dev).eval()


def _bench(cfg, src, champion_model, dev):
    clips = [make_clip(f"clip{i}", src.eval_clip(random.Random(cfg.seed * 7919 + i), cfg.eval_len)) for i in range(cfg.eval_clips)]
    rows = {"nearest": evaluate_fn(up_nearest, clips), "bicubic": evaluate_fn(up_bicubic, clips),
            "lanczos": evaluate_fn(up_lanczos, clips), "fsr1_style": evaluate_fn(up_fsr1, clips)}
    for name, d in cfg.engines.items():
        per = [quality(load_engine(d, c["name"], len(c["hr"])), c["hr"]) for c in clips]
        rows[name] = {k: float(np.mean([r[k] for r in per])) for k in per[0]}
    if champion_model is not None:
        rows["CHAMPION"] = evaluate_model(champion_model, clips, dev)
    return rows


def _scoreboard(cfg, st, bench, hist_tail):
    L = ["# Upscaler loop scoreboard", "",
         f"generation {st['gen']}, stalled for {st.get('stall', 0)} generation(s). Quality Q is 0..1 against ground truth, higher is better.", "",
         "| engine | Q | SSIM | grad-sim | crisp | temporal err | PSNR | halo |", "|---|---|---|---|---|---|---|---|"]
    for n, r in sorted(bench.items(), key=lambda kv: -kv[1]["Q"]):
        L.append(f"| {n} | {r['Q']:.4f} | {r['ssim']:.4f} | {r['gms']:.4f} | {r['crisp']:.3f} | {r['temporal_err']:.5f} | {r['psnr']:.2f} | {r['halo']:.4f} |")
    c = st["champion"]
    if c:
        g = c["genome"]
        L += ["", f"champion {c['id']}: feat {g['feat']}, convs {g['convs']}, {c['gmac']:.1f} GMAC at {cfg.cost_w}x{cfg.cost_h} "
                  f"({100 * c['gmac'] / cfg.budget_gmac:.0f}% of the {cfg.budget_gmac:.0f} GMAC budget), {c['iters_total']} training iterations."]
        if "CHAMPION" in bench and bench["CHAMPION"]["Q"] < bench["bicubic"]["Q"]:
            L.append("**The champion is still below bicubic on the bench: it needs more iterations or data before it is worth shipping.**")
    if st.get("stall", 0) >= 6:
        L.append("**Plateau: six generations without a promotion. Add more videos, raise --iters, or raise the budget.**")
    L += ["", "Reference notes: `fsr1_style` is Lanczos + EASU-style clamp + RCAS, not bit-exact FSR 1. DLSS 5 and FSR 4 need engine motion vectors, depth/jitter or carried state, so they are scored only from frames you supply with `--engine NAME=DIR`.",
          "", "## recent generations", "", "| gen | champion before | champion after | promoted | best challenger |", "|---|---|---|---|---|"]
    for h in hist_tail:
        bc = max(h["candidates"], key=lambda r: r["Q"]) if h["candidates"] else None
        L.append(f"| {h['gen']} | {h['champion_q_before'] if h['champion_q_before'] is None else round(h['champion_q_before'], 4)} | {h['champion_q']:.4f} | {h['promoted']} | {bc['id'] + ' ' + format(bc['Q'], '.4f') if bc else '-'} |")
    return "\n".join(L) + "\n"


def _export_onnx(model, path, cfg):
    try:
        m = model.cpu().eval()
        torch.onnx.export(m, torch.zeros(1, 3, cfg.cost_h, cfg.cost_w), path, input_names=["image"], output_names=["output"], opset_version=17, dynamo=False)
    except Exception as e:      # export is a convenience; the loop must not die on it
        print("onnx export skipped:", e)


def run_generation(cfg, st, src, trainer, dev):
    gen = st["gen"] + 1
    rng = random.Random(cfg.seed * 100003 + gen)
    torch.manual_seed(cfg.seed * 100003 + gen)
    os.makedirs(os.path.join(cfg.state, "ckpt"), exist_ok=True)
    strength = min(3.0, 1.0 + 0.5 * st.get("stall", 0))
    clips = [make_clip(f"g{gen}c{i}", src.eval_clip(rng, cfg.eval_len)) for i in range(cfg.eval_clips)]
    pairs = make_pairs(src.train_frames(rng, cfg.train_frames), cfg.crop, cfg.pairs, rng, cfg.batch)
    ck = lambda i: os.path.join(cfg.state, "ckpt", f"{i}.pt")

    champ, pool = st["champion"], st["pool"]
    champ_row = None
    if champ:
        champ_row = dict(evaluate_model(_model(champ["genome"], champ["ckpt"], dev), clips, dev), gmac=champ["gmac"])
    # candidates: (genome dict, parent ckpt or None, total iters so far)
    plans = [(m["genome"], m["ckpt"], m["iters_total"]) for m in pool]
    parents = [c["genome"] for c in pool] + ([champ["genome"]] if champ else [])
    if not parents:
        plans.append((dataclasses.asdict(Genome()), None, 0)); parents = [dataclasses.asdict(Genome())]
    for _ in range(cfg.mutants):
        for _try in range(20):
            g = mutate(Genome(**rng.choice(parents)), rng, strength)
            if gmac(g, cfg.cost_w, cfg.cost_h) <= cfg.budget_gmac:
                plans.append((dataclasses.asdict(g), None, 0)); break

    cands = []
    for gd, parent_ck, done in plans:
        cid = f"g{gen}_{st['next_id']}"; st["next_id"] += 1
        g = Genome(**gd)
        init = torch.load(parent_ck, map_location="cpu") if parent_ck and os.path.exists(parent_ck) else None
        model = trainer(Net(g), g, pairs, cfg.iters, dev, rng.randrange(1 << 30), init=init)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ck(cid))
        row = dict(evaluate_model(model, clips, dev), gmac=gmac(g, cfg.cost_w, cfg.cost_h))
        cands.append(dict(id=cid, genome=gd, ckpt=ck(cid), iters_total=done + cfg.iters, Q=row["Q"], row=row))
        print(f"gen {gen} {cid}: feat {g.feat} convs {g.convs} Q {row['Q']:.4f}  {row['gmac']:.1f} GMAC", flush=True)

    promoted = None
    if champ is None:                                   # first generation: seat the best feasible net
        ok = [c for c in cands if math.isfinite(c["Q"]) and c["row"]["gmac"] <= cfg.budget_gmac]
        if ok:
            promoted = max(ok, key=lambda c: c["Q"])
    else:
        for c in sorted(cands, key=lambda c: -c["Q"] if math.isfinite(c["Q"]) else 9):
            if promote(champ_row, c["row"], cfg.budget_gmac):
                promoted = c; break
    q_before = champ_row["Q"] if champ_row else None
    if promoted:
        st["champion"] = dict(id=promoted["id"], genome=promoted["genome"], ckpt=os.path.join(cfg.state, "champion.pt"),
                              gmac=promoted["row"]["gmac"], iters_total=promoted["iters_total"], q=promoted["Q"])
        shutil.copyfile(promoted["ckpt"], st["champion"]["ckpt"])
        _export_onnx(_model(promoted["genome"], st["champion"]["ckpt"], "cpu"), os.path.join(cfg.state, "champion.onnx"), cfg)
        st["stall"] = 0 if (champ is None or promoted["Q"] - champ_row["Q"] > 0) else st.get("stall", 0) + 1
    else:
        st["stall"] = st.get("stall", 0) + 1
    champ_q = st["champion"]["q"] if promoted else (champ_row["Q"] if champ_row else float("nan"))

    # next pool: the best of everything seen this generation (old members were continued, so their children are in cands)
    keep = sorted([c for c in cands if math.isfinite(c["Q"])], key=lambda c: -c["Q"])[: cfg.keep]
    st["pool"] = [dict(id=c["id"], genome=c["genome"], ckpt=c["ckpt"], iters_total=c["iters_total"], q=c["Q"]) for c in keep]
    live = {os.path.abspath(m["ckpt"]) for m in st["pool"]}
    for f in os.listdir(os.path.join(cfg.state, "ckpt")):
        if os.path.abspath(os.path.join(cfg.state, "ckpt", f)) not in live:
            os.remove(os.path.join(cfg.state, "ckpt", f))

    st["gen"] = gen
    hist = dict(gen=gen, time=time.time(), champion_q_before=q_before, champion_q=champ_q,
                promoted=promoted["id"] if promoted else None, strength=strength,
                candidates=[dict(id=c["id"], genome=c["genome"], Q=c["Q"], gmac=c["row"]["gmac"], temporal_err=c["row"]["temporal_err"],
                                 halo=c["row"]["halo"]) for c in cands])
    with open(os.path.join(cfg.state, "history.jsonl"), "a") as f:
        f.write(json.dumps(hist) + "\n")
    _atomic_json(os.path.join(cfg.state, "state.json"), st)
    cm = _model(st["champion"]["genome"], st["champion"]["ckpt"], dev) if st["champion"] else None
    bench = _bench(cfg, src, cm, dev)
    tail = [json.loads(l) for l in open(os.path.join(cfg.state, "history.jsonl"))][-12:]
    open(os.path.join(cfg.state, "scoreboard.md"), "w").write(_scoreboard(cfg, st, bench, tail))
    print(f"== generation {gen}: champion Q {champ_q:.4f}  promoted {hist['promoted']}  stall {st['stall']}", flush=True)


def run(cfg, trainer=train):
    os.makedirs(cfg.state, exist_ok=True)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if cfg.dev == "auto" else cfg.dev
    src = Source(cfg)
    st = _load_state(cfg.state)
    t0 = time.time()
    while True:
        if os.path.exists(os.path.join(cfg.state, "STOP")):
            print("STOP file found, ending."); break
        if cfg.max_gens and st["gen"] >= cfg.max_gens:
            break
        if cfg.hours and time.time() - t0 > cfg.hours * 3600:
            print("time limit reached."); break
        run_generation(cfg, st, src, trainer, dev)
    return st


def dump_bench(cfg, out):
    os.makedirs(out, exist_ok=True)
    src = Source(cfg)
    for i in range(cfg.eval_clips):
        c = make_clip(f"clip{i}", src.eval_clip(random.Random(cfg.seed * 7919 + i), cfg.eval_len))
        for j, (lr, hr) in enumerate(zip(c["lr"], c["hr"])):
            cv2.imwrite(os.path.join(out, f"{c['name']}_{j:03d}_lr.png"), cv2.cvtColor(lr, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(out, f"{c['name']}_{j:03d}_truth.png"), cv2.cvtColor(hr, cv2.COLOR_RGB2BGR))
    print(f"wrote {cfg.eval_clips} clips of {cfg.eval_len} frames to {out}. Upscale each *_lr.png 2x with your engine and save as <clip>_<000>.png in a folder, then pass --engine NAME=THAT_FOLDER")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "dump-bench", "status"):
        p = sub.add_parser(name)
        p.add_argument("--state", default="autoloop_state")
        p.add_argument("--video", action="append", default=[])
        p.add_argument("--synthetic", action="store_true")
        p.add_argument("--engine", action="append", default=[], help="NAME=DIR of frames upscaled by another tool")
        p.add_argument("--budget-gmac", type=float, default=300.0)
        p.add_argument("--iters", type=int, default=1500)
        p.add_argument("--max-gens", type=int, default=0)
        p.add_argument("--hours", type=float, default=0.0)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--mutants", type=int, default=4)
        p.add_argument("--keep", type=int, default=3)
        p.add_argument("--eval-clips", type=int, default=3)
        p.add_argument("--eval-len", type=int, default=8)
        p.add_argument("--max-h", type=int, default=0)
        p.add_argument("--dev", default="auto")
        p.add_argument("--out", default="bench_frames")
    a = ap.parse_args(argv)
    cfg = Config(state=a.state, videos=a.video, synthetic=a.synthetic, engines=dict(e.split("=", 1) for e in a.engine),
                 budget_gmac=a.budget_gmac, iters=a.iters, max_gens=a.max_gens, hours=a.hours, seed=a.seed, mutants=a.mutants,
                 keep=a.keep, eval_clips=a.eval_clips, eval_len=a.eval_len, max_h=a.max_h, dev=a.dev)
    if a.cmd == "status":
        print(open(os.path.join(cfg.state, "scoreboard.md")).read()); return
    if a.cmd == "dump-bench":
        dump_bench(cfg, a.out); return
    run(cfg)


if __name__ == "__main__":
    main()
