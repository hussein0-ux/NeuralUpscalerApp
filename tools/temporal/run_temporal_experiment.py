#!/usr/bin/env python3
"""Run the temporal-student experiment (plain vs temporal upscaler) from the command line. One file, no notebook needed.

    python3 run_temporal_experiment.py --episode /path/episode.mp4 --work ./temporal_work

Steps (each one resumes where it stopped, so it is safe to run again after an interruption):
  1. install   teacher dependencies (Real-ESRGAN, basicsr patch), once
  2. frames    consecutive-frame clips cut from the episode with ffmpeg
  3. teacher   RealESRGAN_x4plus + face enhance on every frame (GPU, about 0.7 s per frame on a T4)
  4. train     two identical networks, plain and temporal, same data and steps
  5. evaluate  held-out clip played back recurrently: PSNR, flicker, sharpness, plus compare.png and result.json
  6. aihub     (optional, --aihub) real speed on a Galaxy S24 Ultra; the token is read from the QAI_HUB_API_TOKEN environment variable

Needs: Linux or Colab with an NVIDIA GPU, python 3.10+, ffmpeg, torch, opencv-python, pillow.
In Colab:  !python run_temporal_experiment.py --episode /content/drive/MyDrive/episode.mp4 --work /content/drive/MyDrive/temporal_work
"""
import argparse, glob, json, os, pathlib, shutil, subprocess, sys, tarfile, time, urllib.request

LIB = r'''"""Temporal student: a small 2x upscaler that also sees the previous output carried forward by optical flow.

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
'''


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def install_teacher_deps():
    """Same recipe as the restore and distill notebooks: basicsr 1.4.2 needs one fix to build on new Pythons."""
    try:
        import realesrgan  # noqa: F401
        if os.path.exists("Real-ESRGAN"):
            return
    except Exception:
        pass
    url = "https://files.pythonhosted.org/packages/86/41/00a6b000f222f0fa4c6d9e1d6dcc9811a374cabb8abb9d408b77de39648c/basicsr-1.4.2.tar.gz"
    urllib.request.urlretrieve(url, "basicsr.tgz")
    tarfile.open("basicsr.tgz").extractall(".")
    sp = pathlib.Path("basicsr-1.4.2/setup.py")
    old = """def get_version():
    with open(version_file, 'r') as f:
        exec(compile(f.read(), version_file, 'exec'))
    return locals()['__version__']
"""
    new = """def get_version():
    ns = {}
    with open(version_file, 'r') as f:
        exec(compile(f.read(), version_file, 'exec'), ns)
    return ns['__version__']
"""
    text = sp.read_text()
    if old in text:
        sp.write_text(text.replace(old, new))
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.check_call(pip + ["--no-deps", "--no-build-isolation", "./basicsr-1.4.2"])
    subprocess.check_call(pip + ["realesrgan", "gfpgan", "facexlib", "ffmpeg-python"])
    import basicsr
    dp = pathlib.Path(basicsr.__file__).parent / "data" / "degradations.py"
    dp.write_text(dp.read_text().replace("torchvision.transforms.functional_tensor", "torchvision.transforms.functional"))
    if not os.path.exists("Real-ESRGAN"):
        subprocess.check_call(["git", "clone", "-q", "https://github.com/xinntao/Real-ESRGAN.git"])
    say("teacher dependencies installed")


def probe(path):
    """(duration in seconds, frames per second) of the first video stream."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate:format=duration",
                        "-of", "json", path], capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    n, d = j["streams"][0]["r_frame_rate"].split("/")
    return float(j["format"]["duration"]), float(n) / float(d)


def plan_starts(starts, duration, clip_seconds, max_clips=6):
    """Clip start times that really fit in the video. ffmpeg exits happily and writes nothing when -ss is past the end, so asked-for
    starts that do not fit are dropped; if fewer than two remain the clips are spread evenly over the whole video instead."""
    fit = [s for s in starts if s + clip_seconds <= duration - 0.5]
    if len(fit) >= 2:
        return fit
    n = min(max_clips, int(duration // (clip_seconds + 1.0)))
    if n < 2:
        return []
    gap = (duration - clip_seconds - 1.0) / (n - 1)
    return [round(1.0 + i * gap, 2) for i in range(n)]


def extract_clips(episode, work, starts, frames):
    for k, s in enumerate(starts):
        if not glob.glob(f"{work}/lr/clip{k}_*.png"):
            subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(s), "-i", episode, "-frames:v", str(frames),
                                   "-start_number", "0", f"{work}/lr/clip{k}_%04d.png"])
        if not glob.glob(f"{work}/lr/clip{k}_*.png"):
            sys.exit(f"ffmpeg wrote no frames for the clip starting at {s} s. Is the file readable and long enough?")
    return sorted(glob.glob(f"{work}/lr/*.png"))


def teacher_real(lr_files, work):
    def out(p): return f"{work}/teacher/{os.path.splitext(os.path.basename(p))[0]}_out.png"
    todo = [p for p in lr_files if not os.path.exists(out(p))]
    say(f"teacher: {len(todo)} frames to do")
    install_teacher_deps()
    repo = os.path.abspath("Real-ESRGAN")
    t0 = time.time()
    for b in range(0, len(todo), 100):
        batch = os.path.abspath("batch_in")
        shutil.rmtree(batch, ignore_errors=True); os.makedirs(batch)
        for p in todo[b:b + 100]:
            shutil.copy(p, batch)
        subprocess.check_call([sys.executable, "inference_realesrgan.py", "-n", "RealESRGAN_x4plus", "-i", batch,
                               "-o", os.path.abspath(f"{work}/teacher"), "-s", "2", "--face_enhance"], cwd=repo)
        say(f"teacher {min(b + 100, len(todo))}/{len(todo)}  {(time.time() - t0) / 60:.1f} min")


def teacher_fake(lr_files, work):
    """TEST ONLY: a Lanczos upscale with sharpening, so the whole pipeline can be smoke-tested without a GPU. Not a real teacher."""
    import cv2
    for p in lr_files:
        o = f"{work}/teacher/{os.path.splitext(os.path.basename(p))[0]}_out.png"
        if os.path.exists(o):
            continue
        im = cv2.imread(p)
        up = cv2.resize(im, (im.shape[1] * 2, im.shape[0] * 2), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(o, cv2.addWeighted(up, 1.8, cv2.GaussianBlur(up, (0, 0), 1.2), -0.8, 0))


def aihub(models, work, feat, convs, w, h, T):
    import qai_hub as hub
    token = os.environ.get("QAI_HUB_API_TOKEN")
    if not token:
        say("aihub skipped: set QAI_HUB_API_TOKEN (app.aihub.qualcomm.com > Settings)"); return {}
    subprocess.check_call(["qai-hub", "configure", "--api_token", token])
    device = hub.Device("Samsung Galaxy S24 Ultra")
    speeds = {}
    for label, m in models.items():
        path = T.export_onnx(m, f"{work}/export/{label}_{feat}_{convs}.onnx", h=h, w=w)
        specs = {"image": ((1, 3, h, w), "float32")}
        if m.temporal:
            specs["state"] = ((1, T.STATE_CH, h, w), "float32")
        job = hub.submit_compile_job(model=path, device=device, input_specs=specs,
                                     options="--target_runtime tflite --quantize_full_type float16")
        job.wait()
        if not job.success:
            say(f"aihub {label}: compile failed: {job.failure_reason}"); continue
        prof = hub.submit_profile_job(model=job.get_target_model(), device=device); prof.wait()
        ms = prof.download_profile()["execution_summary"]["estimated_inference_time"] / 1000
        job.get_target_model().download(f"{work}/export/{label}_{feat}x{convs}_{w}x{h}.tflite")
        speeds[label] = ms
        say(f"aihub {label}: {ms:.1f} ms per {w}x{h} frame on the S24 Ultra")
    return speeds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True, help="video file of the show you watch")
    ap.add_argument("--work", default="temporal_work", help="folder for frames, teacher output, checkpoints and results")
    ap.add_argument("--starts", default="60,300,600,900,1200,1500", help="clip start times in seconds, comma separated; the last clip is held out for testing")
    ap.add_argument("--clip-frames", type=int, default=48, help="consecutive frames per clip")
    ap.add_argument("--feat", type=int, default=48)
    ap.add_argument("--convs", type=int, default=12)
    ap.add_argument("--iters", type=int, default=15000, help="training steps for each of the two networks")
    ap.add_argument("--teacher", choices=["real", "fake"], default="real", help="'fake' is a smoke test with no GPU: the numbers mean nothing")
    ap.add_argument("--aihub", action="store_true", help="also measure speed on a Galaxy S24 Ultra through AI Hub")
    args = ap.parse_args()

    work = os.path.abspath(args.work)
    for d in ("lr", "teacher", "ckpt", "export", "code"):
        os.makedirs(f"{work}/{d}", exist_ok=True)
    pathlib.Path(f"{work}/code/temporal_lib.py").write_text(LIB)
    sys.path.insert(0, f"{work}/code")
    import numpy as np, torch
    from PIL import Image
    import temporal_lib as T

    assert os.path.exists(args.episode), "episode not found: " + args.episode
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    say(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
    if dev == "cpu" and args.teacher == "real":
        sys.exit("No GPU found. The real teacher and the training need one (Colab: Runtime > Change runtime type > T4). "
                 "For a no-GPU smoke test add --teacher fake --iters 40 --feat 8 --convs 3.")

    duration, fps = probe(args.episode)
    clip_seconds = args.clip_frames / fps
    asked = [float(s) for s in args.starts.split(",")]
    starts = plan_starts(asked, duration, clip_seconds)
    if not starts:
        sys.exit(f"The video is {duration:.0f} s long, too short for two clips of {args.clip_frames} frames ({clip_seconds:.1f} s each). "
                 "Use a longer file or a smaller --clip-frames.")
    if starts != asked:
        say(f"video is {duration:.0f} s long; the asked-for starts {asked} do not fit, using {starts}")
    lr_files = extract_clips(args.episode, work, starts, args.clip_frames)
    W, H = Image.open(lr_files[0]).size
    say(f"{len(lr_files)} frames of {W}x{H}")
    say(f"student {args.feat}x{args.convs}: plain {T.gmacs(args.feat, args.convs, False, w=W, h=H):.0f} GMAC, "
        f"temporal {T.gmacs(args.feat, args.convs, True, w=W, h=H):.0f} GMAC per frame (phone budget about 350)")

    (teacher_real if args.teacher == "real" else teacher_fake)(lr_files, work)

    seqs = T.load_sequences(f"{work}/lr", f"{work}/teacher")
    names = sorted(seqs)
    assert len(names) >= 2, "need at least two clips (one to train on, one held out)"
    test_name, train_names = names[-1], names[:-1]
    say(f"training clips {train_names}, held-out clip {test_name}")
    crop = 96 if min(W, H) >= 200 else 64
    data = T.build_samples({k: seqs[k] for k in train_names}, crop=crop, per_frame=10)
    say(f"samples: {data['x'].shape}")

    models = {}
    for label, temporal in (("plain", False), ("temporal", True)):
        say(f"training {label}")
        m = T.Student(args.feat, args.convs, 2, temporal).to(dev)
        models[label] = T.train(m, data, args.iters, dev, f"{work}/ckpt/{label}_{args.feat}_{args.convs}.pt", batch=16,
                                log_every=max(1, min(200, args.iters // 5)), save_every=2000)

    test = seqs[test_name]
    lr_frames = [T.read(a) for a, _ in test]
    teacher_hr = [T.read(b) for _, b in test]
    table, rows = T.evaluate({k: v.eval() for k, v in models.items()}, lr_frames, teacher_hr, dev)
    print(f"\n{'':10s} {'PSNR':>7s} {'flicker':>9s} {'sharp':>7s}")
    for k, v in table.items():
        print(f"{k:10s} {v['psnr']:7.2f} {v['flicker']:9.4f} {v['sharp']:7.4f}")
    p, t_ = table["plain"], table["temporal"]
    summary = {"psnr_db": t_["psnr"] - p["psnr"], "flicker_pct": 100 * (t_["flicker"] / max(p["flicker"], 1e-9) - 1),
               "sharpness_pct": 100 * (t_["sharp"] / max(p["sharp"], 1e-9) - 1)}
    print("\ntemporal vs plain: PSNR %+.2f dB, flicker %+.0f%%, sharpness %+.0f%%" % (summary["psnr_db"], summary["flicker_pct"], summary["sharpness_pct"]))
    if args.teacher == "fake":
        print("(smoke test: the teacher is a plain sharpened upscale and training was tiny, these numbers mean nothing)")

    import cv2
    i = len(test) // 2
    h, w = rows["teacher"][i].shape[:2]
    s = min(320, h, w)
    y0, x0 = max(0, h // 4), max(0, w // 3)
    y0, x0 = min(y0, h - s), min(x0, w - s)
    names4 = ("bicubic", "plain", "temporal", "teacher")
    tiles = [cv2.resize(rows[k][i][y0:y0 + s, x0:x0 + s], (s, s), interpolation=cv2.INTER_NEAREST).copy() for k in names4]
    for tile, label in zip(tiles, names4):
        cv2.putText(tile, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    Image.fromarray(np.hstack(tiles)).save(f"{work}/compare.png")

    result = {"table": table, "temporal_vs_plain": summary, "size": f"{W}x{H}", "feat": args.feat, "convs": args.convs,
              "iters": args.iters, "teacher": args.teacher}
    if args.aihub:
        result["aihub_ms"] = aihub(models, work, args.feat, args.convs, W, H, T)
    json.dump(result, open(f"{work}/result.json", "w"), indent=2)
    say(f"done. Send me {work}/result.json and {work}/compare.png")


if __name__ == "__main__":
    main()
