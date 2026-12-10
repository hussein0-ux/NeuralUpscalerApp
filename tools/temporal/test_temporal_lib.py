import numpy as np, torch, cv2, temporal_lib as T

def textured(h, w, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 8 + 2, w // 8 + 2, 3)).astype(np.uint8)
    img = cv2.resize(base, (w + 16, h + 16), interpolation=cv2.INTER_CUBIC)
    return img

def shifted(img, dx, dy, h, w):
    return img[dy:dy + h, dx:dx + w].copy()

def test_flow_warp_recovers_a_shift():
    big = textured(200, 260); h, w = 160, 224
    prev = shifted(big, 0, 0, h, w); cur = shifted(big, 4, 2, h, w)     # content moved by (-4,-2) in the frame
    fl = T.flow_to_prev(cur, prev)
    assert abs(np.median(fl[40:-40, 40:-40, 0]) - 4) < 0.7 and abs(np.median(fl[40:-40, 40:-40, 1]) - 2) < 0.7, np.median(fl[...,0])
    warped = T.warp(prev, fl)
    err = np.abs(warped.astype(float) - cur.astype(float))[20:-20, 20:-20].mean()
    assert err < 6, err
    assert T.confidence(prev, cur, fl)[40:-40, 40:-40].mean() > 0.6

def test_confidence_drops_where_the_carried_frame_is_wrong():
    big = textured(200, 260); h, w = 160, 224
    prev = shifted(big, 0, 0, h, w); cur = prev.copy(); cur[50:100, 50:100] = 255 - cur[50:100, 50:100]    # new content appears
    c = T.confidence(prev, cur, np.zeros((h, w, 2), np.float32))
    assert c[60:90, 60:90].mean() < 0.15 and c[:30, :30].mean() > 0.9

def test_warp_hr_uses_scaled_flow():
    big = textured(200, 260); h, w = 100, 140
    prev_hr = cv2.resize(shifted(big, 0, 0, h, w), (w * 2, h * 2)); fl = np.zeros((h, w, 2), np.float32); fl[..., 0] = 3
    out = T.warp_hr(prev_hr, fl)
    assert np.allclose(out[:, :-8], prev_hr[:, 6:-2], atol=1)      # 3 px at input size = 6 px at output size

def test_shapes_and_state_packing():
    for temporal in (False, True):
        m = T.Student(8, 2, 2, temporal)
        x = torch.rand(2, 3, 24, 32); prev = torch.rand(2, 3, 48, 64); conf = torch.rand(2, 1, 24, 32)
        st = T.pack_state(prev, conf); assert st.shape == (2, 13, 24, 32)
        y = m(x, st) if temporal else m(x); assert y.shape == (2, 3, 48, 64)

def test_training_reduces_loss_and_the_temporal_net_can_use_the_carried_frame():
    # target = the carried frame itself (a "perfect memory" task): only the temporal model can solve it
    torch.manual_seed(0); np.random.seed(0)
    n = 64
    y = np.stack([cv2.resize((np.random.rand(6, 6, 3) * 255).astype(np.uint8), (32, 32), interpolation=cv2.INTER_CUBIC) for _ in range(n)])   # smooth, so it is learnable
    x = np.zeros((n, 16, 16, 3), np.uint8)
    data = dict(x=x, prev=y.copy(), conf=np.ones((n, 16, 16, 1), np.float32), y=y)
    res = {}
    for temporal in (False, True):
        m = T.Student(16, 3, 2, temporal)
        T.train(m, data, 500, "cpu", None, batch=16, lr=3e-3, log_every=1000)
        with torch.no_grad():
            xb = T.tens(x[:16], "cpu"); pb = T.tens(y[:16], "cpu"); cb = T.tens(data["conf"][:16], "cpu")
            p = m(xb, T.pack_state(pb, cb)) if temporal else m(xb)
            res[temporal] = float(torch.nn.functional.l1_loss(p, T.tens(y[:16], "cpu")))
    assert res[True] < 0.5 * res[False], res

def test_run_sequence_and_metrics_on_a_moving_texture():
    big = textured(120, 300); frames = [shifted(big, 3 * i, 1 * i, 96, 160) for i in range(5)]
    teacher = [cv2.resize(f, (320, 192), interpolation=cv2.INTER_CUBIC) for f in frames]
    models = {"plain": T.Student(8, 2, 2, False).eval(), "temporal": T.Student(8, 2, 2, True).eval()}
    table, rows = T.evaluate(models, frames, teacher, "cpu")
    assert set(table) == {"bicubic", "teacher", "plain", "temporal"} and all(len(v) == 5 for v in rows.values())
    assert table["bicubic"]["psnr"] > 30 and table["teacher"]["flicker"] < 0.05, table

def test_export_onnx_two_inputs(tmp_path=None):
    import tempfile, os
    try:
        import onnx
    except ImportError:
        return
    m = T.Student(8, 2, 2, True)
    p = T.export_onnx(m, os.path.join(tempfile.mkdtemp(), "t.onnx"), 32, 48)
    g = onnx.load(p); assert [i.name for i in g.graph.input] == ["image", "state"]

if __name__ == "__main__":
    import sys
    fails = 0
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            try: v(); print("ok  ", k)
            except Exception as e: fails += 1; print("FAIL", k, repr(e)[:300])
    sys.exit(1 if fails else 0)
