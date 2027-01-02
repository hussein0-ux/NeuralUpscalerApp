"""Tests written before the implementation. Run: python -m pytest tools/autoloop -q"""
import json, os, sys, random
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import autoloop as A


@pytest.fixture(scope="module")
def clip():
    hr = A.synthetic_video(8, 96, 128, seed=1)
    lr = [A.degrade_lr(f) for f in hr]
    return hr, lr


def Q(outs, hr):
    return A.quality(outs, hr)


# ------------------------------------------------------------------ metrics must rank pictures the way eyes do
def test_identity_is_best_and_baselines_are_ordered(clip):
    hr, lr = clip
    q_id = Q(hr, hr)["Q"]
    q_lan = Q([A.up_lanczos(f) for f in lr], hr)["Q"]
    q_bic = Q([A.up_bicubic(f) for f in lr], hr)["Q"]
    q_nn = Q([A.up_nearest(f) for f in lr], hr)["Q"]
    assert q_id > 0.97
    assert q_id > q_lan > q_nn
    assert q_id > q_bic > q_nn


def test_blur_is_penalised(clip):
    import cv2
    hr, _ = clip
    blur = [cv2.GaussianBlur(f, (0, 0), 1.6) for f in hr]
    assert Q(blur, hr)["Q"] < Q(hr, hr)["Q"] - 0.05


def test_over_sharpening_is_penalised_not_rewarded(clip):
    """A loop that maximises sharpness alone would learn halos. Heavy unsharp must score below the clean picture."""
    import cv2
    hr, lr = clip
    base = [A.up_bicubic(f) for f in lr]
    heavy = [np.clip(2.5 * b.astype(np.float32) - 1.5 * cv2.GaussianBlur(b, (0, 0), 1.5).astype(np.float32), 0, 255).astype(np.uint8) for b in base]
    parts_b, parts_h = Q(base, hr), Q(heavy, hr)
    assert parts_h["halo"] > parts_b["halo"]
    assert parts_h["Q"] < parts_b["Q"] + 0.02 or parts_h["halo"] > 0.02


def test_flicker_is_penalised(clip):
    hr, _ = clip
    rng = np.random.default_rng(0)
    shimmer = [np.clip(f.astype(np.int16) + rng.integers(-9, 10, f.shape), 0, 255).astype(np.uint8) for f in hr]
    steady = [np.clip(f.astype(np.int16) + 4, 0, 255).astype(np.uint8) for f in hr]   # same size of error, but constant over time
    assert Q(shimmer, hr)["temporal_err"] > Q(steady, hr)["temporal_err"] * 3
    assert Q(shimmer, hr)["Q"] < Q(steady, hr)["Q"]


# ------------------------------------------------------------------ the FSR 1 style reference
def test_fsr1_style_is_deterministic_in_range_and_crisper_than_bicubic(clip):
    _, lr = clip
    a, b = A.up_fsr1(lr[0]), A.up_fsr1(lr[0])
    assert a.shape == (lr[0].shape[0] * 2, lr[0].shape[1] * 2, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert A.sharpness([a]) > A.sharpness([A.up_bicubic(lr[0])])


# ------------------------------------------------------------------ search space and cost model
def test_mutation_is_seeded_and_bounded():
    g = A.Genome()
    a = A.mutate(g, random.Random(5), 1.0)
    b = A.mutate(g, random.Random(5), 1.0)
    assert a == b
    for s in range(200):
        m = A.mutate(a, random.Random(s), 2.0)
        assert A.BOUNDS["feat"][0] <= m.feat <= A.BOUNDS["feat"][1]
        assert A.BOUNDS["convs"][0] <= m.convs <= A.BOUNDS["convs"][1]
        assert m.feat % 4 == 0


def test_gmac_matches_the_real_network():
    import torch
    g = A.Genome(feat=16, convs=3)
    net = A.Net(g)
    macs = 0
    for m in net.modules():
        if isinstance(m, torch.nn.Conv2d):
            macs += m.in_channels * m.out_channels * 9
    assert abs(A.gmac(g, 64, 48) - macs * 64 * 48 / 1e9) < 1e-9


# ------------------------------------------------------------------ promotion gate
def row(q=0.80, terr=0.010, halo=0.005, gm=100.0):
    return dict(Q=q, temporal_err=terr, halo=halo, gmac=gm)


def test_gate_accepts_a_clear_win():
    assert A.promote(row(0.80), row(0.82), budget=300)


def test_gate_rejects_tiny_gain_inside_noise():
    assert not A.promote(row(0.800), row(0.8005), budget=300)


def test_gate_rejects_flicker_regression_even_if_q_is_higher():
    assert not A.promote(row(0.80, terr=0.010), row(0.83, terr=0.013), budget=300)


def test_gate_rejects_halo_regression():
    assert not A.promote(row(0.80, halo=0.005), row(0.83, halo=0.05), budget=300)


def test_gate_rejects_over_budget_and_non_finite():
    assert not A.promote(row(0.80), row(0.90, gm=400.0), budget=300)
    assert not A.promote(row(0.80), row(float("nan")), budget=300)


# ------------------------------------------------------------------ the loop itself
def cfg(tmp_path, **kw):
    base = dict(state=str(tmp_path), synthetic=True, budget_gmac=300.0, iters=30, crop=32, batch=4, mutants=2, keep=2,
                seed=3, eval_clips=1, eval_len=4, dev="cpu", w=64, h=48, max_gens=1, hours=0)
    base.update(kw)
    return A.Config(**base)


def test_loop_resumes_and_champion_never_regresses(tmp_path):
    A.run(cfg(tmp_path, max_gens=1))
    s1 = json.load(open(tmp_path / "state.json"))
    A.run(cfg(tmp_path, max_gens=2))
    s2 = json.load(open(tmp_path / "state.json"))
    assert s1["gen"] == 1 and s2["gen"] == 2
    hist = [json.loads(l) for l in open(tmp_path / "history.jsonl")]
    assert [h["gen"] for h in hist] == [1, 2]
    for h in hist:
        if h["champion_q_before"] is not None:       # null on the seating generation
            assert h["champion_q"] >= h["champion_q_before"] - 1e-9     # same clips, same generation
    assert os.path.exists(tmp_path / "champion.pt") and os.path.exists(tmp_path / "scoreboard.md")


def test_poisoned_challenger_cannot_take_the_champion(tmp_path):
    A.run(cfg(tmp_path, max_gens=1))
    before = json.load(open(tmp_path / "state.json"))["champion"]["id"]

    def evil(model, genome, pairs, iters, dev, seed, init=None):
        for p in model.parameters():
            p.data.normal_(0, 3.0)
        return model
    A.run(cfg(tmp_path, max_gens=2), trainer=evil)
    st = json.load(open(tmp_path / "state.json"))
    hist = [json.loads(l) for l in open(tmp_path / "history.jsonl")]
    assert hist[-1]["promoted"] is None
    assert st["champion"]["id"] == before


def test_stop_file_ends_the_loop(tmp_path):
    (tmp_path).mkdir(exist_ok=True)
    (tmp_path / "STOP").write_text("")
    A.run(cfg(tmp_path, max_gens=50))
    assert not os.path.exists(tmp_path / "history.jsonl") or sum(1 for _ in open(tmp_path / "history.jsonl")) == 0


def test_external_engine_directory_is_scored_with_the_same_metric(tmp_path):
    """The slot for FSR4 / DLSS captures: frames upscaled elsewhere are compared by the same formula."""
    import cv2
    hr = A.synthetic_video(4, 48, 64, seed=2)
    d = tmp_path / "eng"; d.mkdir()
    for i, f in enumerate(hr):
        cv2.imwrite(str(d / f"clip0_{i:03d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    outs = A.load_engine(str(d), "clip0", 4)
    assert A.quality(outs, hr)["Q"] > 0.97
