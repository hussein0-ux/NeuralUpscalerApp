"""Tests written before the implementation. Run: python -m pytest tools/parallax -q"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import parallax_test as P

H, W = 60, 100


def textured(seed=0):
    rng = np.random.default_rng(seed)
    import cv2
    a = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (0, 0), 1.2)
    return a


def test_zero_eye_offset_is_identity():
    f = textured()
    d = np.random.default_rng(1).random((H, W)).astype(np.float32)
    out, holes = P.render_view(f, d, 0.0, 0.0, max_shift_px=10)
    assert np.array_equal(out, f) and not holes.any()


def test_flat_plane_at_screen_depth_does_not_move():
    f = textured(); d = np.full((H, W), 0.5, np.float32)
    out, holes = P.render_view(f, d, 1.0, 0.0, max_shift_px=10, screen_depth=0.5)
    assert np.array_equal(out, f)


def test_near_plane_shifts_by_the_expected_pixels_and_far_the_other_way():
    f = textured(); near = np.ones((H, W), np.float32); far = np.zeros((H, W), np.float32)
    k = 10
    out_n, _ = P.render_view(f, near, 1.0, 0.0, max_shift_px=k, screen_depth=0.5, fill=False)
    out_f, _ = P.render_view(f, far, 1.0, 0.0, max_shift_px=k, screen_depth=0.5, fill=False)
    s = int(round(k * 0.5))
    # near content moves opposite to far content by 2s total
    assert np.array_equal(out_n[:, 20 + s:60 + s], f[:, 20:60]) or np.array_equal(out_n[:, 20 - s:60 - s], f[:, 20:60])
    sn = 1 if np.array_equal(out_n[:, 20 + s:60 + s], f[:, 20:60]) else -1
    assert np.array_equal(out_f[:, 20 - sn * s:60 - sn * s], f[:, 20:60])


def test_nearer_object_occludes_farther_and_leaves_a_hole_on_the_revealed_side():
    f = textured(); d = np.zeros((H, W), np.float32); d[20:40, 40:60] = 1.0   # a near box on a far wall
    out, holes = P.render_view(f, d, 1.0, 0.0, max_shift_px=10, screen_depth=0.5, fill=False)
    assert holes.sum() > 0
    inner = holes[:, 12:W - 12]                              # the whole far wall also shifts, which exposes the frame border: not a disocclusion
    ys, xs = np.nonzero(inner)
    assert ys.size and ys.min() >= 20 and ys.max() < 40      # interior holes only beside the box rows
    assert P.hole_stats(holes, margin=12)["frac"] > 0.0 and P.hole_stats(holes, margin=12)["frac"] < P.hole_stats(holes)["frac"]
    assert P.hole_stats(holes)["frac"] > 0.0


def test_hole_fraction_grows_with_eye_offset():
    f = textured(); d = np.zeros((H, W), np.float32); d[20:40, 40:60] = 1.0
    fr = [P.hole_stats(P.render_view(f, d, e, 0.0, max_shift_px=10, fill=False)[1])["frac"] for e in (0.25, 0.5, 1.0)]
    assert fr[0] < fr[1] < fr[2]


def test_fill_leaves_no_black_holes():
    f = textured(); d = np.zeros((H, W), np.float32); d[20:40, 40:60] = 1.0
    out, holes = P.render_view(f, d, 1.0, 0.0, max_shift_px=10, fill=True)
    assert holes.sum() > 0 and out.min() >= 0
    assert (out[holes].sum(1) > 0).mean() > 0.95            # filled with something that is not zero


def test_cracks_of_one_pixel_are_not_counted_as_revealed_area():
    m = np.zeros((H, W), bool); m[:, 30] = True
    assert P.hole_stats(m)["frac"] == 0.0
    m[:, 30:33] = True
    assert P.hole_stats(m)["frac"] > 0.0


def test_depth_normalisation_ignores_scale_and_offset():
    d = np.random.default_rng(2).random((H, W)).astype(np.float32)
    assert np.allclose(P.norm_depth(d), P.norm_depth(d * 7 + 3), atol=1e-5)


def test_depth_flicker_is_zero_for_static_and_positive_for_noise():
    f = [textured() for _ in range(6)]
    flows = [None] + [np.zeros((H, W, 2), np.float32)] * 5
    d_static = [np.tile(np.linspace(0, 1, W, dtype=np.float32), (H, 1))] * 6
    rng = np.random.default_rng(3)
    d_noisy = [np.clip(d + rng.normal(0, 0.1, d.shape), 0, 1).astype(np.float32) for d in d_static]
    assert P.depth_flicker(d_static, flows) < 1e-6
    assert P.depth_flicker(d_noisy, flows) > 0.02


def test_scale_jitter_sees_a_range_that_pumps_between_frames():
    base = np.random.default_rng(4).random((H, W)).astype(np.float32)
    steady = [base * 2 for _ in range(8)]
    pump = [base * (2 if i % 2 else 5) for i in range(8)]
    assert P.scale_jitter(steady) < 1e-6 and P.scale_jitter(pump) > 0.3


def test_view_flicker_excess_is_zero_when_depth_is_steady_and_positive_when_it_shimmers():
    f = [textured() for _ in range(6)]
    flows = [None] + [np.zeros((H, W, 2), np.float32)] * 5
    d = np.zeros((H, W), np.float32); d[20:40, 40:60] = 1.0
    steady = [P.render_view(x, d, 1.0, 0.0, 10)[0] for x in f]
    rng = np.random.default_rng(5)
    shimmer = [P.render_view(x, np.clip(d + rng.normal(0, 0.25, d.shape), 0, 1).astype(np.float32), 1.0, 0.0, 10)[0] for x in f]
    assert P.view_flicker_excess(f, steady, flows) < 1e-6
    assert P.view_flicker_excess(f, shimmer, flows) > 0.005


def face_scene(face_profile):
    """A face box (30,15,30,30) standing at depth ~0.8 in front of a 0.2 background; face_profile adds relief across the face."""
    d = np.full((H, W), 0.2, np.float32)
    d[15:45, 30:60] = 0.8 + face_profile
    return d


def test_face_relief_is_zero_for_a_flat_face_and_large_for_a_bulging_one():
    boxes = [(30, 15, 30, 30)]
    flat = face_scene(0.0)
    bulge = face_scene(np.linspace(-0.2, 0.2, 30, dtype=np.float32)[None, :])
    assert P.face_relief(flat, boxes) < 0.05
    assert P.face_relief(bulge, boxes) > 0.3


def test_face_relief_ignores_background_inside_the_box_corners_and_the_scene_range():
    """The first version divided by the scene range and counted box corners that are background, so a plain flat face scored 0.58."""
    boxes = [(30, 15, 30, 30)]
    flat = face_scene(0.0)
    bulge = face_scene(np.linspace(-0.2, 0.2, 30, dtype=np.float32)[None, :])
    bulge_far = bulge.copy(); bulge_far[:, :8] = 3.0           # something very near elsewhere changes the scene range
    assert P.face_relief(bulge, boxes) > 0.3
    assert abs(P.face_relief(bulge, boxes) - P.face_relief(bulge_far, boxes)) < 0.05
    corners = flat.copy(); corners[15:20, 30:35] = 0.2; corners[40:45, 55:60] = 0.2     # background in two box corners
    assert P.face_relief(corners, boxes) < 0.05


def test_find_cuts_marks_the_first_frame_of_a_new_shot_only():
    a, b = textured(0), textured(7)
    assert P.find_cuts([a] * 4 + [b] * 4) == {4}
    assert P.find_cuts([a] * 6) == set()


def test_metrics_skip_the_transition_across_a_cut():
    f = [textured(0)] * 4 + [textured(7)] * 4
    flows = [None] + [np.zeros((H, W, 2), np.float32)] * 7
    base = np.linspace(0, 1, W, dtype=np.float32)[None, :].repeat(H, 0)
    depths = [base] * 4 + [base[:, ::-1].copy() * 3] * 4            # different shot, different depth and range
    assert P.depth_flicker(depths, flows) > 0.02 and P.scale_jitter(depths) > 0.1
    cuts = P.find_cuts(f)
    assert P.depth_flicker(depths, flows, skip=cuts) < 1e-6
    assert P.scale_jitter(depths, skip=cuts) < 1e-6
    assert abs(P.view_flicker_excess(f, f, flows, skip=cuts)) < 1e-9


def test_depth_flicker_only_counts_pixels_where_the_flow_explains_the_picture():
    """A whip pan: motion blur and large motion make the flow wrong, and the depth map legitimately changes there. Those pixels
    must not be reported as depth flicker."""
    f0 = textured(0)
    f1 = f0.copy(); f1[:, 50:] = 255                            # right half: content the zero flow cannot explain
    flows = [None, np.zeros((H, W, 2), np.float32)]
    d0 = np.tile(np.linspace(0, 1, W, dtype=np.float32), (H, 1))
    d1 = d0.copy(); d1[:, 50:] = d0[:, 50:][:, ::-1]            # depth differs exactly where the picture differs, same value range
    assert P.depth_flicker([d0, d1], flows) > 0.05
    assert P.depth_flicker([d0, d1], flows, frames=[f0, f1]) < 0.02


def test_end_to_end_runs_with_fake_depth(tmp_path):
    import cv2
    frames = [textured(i % 2) for i in range(6)]
    res = P.analyse(frames, depth_fn=P.fake_depth, out_dir=str(tmp_path), eye=1.0, max_shift_px=8)
    assert "cuts" in res and "face_relief" in res
    for k in ("depth_flicker", "scale_jitter", "view_flicker_excess", "hole_frac"):
        assert k in res
    assert os.path.exists(tmp_path / "sheet_000.png") and os.path.exists(tmp_path / "result.json")


@pytest.mark.skipif(not os.environ.get("DA2_WEIGHTS"), reason="set DA2_WEIGHTS and DA2_REPO to run against the real checkpoint")
def test_real_checkpoint_loads_strictly_and_gives_finite_depth_of_frame_size():
    fn = P.local_depth_fn(os.environ["DA2_WEIGHTS"], os.environ["DA2_REPO"])
    d = fn(textured())
    assert d.shape == (H, W) and np.isfinite(d).all() and d.std() > 0
