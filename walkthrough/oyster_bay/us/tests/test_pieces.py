"""The physical join of traced pieces (pieces.py: join_check, chains, own_window). v3.3 PR-A: these tests moved
unchanged from test_kt_measure.py (v3.2 PR-5d) with the functions, which mode K's parked kt_measure.py and the v3.3
picker share. Synthetic Doppler curves only."""
import numpy as np
import pieces
import pytest

from afg import physics

import settings

TRUE = (120.0, 60.0, 600.0, 300.0)                     # f0 Hz, v m/s, d m, t_cpa s: d / v = 10 s


def piece(t0, t1, true=TRUE, scale=1.0, shift=0.0, seed=0):
    """Traced points of one curve between t0 and t1 (5 frames a second, 0.05 Hz of noise)."""
    t = np.arange(t0, t1, 0.2)
    f = physics.doppler_linear(t, *true) * scale + shift
    return t, f + np.random.default_rng(seed).normal(0, 0.05, t.size)


def join(a, b):
    return pieces.join_check(a[0], a[1], a[0], a[1], b[0], b[1], corr=np.sqrt(5.0))


# ---- the physical merge (join_check, chains) ------------------------------------------------------------------

def test_a_pass_split_across_closest_approach_joins():
    a, b = piece(220, 296), piece(304, 380, seed=1)           # an 8 s hole at u -0.4 .. +0.4
    ok, info, keep = join(a, b)
    assert ok, info["why"]
    assert keep.all() and info["gap_s"] == pytest.approx(8.0, abs=0.3)
    assert abs(info["u_end"]) <= 1 and abs(info["u_start"]) <= 1
    assert info["joint"]["v"] == pytest.approx(60.0, rel=0.03) and info["joint"]["d"] == pytest.approx(600, rel=0.05)
    assert info["fall"] <= info["fall_max"]


def test_a_split_on_the_flat_approach_is_not_joined():
    """A hole where the curve is nearly flat is not one smear or gating predicts: |u| > 1 refuses it."""
    ok, info, _ = join(piece(200, 268), piece(276, 380, seed=1))   # gap at u -3.2 .. -2.4
    assert not ok and any("outside |u| <= 1" in w for w in info["why"])


def test_a_harmonic_or_a_big_jump_is_not_joined():
    ok, info, _ = join(piece(220, 296), piece(304, 380, scale=2.0))        # the second harmonic after the hole
    assert not ok and any("above the last piece's end" in w for w in info["why"])
    ok, info, _ = join(piece(220, 299.6), piece(300.6, 380, shift=-25.0))    # 25 Hz down over a 1 s gap
    assert not ok and any(w.startswith("jump") for w in info["why"])
    assert info["jump_max_hz"] == pytest.approx(settings.K_MERGE_JUMP_HZ_S * info["gap_s"] + settings.K_MERGE_JUMP_HZ)
    fa = info["f_end"]
    assert info["rise_tol_hz"] == max(settings.K_MERGE_RISE_HZ, settings.K_MERGE_RISE_REL * fa)


def test_the_rise_tolerance_is_the_detectors():
    """A later piece may start a little above the earlier one's end (max(3 Hz, 3 %)), not more."""
    a = piece(220, 296)
    fa = float(a[1][-1])
    tol = max(3.0, 0.03 * fa)
    b = piece(304, 380, seed=1)
    lift = fa - float(b[1][0])                         # how far b starts below a's end
    up = (b[0], b[1] + lift + 0.8 * tol)
    assert not any("above the last piece's end" in w for w in join(a, up)[1]["why"])   # inside the tolerance
    ok, info, _ = join(a, (b[0], b[1] + lift + 1.2 * tol))
    assert not ok and any("above the last piece's end" in w for w in info["why"])


def test_the_fall_cap(monkeypatch):
    """The chain may fall at most 2v/(c+v), v the top of afg's speed window for the joint curve."""
    ok, info, _ = join(piece(220, 296), piece(304, 380, seed=1))
    vmax = info["joint"]["v_max"]
    assert info["fall_max"] == pytest.approx(2 * vmax / (settings.C + vmax))
    v, sv = info["joint"]["v"], info["joint"]["sigma_v"]
    assert vmax == pytest.approx(v + max(3 * sv, 0.2 * v) + 0.04 * v)     # afg's floors: 20 % + 4 %
    real = physics.search_constraints
    monkeypatch.setattr(pieces.physics, "search_constraints", lambda fit: {**real(fit), "v_max": 20.0})
    ok, info, _ = join(piece(220, 296), piece(304, 380, seed=1))
    assert not ok and any(w.startswith("falls") for w in info["why"])


def test_up_to_every_consecutive_piece_is_chained_and_an_overlapping_line_is_skipped():
    a, m, b = piece(220, 295), piece(298, 302, seed=1), piece(305, 380, seed=2)
    h = piece(225, 290, scale=2.0, seed=3)                         # the second harmonic of a, at the same time
    other = piece(900, 1000, true=(90.0, 50.0, 900.0, 950.0), seed=4)   # another pass, later
    pcs = [{"tag": k, "t": p[0], "f": p[1]} for k, p in (("c4", b), ("c1", a), ("c2", h), ("c3", m), ("c5", other))]
    found, joins = pieces.chains(pcs, corr=np.sqrt(5.0))
    assert [tags for tags, *_ in found] == [["c1", "c3", "c4"], ["c2"], ["c5"]]
    assert [(j["after"], j["piece"]) for j in joins if j["joined"]] == [("c1", "c3"), ("c1+c3", "c4")]
    assert ("c2", "c5") in [(j["after"], j["piece"]) for j in joins]          # every candidate is tried and logged
    _tags, t, _f, s = found[0]
    assert t.size == a[0].size + m[0].size + b[0].size and np.all(np.diff(t) > 0) and s.shape == t.shape


def test_overlapping_traces_of_one_pass_are_cut_where_the_next_starts():
    a, b = piece(220, 305), piece(300, 380, seed=1)              # box padding: the traces overlap by 5 s
    ok, info, keep = join(a, b)
    assert ok, info["why"]
    assert info["cut_points"] == int((a[0] >= 300).sum()) > 0 and info["gap_s"] < 0.5
    assert not keep[a[0] >= 300].any()


# ---- the picker's boxes, the measured rows -----------------------------------------------------------------------

def test_two_planes_are_not_one_pass():
    """5d review: plane A (120 Hz, 60 m/s, 600 m, closest at 300 s) traced over 250-300 s and plane B (95 Hz, 50 m/s,
    900 m, closest at 340 s) over 310-400 s pass the rise, jump, |u| and fall tests on their joint fit, but the joint
    curve lies outside each piece's own afg windows."""
    a = piece(250, 300)
    b = piece(310, 400, true=(95.0, 50.0, 900.0, 340.0), seed=1)
    ok, info, _ = join(a, b)
    assert not ok and any(w.startswith("not one pass") for w in info["why"]), info["why"]
    assert all(w is not None for w in info["own_windows"])
    ok, info, _ = join(piece(220, 296), piece(304, 380, seed=1))       # a true split still joins
    assert ok, info["why"]


def test_a_short_piece_gives_no_window():
    assert pieces.own_window(*piece(300, 301)) is None              # 5 points: n_eff < 8 or no fit
    assert pieces.own_window(*piece(220, 296), corr=np.sqrt(5.0)) is not None


def test_an_overlapping_foreign_line_does_not_block_the_continuation():
    """5d review: a pass split into c1 (220-296 s) and c2 (304-380 s) with another plane's line c3 (about 200 Hz,
    250-420 s) overlapping c1's end: every candidate is tried, so c1 + c2 still join."""
    pcs = [{"tag": "c1", "t": piece(220, 296)[0], "f": piece(220, 296)[1]},
           {"tag": "c2", "t": piece(304, 380, seed=1)[0], "f": piece(304, 380, seed=1)[1]},
           {"tag": "c3", "t": piece(250, 420, true=(200.0, 70.0, 3000.0, 335.0), seed=2)[0],
            "f": piece(250, 420, true=(200.0, 70.0, 3000.0, 335.0), seed=2)[1]}]
    found, joins = pieces.chains(pcs, corr=np.sqrt(5.0))
    assert sorted(tags for tags, *_ in found) == [["c1", "c2"], ["c3"]]
    tried = [(j["after"], j["piece"], j["joined"]) for j in joins]
    assert ("c1", "c3", False) in tried and ("c1", "c2", True) in tried


def test_a_gates_hole_joins_outside_the_steep_middle():
    """The plan's other hole: a transient gate. A gap on the flat approach (|u| > 1) joins when afg gated it, i.e.
    its ungated frames add up to no more than one analysis window (win_s); half gated over 8 s does not."""
    a, b = piece(200, 268), piece(276, 380, seed=1)                    # gap at u -3.2 .. -2.4
    args = (a[0], a[1], a[0], a[1], b[0], b[1])
    ok, info, _ = pieces.join_check(*args, corr=np.sqrt(5.0), gated=lambda t0, t1: 0.95, win_s=1.0)
    assert ok and info["gate_hole"], info["why"]
    ok, info, _ = pieces.join_check(*args, corr=np.sqrt(5.0), gated=lambda t0, t1: 0.5, win_s=1.0)
    assert not ok and not info["gate_hole"] and any("not a gate's hole" in w for w in info["why"])
    ok, info, _ = pieces.join_check(*args, corr=np.sqrt(5.0), gated=None, win_s=1.0)   # no gate mask: |u| only
    assert not ok


