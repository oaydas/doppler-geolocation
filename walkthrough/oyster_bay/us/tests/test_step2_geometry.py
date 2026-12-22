"""Step 2's abeam geometry (v3.2 PR-3: step2_pairs.abeam_spots, moved out of main() unchanged): where a microphone
hears two planes at closest approach, for tracks that cross and for near-parallel tracks (strips)."""
import numpy as np
import pytest
import step2_pairs as s2

import common

from flyloc import geo

LAT, LON = 38.0, -97.0


def _samples(planes):
    """common.resample's columns for planes given as (east m, north m, heading deg, speed m/s, height m, utc s),
    placed around (LAT, LON); X is the ground point under each (as step 2 uses it)."""
    e, n, trk, gs, h, t = (np.array(c, float) for c in zip(*planes))
    lat, lon = geo.offset(np.full(e.size, LAT), np.full(e.size, LON), e, n)
    S = {"lat": lat, "lon": lon, "trk": np.radians(trk), "gs": gs, "h": h, "t": t, "fid": np.arange(e.size)}
    return S, geo.ecef(lat, lon, np.zeros(e.size)), h


def _event(k=(1.5, 3.5), d=(500.0, 3000.0)):
    return {"k_min": k[0], "k_max": k[1], "d_min": d[0], "d_max": d[1]}


def _gap(S, a, b, dA, dB):
    return (S["t"][b] + dB / common.C) - (S["t"][a] + dA / common.C)


def test_crossing_tracks_meet_at_the_one_abeam_spot():
    # microphone 1500 m east of A (A flies north, abeam line east-west); B flies east 2000 m north of the microphone
    S, X, hagl = _samples([(0, 0, 0, 60, 300, 0.0), (1500, 2000, 90, 70, 300, 900.0)])
    dA, dB = np.hypot(1500, 300), np.hypot(2000, 300)
    gap = _gap(S, 0, 1, dA, dB)
    a, b, na_, xm, half, ok, dA_, dB_, dgap = s2.abeam_spots(S, X, hagl, np.array([0]), np.array([1]), _event(),
                                                             _event((1.5, 3.6)), gap)
    assert a.tolist() == [0] and b.tolist() == [1] and half.tolist() == [0.0] and ok.tolist() == [True]
    np.testing.assert_allclose(na_[0], [-1.0, 0.0], atol=1e-9)            # A's abeam unit vector: west (left)
    np.testing.assert_allclose(xm[0], [1500.0, 0.0], atol=1.0)            # the microphone, east/north of A
    np.testing.assert_allclose([dA_[0], dB_[0]], [dA, dB], atol=1.0)
    assert abs(dgap[0]) < 0.01


@pytest.mark.parametrize("bad", ["k", "d", "gap", "reach"])
def test_a_crossing_outside_a_window_is_not_ok(bad):
    far = 9600 if bad == "reach" else 2000                               # R_MAX = 9500 m
    S, X, hagl = _samples([(0, 0, 0, 60, 300, 0.0), (1500, far, 90, 70, 300, 900.0)])
    dA, dB = np.hypot(1500, 300), np.hypot(far, 300)
    gap = _gap(S, 0, 1, dA, dB) + (s2.GAP_TOL + 1 if bad == "gap" else 0.0)
    e1 = _event((2.6, 3.5)) if bad == "k" else _event(d=(500.0, 1500.0)) if bad == "d" else _event()
    e2 = _event((0.3, 3.6), (500.0, 12000.0))
    out = s2.abeam_spots(S, X, hagl, np.array([0]), np.array([1]), e1, e2, gap)
    assert out is not None and out[5].tolist() == [False]


def test_near_parallel_tracks_give_two_strips_bounded_by_both_windows():
    # both fly north; B is 600 m east and 200 m ahead (within ALIGN_TOL = 400 m of abeam on A's line)
    S, X, hagl = _samples([(0, 0, 0, 60, 300, 0.0), (600, 200, 0, 60, 300, 0.0)])
    e = _event((1.0, 3.0), (200.0, 3000.0))
    _, _, na_, xm, half, ok, *_ = s2.abeam_spots(S, X, hagl, np.array([0]), np.array([1]), e, e, 0.0)
    # each plane: ground range from sqrt(max(v^2/k_max, d_min)^2 - h^2) to sqrt(min(v^2/k_min, d_max)^2 - h^2)
    lo, hi = np.sqrt(1200.0 ** 2 - 300 ** 2), np.sqrt(3000.0 ** 2 - 300 ** 2)
    gp = -600.0                                                          # B along A's abeam vector (west)
    want = sorted([(0.5 * (lo + gp + hi), 0.5 * (gp + hi - lo)),          # A's side +, B's side +
                   (0.5 * (-hi + gp - lo), 0.5 * (gp - lo + hi))])         # A's side -, B's side -
    got = sorted(zip((xm @ na_[0]).tolist(), half.tolist()))
    np.testing.assert_allclose(got, want, atol=1.0)
    assert ok.all() and (half > 0).all()


def test_parallel_tracks_too_far_from_abeam_give_no_ok_strip():
    S, X, hagl = _samples([(0, 0, 0, 60, 300, 0.0), (600, 500, 0, 60, 300, 0.0)])   # 500 m ahead > ALIGN_TOL
    e = _event((1.0, 3.0), (200.0, 3000.0))
    out = s2.abeam_spots(S, X, hagl, np.array([0]), np.array([1]), e, e, 0.0)
    assert out is not None and not out[5].any()


def test_min_cross_deg_separates_crossings_from_strips():
    e = _event((0.5, 5.0), (200.0, 5000.0))
    for deg, strip in ((s2.MIN_CROSS_DEG - 1, True), (s2.MIN_CROSS_DEG + 1, False)):
        S, X, hagl = _samples([(0, 0, 0, 60, 300, 0.0), (300, 100, deg, 60, 300, 0.0)])
        out = s2.abeam_spots(S, X, hagl, np.array([0]), np.array([1]), e, e, 0.0)
        assert out is not None and bool((out[4] > 0).all()) is strip


def test_no_spot_returns_none():
    # parallel tracks whose distance windows cannot overlap: no strip, and no crossing
    S, X, hagl = _samples([(0, 0, 0, 60, 300, 0.0), (9000, 0, 0, 60, 300, 0.0)])
    e = _event((1.0, 3.0), (200.0, 1500.0))
    assert s2.abeam_spots(S, X, hagl, np.array([0]), np.array([1]), e, e, 0.0) is None


def test_many_pairs_at_once_match_one_at_a_time():
    rng = np.random.default_rng(4)
    planes = [(rng.uniform(-4000, 4000), rng.uniform(-4000, 4000), rng.uniform(0, 360), rng.uniform(40, 90),
               rng.uniform(200, 900), rng.uniform(0, 100)) for _ in range(12)]
    S, X, hagl = _samples(planes)
    a, b = np.repeat(np.arange(6), 6), np.tile(np.arange(6, 12), 6)
    e1, e2 = _event((0.5, 6.0), (200.0, 6000.0)), _event((0.5, 6.0), (200.0, 6000.0))
    rows = lambda o: [] if o is None else [tuple(np.round([ai, bi, *x, h, k, da, db, g], 6))
                                           for ai, bi, x, h, k, da, db, g in zip(*o[:2], *o[3:])]
    together = rows(s2.abeam_spots(S, X, hagl, a, b, e1, e2, 10.0))
    single = [r for i, j in zip(a, b) for r in rows(s2.abeam_spots(S, X, hagl, np.array([i]), np.array([j]), e1, e2,
                                                                     10.0))]
    assert sorted(together) == sorted(single) and len(together) > 0
