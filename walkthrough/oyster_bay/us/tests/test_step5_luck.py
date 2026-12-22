"""v3.2 PR-3: step 5's luck sums (p_luck, p_reach, now module level) against the binomial tail and a brute-force
enumeration, and pass 1 (pass1, now a function) on a synthetic ADS-B day."""
import itertools
import math

import numpy as np
import pytest
import step5_holdout as s5
from scipy.spatial import cKDTree
from scipy.stats import binom

import common

from flyloc import geo


@pytest.mark.parametrize("n,q0", [(1, 0.3), (3, 0.05), (5, 0.2), (8, 0.01), (10, 0.5)])
def test_p_luck_is_the_binomial_tail_for_equal_holdouts(n, q0):
    """n hold-outs, each lucky with chance q0 and worth ln(1/q0): evidence of k confirmations is k ln(1/q0), and the
    chance that luck gives at least that much is P(Binomial(n, q0) >= k)."""
    q, w = np.full(n, q0), np.full(n, math.log(1 / q0))
    js = list(range(n))
    for k in range(1, n + 1):
        assert s5.p_luck(js, k * w[0], q, w) == pytest.approx(binom.sf(k - 1, n, q0), rel=1e-12, abs=1e-300)
    assert s5.p_luck(js, 0.0, q, w) == 1.0 and s5.p_luck(js, -1.0, q, w) == 1.0


@pytest.mark.parametrize("n,q0", [(1, 0.3), (4, 0.1), (7, 0.02)])
def test_p_reach_is_the_binomial_tail_for_equal_holdouts(n, q0):
    """With equal hold-outs, a lucky subset reaches p_luck <= P(X >= k) exactly when it has k or more confirmations."""
    q, w = np.full(n, q0), np.full(n, math.log(1 / q0))
    js = list(range(n))
    for k in range(1, n + 1):
        p_star = binom.sf(k - 1, n, q0)
        assert s5.p_reach(js, s5.p_luck(js, k * w[0], q, w), q, w) == pytest.approx(p_star, rel=1e-12)


def _brute_luck(qs, ws, e_min):
    p = 0.0
    for sel in itertools.product((0, 1), repeat=len(qs)):
        if any(sel) and sum(w for w, s in zip(ws, sel) if s) >= e_min - 1e-9:
            p += math.prod(q if s else 1 - q for q, s in zip(qs, sel))
    return 1.0 if e_min <= 0 else p


def test_p_luck_and_p_reach_match_enumeration_for_unequal_holdouts():
    rng = np.random.default_rng(5)
    for _ in range(40):
        nf = int(rng.integers(1, 9))
        q = rng.uniform(0.005, 0.6, nf)
        w = np.log(1 / q)
        js = sorted(rng.choice(nf, int(rng.integers(1, nf + 1)), replace=False).tolist())
        e = float(rng.uniform(0, w[js].sum() * 1.1))
        assert s5.p_luck(js, e, q, w) == pytest.approx(_brute_luck(q[js], w[js], e), rel=1e-12, abs=1e-15)
        p_star = float(rng.uniform(0, 1))
        want = sum(math.prod(qq if s else 1 - qq for qq, s in zip(q[js], sel))
                   for sel in itertools.product((0, 1), repeat=len(js)) if any(sel)
                   and _brute_luck(q[js], w[js], sum(ww for ww, s in zip(w[js], sel) if s)) <= p_star + 1e-12)
        assert s5.p_reach(js, p_star, q, w) == pytest.approx(want, rel=1e-12, abs=1e-15)


# ---- pass 1 ---------------------------------------------------------------------------------------------------

LAT, LON, REC0 = 38.0, -97.0, 946728000.0


def _piece(fid, src, t_cpa, v, side, h=300.0, dt=4.0, span=600.0):
    """A straight piece flying east at speed v, closest to (LAT, LON) at UTC REC0 + t_cpa, side m north of it."""
    t = np.arange(t_cpa - span, t_cpa + span, dt)
    lat, lon = geo.offset(np.full(t.size, LAT), np.full(t.size, LON), v * (t - t_cpa), np.full(t.size, side))
    return {"fid": np.full(t.size, fid), "t": REC0 + t, "lat": lat, "lon": lon, "h": np.full(t.size, h),
            "gs": np.full(t.size, v), "src": src}


def _day(*pieces):
    S = {k: np.concatenate([p[k] for p in pieces]) for k in ("fid", "t", "lat", "lon", "h", "gs")}
    S["src"] = np.array([p["src"] for p in pieces])
    X = geo.ecef(S["lat"], S["lon"], S["h"])
    return S, X, cKDTree(X)


def test_pass1_times_each_piece_at_its_closest_sample():
    assert s5.REC_LEN == 2400.0                                        # the fixture recording (conftest)
    S, X, tree = _day(_piece(0, 40, 1000.0, 60.0, 800.0),                # heard near H (1000 s + range / c)
                      _piece(1, 41, 1000.0, 200.0, 900.0),               # too fast for HOLD_V (15-186 m/s): skipped
                      _piece(2, 42, 2000.0 + s5.SHIFTS[3], 50.0, 1200.0),   # at H2 moved by luck shift 3
                      _piece(3, 43, 1000.0, 60.0, 30000.0))              # beyond HOLD_R
    r = {"lat": LAT, "lon": LON, "elev": 30.0 - 2.0, "rec_start_utc": REC0, "holdout_ids": [0, 1]}   # spot at h 0
    rng0 = math.hypot(800.0, 300.0)
    fly = [{"t": 1000.0 + rng0 / common.C + 3.0, "trace": None}, {"t": 2000.0 + math.hypot(1200, 300) / common.C,
                                                                   "trace": ([0.0], [1.0])}]
    oks = [set(), {3}]
    timing, null, minima = s5.pass1([r], fly, oks, S, X, tree)
    assert [(i, j, row) for i, j, row, *_ in timing] == [(0, 0, 40)]
    _, _, _, t_utc, rng = timing[0]
    assert abs(t_utc - (REC0 + 1000.0)) <= 2.0 and abs(rng - rng0) < 30.0     # 4 s samples: the closest of them
    assert [(i, j, q, row) for i, j, q, row, *_ in null] == [(0, 1, 3, 42)]
    # n_hour: pieces 0 and 2 (in reach and speed, heard within an hour of the recording)
    heard2 = 2000.0 + s5.SHIFTS[3]
    assert r["holdout_chance_each"] == pytest.approx(min(1.0, (1 + (-3600 <= heard2 <= 6000)) / 9600.0 * 30.0))
    assert minima[0]["n_hour"] == 1 + (-3600 <= heard2 <= 6000) and minima[0]["finalist"] == 0


def test_pass1_skips_holdouts_the_finalist_did_not_hold_out_and_empty_reach():
    S, X, tree = _day(_piece(0, 7, 1000.0, 60.0, 800.0))
    fly = [{"t": 1000.0 + math.hypot(800.0, 300.0) / common.C, "trace": None}]
    far = {"lat": LAT + 1.0, "lon": LON, "elev": 28.0, "rec_start_utc": REC0, "holdout_ids": [0]}
    near = {"lat": LAT, "lon": LON, "elev": 28.0, "rec_start_utc": REC0, "holdout_ids": []}
    timing, null, minima = s5.pass1([far, near], fly, [set()], S, X, tree)
    assert timing == [] and null == []
    assert far["holdout_chance_each"] == 0.0 and near["holdout_chance_each"] > 0.0
    assert [m["pieces_in_reach"] for m in minima] == [0, 1]


def test_curve_check_returns_its_rms_first():
    """curve_check's tuple is (rms, step, gated); with no piece of the plane in time, rms is inf."""
    owner = {0: (5, 0.0, 10.0)}
    out = s5.curve_check(None, owner, 6, 1000.0, {"lat": LAT, "lon": LON, "elev": 0.0, "rec_start_utc": REC0}, {})
    assert out == (np.inf, 0.0, False)
