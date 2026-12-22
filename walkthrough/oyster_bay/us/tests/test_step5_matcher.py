"""v3.1.1 (PLAN_v3.2 PR-4a): step 5's matcher tests every pass. Pass 1 on synthetic ADS-B days (out-and-back,
circling, a track end; traced and timing-only hold-outs), the luck null built by the very same code as the test,
v3.1's matches kept (v3.1's pass 1 is copied below as the reference), and the pitch split centred on the pass
being tested."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import step5_holdout as s5
from scipy.spatial import cKDTree

import common

from afg.geo import geodetic_to_ecef
from afg.physics import doppler_from_track
from afg.search import cpa_events
from flyloc import geo

from diagnostics import range_minima

LAT, LON, REC0 = 38.0, -97.0, 946728000.0
DT = 4.0                                   # common.resample's step


def _spot(elev=28.0, ids=(0,)):
    """A finalist at (LAT, LON) whose microphone (elev - 30 + 2) is at ellipsoidal height 0."""
    return {"lat": LAT, "lon": LON, "elev": elev, "rec_start_utc": REC0, "holdout_ids": list(ids)}


def _track(fid, src, t, e, n, h, gs):
    """One piece as common.resample lays it out: samples every DT s at east/north/height offsets (m) from the spot."""
    t = np.asarray(t, float)
    lat, lon = geo.offset(np.full(t.size, LAT), np.full(t.size, LON), e, n)
    return {"fid": np.full(t.size, fid), "t": REC0 + t, "lat": lat, "lon": lon, "h": np.broadcast_to(h, t.shape) * 1.0,
            "gs": np.broadcast_to(gs, t.shape) * 1.0, "src": src}


def _out_and_back(fid, src, t1, t2, v=50.0, side=800.0, h1=300.0, h2=700.0, gs2=None):
    """East past the spot at t1 (height h1), back west past it at t2 (height h2, so farther): two range minima."""
    t = np.arange(t1 - 400.0, t2 + 400.0, DT)
    tr = 0.5 * (t1 + t2)
    e = np.where(t < tr, v * (t - t1), v * (t2 - t))
    h = np.where(t < tr, h1, h2)
    gs = np.where(t < tr, v, v if gs2 is None else gs2)
    return _track(fid, src, t, e, np.full(t.size, side), h, gs)


def _circle(fid, src, t0, t1, cx=2500.0, cy=0.0, radius=1500.0, v=50.0, h=400.0):
    """Orbits around a point off the spot: one range minimum per orbit."""
    t = np.arange(t0, t1, DT)
    w = v / radius
    return _track(fid, src, t, cx + radius * np.cos(w * (t - t0)), cy + radius * np.sin(w * (t - t0)), h, v)


def _day(*pieces):
    S = {k: np.concatenate([p[k] for p in pieces]) for k in ("fid", "t", "lat", "lon", "h", "gs")}
    S["src"] = np.array([p["src"] for p in pieces])
    X = geo.ecef(S["lat"], S["lon"], S["h"])
    return S, X, cKDTree(X)


def _heard_minima(S, X, fid, r=None):
    """Heard times (recording s) of a piece's local range minima, from the samples directly (the test's own count)."""
    r = r or _spot()
    o = geo.ecef(r["lat"], r["lon"], r["elev"] - 28.0)
    k = np.flatnonzero(S["fid"] == fid)
    d = np.linalg.norm(X[k] - o, axis=1)
    m = (d <= np.r_[np.inf, d[:-1]]) & (d < np.r_[d[1:], np.inf]) & (d <= s5.HOLD_R)
    return S["t"][k[m]] + d[m] / common.C - REC0, d[m]


def _fly(t, traced=True):
    return {"t": float(t), "trace": ([0.0], [1.0]) if traced else None}


# ---- v3.1's pass 1, verbatim but for the diagnostics row (the reference for "old matches stay") --------------

def _pass1_v31(hyps, fly, oks, S, X, tree):
    timing, null, n_hours = [], [], []
    for i, r in enumerate(hyps):
        o = geo.ecef(r["lat"], r["lon"], r["elev"] - 30.0 + 2.0)
        idx = np.asarray(tree.query_ball_point(o, s5.HOLD_R), np.int64)
        n_hour = 0
        if idx.size:
            rng = np.linalg.norm(X[idx] - o, axis=1)
            fid = S["fid"][idx]
            order = np.lexsort((rng, fid))
            for k in order[np.concatenate([[True], np.diff(fid[order]) != 0])]:     # closest sample per piece
                s_ = idx[k]
                if not s5.HOLD_V[0] <= S["gs"][s_] <= s5.HOLD_V[1]:
                    continue
                heard = S["t"][s_] + rng[k] / s5.C - r["rec_start_utc"]
                if -3600 <= heard <= s5.REC_LEN + 3600:
                    n_hour += 1
                for j in r["holdout_ids"]:
                    h = fly[j]
                    if abs(heard - h["t"]) <= s5.HOLD_TOL:
                        timing.append((i, j, int(S["src"][S["fid"][s_]]), float(S["t"][s_]), float(rng[k])))
                    if h["trace"] is not None:                 # luck check: the same hold-out at wrong times
                        for q, sh in enumerate(s5.SHIFTS):
                            if q in oks[j] and abs(heard - h["t"] - sh) <= s5.HOLD_TOL:
                                null.append((i, j, q, int(S["src"][S["fid"][s_]]), float(S["t"][s_]), float(rng[k])))
        n_hours.append(n_hour)
    return timing, null, n_hours


# ---- the passes of one piece ----------------------------------------------------------------------------------

def test_out_and_back_tests_both_passes():
    """v3.1 tested only the closer pass (at t1); the hold-out heard at the second, farther pass is now matched too."""
    S, X, tree = _day(_out_and_back(0, 40, 1000.0, 1800.0))
    heard, d = _heard_minima(S, X, 0)
    assert heard.size == 2 and d[0] < d[1]                          # two passes, the first one closer
    fly = [_fly(heard[0] + 4.0), _fly(heard[1] - 4.0)]
    r = _spot(ids=[0, 1])
    timing, null, minima = s5.pass1([r], fly, [set(), set()], S, X, tree)
    assert [(j, row) for _, j, row, *_ in timing] == [(0, 40), (1, 40)]
    assert [round(x[4], 6) for x in timing] == [round(x, 6) for x in d]
    assert minima[0]["n_hour"] == 1                                 # n_hour prices timing-only tests: v3.1's count
    assert null == []                                               # no luck shift allowed
    old, _, old_n = _pass1_v31([_spot(ids=[0, 1])], fly, [set(), set()], S, X, tree)
    assert [x[1] for x in old] == [0] and old_n == [1]              # v3.1: the first pass only


def test_a_circling_plane_is_tested_on_every_orbit():
    S, X, tree = _day(_circle(0, 7, 0.0, 2000.0))
    heard, _ = _heard_minima(S, X, 0)
    period = 2 * math.pi * 1500.0 / 50.0
    assert heard.size >= 9 and np.allclose(np.diff(heard), period, atol=2 * DT)
    fly = [_fly(t) for t in heard]
    r = _spot(ids=range(heard.size))
    timing, _, minima = s5.pass1([r], fly, [set()] * heard.size, S, X, tree)
    assert sorted({j for _, j, *_ in timing}) == list(range(heard.size))      # every orbit matches its own hold-out
    assert minima[0]["n_hour"] == 1                                 # as v3.1: one closest sample per piece
    old, _, _ = _pass1_v31([_spot(ids=range(heard.size))], fly, [set()] * heard.size, S, X, tree)
    assert len({j for _, j, *_ in old}) == 1                        # v3.1: one sample, one orbit


def test_each_pass_has_its_own_speed_check():
    """The second pass is flown at 200 m/s, outside HOLD_V (15-186 m/s since v3.1.1 4b): it is not tested."""
    S, X, tree = _day(_out_and_back(0, 40, 1000.0, 1800.0, gs2=200.0))
    heard, _ = _heard_minima(S, X, 0)
    fly = [_fly(heard[0]), _fly(heard[1])]
    r = _spot(ids=[0, 1])
    timing, _, minima = s5.pass1([r], fly, [set(), set()], S, X, tree)
    assert [j for _, j, *_ in timing] == [0] and minima[0]["n_hour"] == 1


def _landing(fid=0, src=5):
    """Past the spot at t = 1000 s (800 m, the piece's closest sample), out, back, and the track ends at t = 1500 s
    some 5 km out while still closing in: a range minimum at the track end."""
    t = np.arange(600.0, 1500.0 + DT / 2, DT)
    e = np.where(t < 1300.0, 50.0 * (t - 1000.0), 50.0 * (1600.0 - t))
    return _track(fid, src, t, e, np.full(t.size, 800.0), 300.0, 50.0)


def test_a_track_end_minimum_counts_for_a_traced_holdout_only():
    S, X, tree = _day(_landing())
    heard, d = _heard_minima(S, X, 0)
    assert heard.size == 2 and d[1] > 4000.0                        # the pass, then the track end
    V = s5.samples_view(S, X)
    ev = cpa_events(geo.ecef(LAT, LON, 0.0)[None, :], V, np.arange(len(X)), s5.HOLD_R, c=common.C, tree=tree)
    assert ev["edge"][np.argsort(ev["j"])].tolist() == [False, True]
    fly = [_fly(heard[1]), _fly(heard[1], traced=False), _fly(heard[0], traced=False)]
    r = _spot(ids=[0, 1, 2])
    timing, _, minima = s5.pass1([r], fly, [set()] * 3, S, X, tree)
    assert [j for _, j, *_ in timing] == [2, 0]                     # by time: the pass (timing only), the track end
    assert minima[0]["n_hour"] == 1                                 # the timing-only test it prices: the pass only
    old, _, _ = _pass1_v31([_spot(ids=[0, 1, 2])], fly, [set()] * 3, S, X, tree)
    assert [j for _, j, *_ in old] == [2]                           # timing only: exactly v3.1's one test


def test_samples_view_is_read_only_and_flags_piece_ends():
    S, X, _ = _day(_out_and_back(0, 1, 1000.0, 1800.0), _circle(1, 2, 0.0, 400.0))
    before = {k: np.array(v, copy=True) for k, v in S.items()}
    V = s5.samples_view(S, X)
    n0 = int(np.count_nonzero(S["fid"] == 0))
    assert not V.has_prev[0] and V.has_next[0] and not V.has_next[n0 - 1] and not V.has_prev[n0]
    assert V.has_prev[1:n0].all() and V.has_next[n0:-1].all() and not V.has_next[-1]
    assert V.dt == DT and np.shares_memory(V.ecef, X) and np.shares_memory(V.t, S["t"])
    for a in (V.ecef, V.t, V.gs, V.fid, V.has_prev):
        with pytest.raises(ValueError):
            a[0] = 0
    assert all(np.array_equal(S[k], before[k]) for k in S) and X.flags.writeable


def test_pass_samples_are_the_minima_the_diagnostics_count():
    """cpa_events (pass 1) and diagnostics.range_minima (holdout_diag's count) find the same minima."""
    S, X, tree = _day(_out_and_back(0, 1, 1000.0, 1800.0), _circle(1, 2, 0.0, 2000.0), _landing(2, 3),
                      _track(3, 4, np.arange(0.0, 2000.0, DT), 50.0 * (np.arange(0.0, 2000.0, DT) - 1000.0),
                             np.full(500, 9990.0), 300.0, 50.0))                     # grazes HOLD_R
    o = geo.ecef(LAT, LON, 0.0)
    idx = np.asarray(tree.query_ball_point(o, s5.HOLD_R), np.int64)
    rng = np.linalg.norm(X[idx] - o, axis=1)
    cand, closest = s5.pass_samples(s5.samples_view(S, X), o, idx, rng, tree)
    is_min, _ = range_minima(X, S["fid"], idx, rng, o)
    assert sorted(cand) == sorted(idx[is_min])
    assert closest.sum() == np.unique(S["fid"][idx]).size            # one closest sample per piece in reach
    assert np.all(np.diff(S["fid"][cand]) >= 0)                      # by piece, then time


# ---- the luck null is the same code as the test -----------------------------------------------------------------

def _random_day(seed, n=30):
    """Straight, out-and-back, circling and landing pieces in random places, times and speeds (some too fast for
    HOLD_V's 186 m/s, some between v3.1's 120 m/s and it)."""
    g = np.random.default_rng(seed)
    pieces = []
    for f in range(n):
        kind = g.integers(4)
        t1 = g.uniform(-1500.0, 3500.0)
        if kind == 0:
            p = _out_and_back(f, 100 + f, t1, t1 + g.uniform(150.0, 1500.0), v=g.uniform(30.0, 90.0),
                              side=g.uniform(-6000.0, 6000.0), h1=g.uniform(200.0, 900.0), h2=g.uniform(200.0, 900.0),
                              gs2=g.choice([None, 200.0]))
        elif kind == 1:
            p = _circle(f, 100 + f, t1, t1 + g.uniform(300.0, 2500.0), cx=g.uniform(-6000.0, 6000.0),
                        cy=g.uniform(-6000.0, 6000.0), radius=g.uniform(600.0, 3000.0), v=g.uniform(30.0, 80.0))
        else:
            t = np.arange(t1 - g.uniform(100.0, 900.0), t1 + g.uniform(100.0, 900.0), DT)
            v = g.uniform(20.0, 220.0)                           # v3.1.1 4b (4a: 20-140, for v3.1's 120 m/s top)
            p = _track(f, 100 + f, t, v * (t - t1), np.full(t.size, g.uniform(-9000.0, 9000.0)),
                       g.uniform(150.0, 1500.0), v)
        pieces.append(p)
    return _day(*pieces)


@pytest.mark.parametrize("seed", range(6))
def test_null_trials_are_the_test_moved_in_time(seed):
    """A hold-out moved by SHIFTS[q] gets, as luck trial q, exactly the tuples a hold-out at the moved time gets as
    timing matches: the null and the test run through the same candidates and the same rules."""
    S, X, tree = _random_day(seed)
    g = np.random.default_rng(100 + seed)
    spots = []
    for _ in range(4):
        la, lo = geo.offset(LAT, LON, *g.uniform(-3000.0, 3000.0, 2))
        spots.append({"lat": float(la), "lon": float(lo), "elev": 28.0, "rec_start_utc": REC0,
                      "holdout_ids": list(range(25))})
    fly = [_fly(t) for t in g.uniform(-600.0, 3000.0, 25)]
    oks = [{int(q)} for q in g.integers(len(s5.SHIFTS), size=25)]
    moved = [_fly(f["t"] + s5.SHIFTS[next(iter(ok))]) for f, ok in zip(fly, oks)]
    hyps_n, hyps_t = [dict(r) for r in spots], [dict(r) for r in spots]
    _, null, m_n = s5.pass1(hyps_n, fly, oks, S, X, tree)
    timing, _, m_t = s5.pass1(hyps_t, moved, [set()] * len(fly), S, X, tree)
    assert sorted((i, j, row, t, d) for i, j, _q, row, t, d in null) == sorted(timing)
    assert [m["n_hour"] for m in m_n] == [m["n_hour"] for m in m_t]
    assert len(timing) > 0                                            # the days are busy enough to mean something


# ---- v3.1's matches stay ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(8))
def test_every_v31_match_is_still_made(seed):
    """Old tuples are a subset of new ones (exactly, and on (row, heard time +-2 s)); timing-only hold-outs get
    exactly v3.1's tuples, and n_hour (their q) is v3.1's; and v3.1.1 finds passes v3.1 never tested on these days."""
    S, X, tree = _random_day(seed)
    g = np.random.default_rng(200 + seed)
    hyps = []
    fly = [_fly(g.uniform(-300.0, 2700.0), traced=bool(g.integers(4))) for _ in range(30)]
    oks = [set(g.choice(len(s5.SHIFTS), 6, replace=False).tolist()) if f["trace"] else set() for f in fly]
    for _ in range(5):
        de, dn = g.uniform(-4000.0, 4000.0, 2)
        la, lo = geo.offset(LAT, LON, de, dn)
        hyps.append({"lat": float(la), "lon": float(lo), "elev": g.uniform(0.0, 60.0), "rec_start_utc": REC0,
                     "holdout_ids": sorted(g.choice(len(fly), 20, replace=False).tolist())})
    old_t, old_n, old_h = _pass1_v31([dict(r) for r in hyps], fly, oks, S, X, tree)
    new_t, new_n, minima = s5.pass1([dict(r) for r in hyps], fly, oks, S, X, tree)
    assert set(old_t) <= set(new_t) and set(old_n) <= set(new_n)
    heard = lambda x: x[-2] + x[-1] / common.C - REC0
    for o in old_t:
        assert any(n[:3] == o[:3] and abs(heard(n) - heard(o)) <= 2.0 for n in new_t)
    only = lambda ts: sorted(x for x in ts if fly[x[1]]["trace"] is None)
    assert only(new_t) == only(old_t)
    assert [m["n_hour"] for m in minima] == old_h
    assert len(new_t) + len(new_n) > len(old_t) + len(old_n)


# ---- the pitch split sits at the pass being tested ------------------------------------------------------------

def test_cpa_index_takes_the_minimum_nearest_the_matched_sample():
    t = np.arange(0.0, 300.0, 1.0)
    rng = np.minimum(np.hypot(40.0 * (t - 2.0), 900.0), np.hypot(40.0 * (t - 150.0), 1500.0))
    assert int(np.argmin(rng)) == 2                                   # v3.1's centre: the closer, other pass
    assert s5.cpa_index(t, rng, 148.0) == 150 and s5.cpa_index(t, rng, 10.0) == 2
    ends = np.hypot(40.0 * (t + 5.0), 900.0)                          # closest approach just before the slice
    assert s5.cpa_index(t, ends, 100.0) == 0 and s5.cpa_index(t, ends[::-1], 100.0) == t.size - 1   # ends count
    assert s5.cpa_index(t[:1], rng[:1], 5.0) == 0


def _two_passes(rec0, T, v=40.0, d1=900.0, d2=1500.0, h=300.0):
    """1 s samples (afg's Resampled): east past the spot at T - 148 s (d1 north, the closer pass), back west at T
    (d2 north), descending after T. Both passes fall in curve_check's slice (+-(CURVE_HALF + 90) s) around T."""
    obs = geodetic_to_ecef(LAT, LON, 10.0 + 2.0)
    up = obs / np.linalg.norm(obs)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    t = np.arange(T - 400.0, T + 400.0, 1.0)
    t1, tr = T - 148.0, T - 74.0
    x = np.where(t < tr, v * (t - t1), v * (T - t))
    y = np.where(t < tr, d1, d2)
    ecef = obs + x[:, None] * east + y[:, None] * north + h * up
    vx = np.where(t < tr, v, -v)
    vel = vx[:, None] * east + np.where(t > T, -2.0, 0.0)[:, None] * up        # a descent after the tested pass
    R = SimpleNamespace(t=t, ecef=ecef, vel=vel, dt=1.0)
    R.flight_slice = lambda f, ta, tb: (max(0, int(np.ceil(ta - t[0]))), min(t.size, int(np.floor(tb - t[0])) + 1))
    return R, obs


def test_the_pitch_split_is_centred_on_the_pass_being_tested():
    """A power cut at the second pass's closest approach. v3.1 centred the split on the slice's closest sample (the
    first pass, 148 s earlier, outside the trace), so no split fitted and the check failed; v3.1.1 confirms it."""
    T = REC0 + 1000.0
    R, obs = _two_passes(REC0, T)
    a, b = R.flight_slice(0, T - s5.CURVE_HALF - 90, T + s5.CURVE_HALF + 90)
    t_rx, ratio, rng = doppler_from_track(R.t[a:b], R.ecef[a:b], R.vel[a:b], obs, 1.0, common.C)
    k = s5.cpa_index(R.t[a:b], rng, T)
    assert R.t[a + k] == T and R.t[a + int(np.argmin(rng))] == T - 148.0
    th = float(t_rx[k] - REC0)
    tt = np.arange(th - 45.0, th + 45.0, 0.25)
    ff = 120.0 * np.interp(tt + REC0, t_rx, ratio)
    ff = np.where(tt < th, 1.04 * ff, 0.96 * ff)                     # an 8 % pitch drop at closest approach
    h = {"trace": (tt, ff), "f0": 120.0, "rms": 0.2, "t": th}
    r = {"lat": LAT, "lon": LON, "elev": 10.0, "rec_start_utc": REC0}
    rms, step, gate = s5.curve_check(R, {0: (5, R.t[0], R.t[-1])}, 5, T, r, h)
    assert gate and s5.ok_rule(rms, h) and step == pytest.approx(0.96 / 1.04 - 1, abs=0.011)
    old = s5.curve_fits(t_rx, ratio, REC0, h, rng, True)              # k_cpa None: v3.1's centre
    assert old[2] == 0.0 and not s5.ok_rule(old[0], h)
    assert s5.curve_fits(t_rx, ratio, REC0, h, rng, True, k)[0] == rms
