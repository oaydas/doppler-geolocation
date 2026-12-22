"""PR #16 in the v3.2 stack (scorer.py, fastscore.py): the compiled scorer against afg's own, on a synthetic world
(two straight flights, a spectrogram that hears both from one spot, spots around it). Everything is made up.
  - coarse pass: fast and reference give the same finite pattern and totals within 1e-5 (PR #16: 2e-6 measured),
    with no clock, with one clock per spot (modes C and K, some spots outside their clock), and with one event (K);
  - reference is afg's score_point called spot by spot, bit for bit (the v3.1.1 numbers);
  - the fine pass (afg's score_candidates in v3.1's four groups, threads with the compiled score_point) gives the
    same hypotheses in the same order, and afg's score_point is put back afterwards;
  - the settings: STEP4_MODE, the cfg check, v3.1's grouping, STEP4_PRUNE refused when frozen;
  - golden.py close: the tolerance compare."""
import types

import numpy as np
import pytest
import step4_score as s4
from conftest import US

import scorer

from afg import scoring as afg_scoring
from afg.geo import geodetic_to_ecef, offset_latlon
from afg.scoring import CurveModel, make_cfg, score_candidates
from afg.search import CAND_DTYPE
from afg.tracks import Resampled

pytest.importorskip("numba")

LAT0, LON0, GROUND = 39.10, -94.60, 250.0
T0 = 1.79e9
REC0 = T0 + 100.0                       # UTC of recording t = 0


def _fl():
    """Two straight level flights (afg Flights stand-in), 4 s samples, heard closest near recording 200 s and
    420 s from (LAT0, LON0)."""
    rows = []
    for fid, (hdg, v, alt, tc, east, north) in enumerate(((60.0, 70.0, 700.0, 300.0, 0.0, 800.0),
                                                         (200.0, 55.0, 500.0, 520.0, -600.0, 0.0))):
        t = T0 + np.arange(0.0, 900.0, 4.0)
        s = (t - (T0 + tc)) * v
        h = np.radians(hdg)
        la, lo = offset_latlon(LAT0, LON0, east + s * np.sin(h), north + s * np.cos(h))
        rows.append((np.full(t.size, fid), t, la, lo, np.full(t.size, GROUND + alt), np.full(t.size, v),
                     np.full(t.size, hdg)))
    cat = [np.concatenate(x) for x in zip(*rows)]
    return types.SimpleNamespace(fid=cat[0], t=cat[1], lat=cat[2], lon=cat[3], h=cat[4], gs=cat[5], trk=cat[6],
                                 vr=np.zeros(cat[0].size))


@pytest.fixture(scope="module")
def world():
    R = Resampled(_fl(), dt=1.0)
    model = CurveModel(R, 343.0)
    obs = geodetic_to_ecef(LAT0, LON0, GROUND + 2.0)
    f0 = (110.0, 145.0)
    tt = np.arange(0.0, 700.0, 0.5)
    ff = np.arange(40.0, 400.0, 0.5)
    W = np.random.default_rng(3).gamma(2.0, 1.5, (ff.size, tt.size)).astype(np.float32)
    evs = []
    for fid, f in enumerate(f0):
        tc = R.t[R.flight_slice(fid)[0]] + (300.0 if fid == 0 else 520.0)
        cu = model.curve(fid, obs, tc, 300.0)
        fr = np.interp(tt + REC0, cu["t_rx"], f * cu["ratio"], left=np.nan, right=np.nan)
        for h in (1, 2):
            ok = np.isfinite(fr)
            fi = np.clip(np.round((h * fr[ok] - ff[0]) / 0.5).astype(int), 0, ff.size - 1)
            W[fi, np.flatnonzero(ok)] += 18.0
        evs.append({"t_rec": float(cu["t_cpa_rx"] - REC0), "f0": f, "t_tol": 3.0})
    spec = {"t": tt, "f": ff, "W": W}
    e, n = np.meshgrid(np.arange(-4, 5) * 400.0, np.arange(-4, 5) * 400.0)
    la, lo = offset_latlon(LAT0, LON0, e.ravel(), n.ravel())
    cand = np.zeros(la.size * 2, CAND_DTYPE)              # the grid twice: as pair 0 and pair 1
    cand["node_id"] = np.arange(cand.size)
    cand["lat"], cand["lon"], cand["elev"] = np.r_[la, la], np.r_[lo, lo], GROUND
    cand["fid1"], cand["fid2"] = 0, 1
    cand["t1_cpa"] = R.t[R.flight_slice(0)[0]] + 300.0
    cand["t2_cpa"] = R.t[R.flight_slice(1)[0]] + 520.0
    cand["t2_cpa"][la.size:] += 1.0                       # another "pair" (another t2 key)
    return {"R": R, "model": model, "spec": spec, "evs": evs, "cand": cand,
            "cfg": make_cfg(False, 60.0, 4.0, 0.08, (1, 2))}


def _both(monkeypatch, fn):
    monkeypatch.setattr(scorer, "MODE", "reference")
    ref = fn()
    monkeypatch.setattr(scorer, "MODE", "fast")
    return ref, fn()


def _close(a, b, rtol=1e-5):
    a, b = np.asarray(a), np.asarray(b)
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    ok = np.isfinite(a)
    assert np.allclose(a[ok], b[ok], rtol=rtol, atol=1e-9), np.max(np.abs(a[ok] - b[ok]))


def test_coarse_fast_equals_reference_without_a_clock(world, monkeypatch):
    w = world
    ref, fast = _both(monkeypatch, lambda: scorer.coarse(w["model"], w["spec"], w["evs"], w["cand"], [w["cfg"]]))
    assert np.isfinite(ref).sum() > 100
    _close(ref, fast)
    assert np.argmax(ref) == np.argmax(fast)


def test_reference_is_afgs_score_point_bit_for_bit(world, monkeypatch):
    """The v3.1.1 numbers: the old worker loop, score_point spot by spot."""
    w = world
    monkeypatch.setattr(scorer, "MODE", "reference")
    got = scorer.coarse(w["model"], w["spec"], w["evs"], w["cand"], [w["cfg"]], idx=np.arange(0, 162, 7))
    want = []
    for c in w["cand"][np.arange(0, 162, 7)]:
        obs = geodetic_to_ecef(c["lat"], c["lon"], c["elev"] + 2.0)
        r = afg_scoring.score_point(w["model"], w["spec"], w["evs"], obs, [c["fid1"], c["fid2"]],
                                    [c["t1_cpa"], c["t2_cpa"]], w["cfg"])
        want.append(-np.inf if r is None else r["total"])
    assert np.array_equal(got, np.array(want))


def test_coarse_with_a_clock_per_spot(world, monkeypatch):
    """Modes C and K: each spot its window's clock. A clock far from every spot's start leaves it -inf in both
    scorers; a wide one scores it; a narrow one (1 s) keeps only the shifts near its start."""
    w = world
    starts = []
    for c in w["cand"][:3]:
        obs = geodetic_to_ecef(c["lat"], c["lon"], c["elev"] + 2.0)
        r = afg_scoring.score_point(w["model"], w["spec"], w["evs"], obs, [c["fid1"], c["fid2"]],
                                    [c["t1_cpa"], c["t2_cpa"]], w["cfg"])
        starts.append(r["rec_start_utc"])
    cfgs = [dict(w["cfg"], clock=(REC0, 30.0)), dict(w["cfg"], clock=(REC0 + 5000.0, 10.0)),
            dict(w["cfg"], clock=(starts[0] + 1.0, 1.0)), w["cfg"]]
    idx = np.arange(len(w["cand"])) % 4
    ref, fast = _both(monkeypatch, lambda: scorer.coarse(w["model"], w["spec"], w["evs"], w["cand"], cfgs, idx))
    _close(ref, fast)
    assert not np.isfinite(ref[idx == 1]).any()          # every start is far outside that clock
    assert np.isfinite(ref[idx == 0]).any() and np.isfinite(ref[idx == 3]).any()


def test_coarse_one_event_mode_k(world, monkeypatch):
    w = world
    cand = w["cand"].copy()
    cand["fid2"], cand["t2_cpa"] = -1, np.nan
    evs = w["evs"][:1]
    cfgs = [dict(w["cfg"], clock=(REC0, 3.0 + 4.0)), dict(w["cfg"], clock=(REC0 - 600.0, 7.0))]
    idx = np.arange(len(cand)) % 2
    ref, fast = _both(monkeypatch, lambda: scorer.coarse(w["model"], w["spec"], evs, cand, cfgs, idx, nev=1))
    _close(ref, fast)
    assert np.isfinite(ref[idx == 0]).any() and not np.isfinite(ref[idx == 1]).any()


def test_coarse_refuses_cfgs_that_differ_beyond_the_clock(world, monkeypatch):
    w = world
    monkeypatch.setattr(scorer, "MODE", "fast")
    other = make_cfg(False, 60.0, 4.0, 0.006, (1, 2))
    with pytest.raises(ValueError, match="only in their clock"):
        scorer.coarse(w["model"], w["spec"], w["evs"], w["cand"], [w["cfg"], other], np.zeros(len(w["cand"]), int))
    assert scorer.coarse(w["model"], w["spec"], w["evs"], w["cand"], [w["cfg"]], idx=[]).size == 0


class _Flat:
    def sample(self, lat, lon):
        return np.full(np.shape(lat), GROUND)


def test_fine_pass_same_hypotheses_and_afg_restored(world, monkeypatch):
    w = world
    pi = np.r_[np.zeros(81, int), np.ones(81, int)]
    groups = [(g, None) for g in scorer.groups(np.array([0, 1]))]

    def run(item):
        sub = w["cand"][np.isin(pi, item[0])]
        return score_candidates(sub, w["R"], w["spec"], w["evs"], _Flat(), 343.0, 2.0, len(item[0]), 4, 100.0, 1,
                                None, (1, 2), "joint", 60.0, 4.0, 0.08)[0]
    monkeypatch.setattr(scorer, "WORKERS", 2)
    ref, fast = _both(monkeypatch, lambda: sorted(scorer.fine(groups, run), key=lambda r: -r["total"]))
    assert afg_scoring.score_point is scorer.AFG_SCORE_POINT
    assert len(ref) == len(fast) > 0
    for a, b in zip(ref, fast):
        assert (a["lat"], a["lon"], a["delta"], a["scales"], a["fid1"], a["fid2"]) == \
               (b["lat"], b["lon"], b["delta"], b["scales"], b["fid1"], b["fid2"])
        assert abs(a["total"] - b["total"]) <= 1e-5 * abs(a["total"])


def test_fine_restores_afg_score_point_after_an_error(monkeypatch):
    monkeypatch.setattr(scorer, "MODE", "fast")

    def boom(item):
        assert afg_scoring.score_point is not scorer.AFG_SCORE_POINT        # the compiled one during the pass
        raise RuntimeError("x")
    with pytest.raises(RuntimeError):
        scorer.fine([1], boom)
    assert afg_scoring.score_point is scorer.AFG_SCORE_POINT


def test_groups_are_v31s_whatever_the_threads(monkeypatch):
    top = np.arange(10)
    want = [g for g in np.array_split(top, 4) if g.size]
    for n in (1, 2, 8):
        monkeypatch.setattr(scorer, "WORKERS", n)
        assert [list(g) for g in scorer.groups(top)] == [list(g) for g in want]
    assert [list(g) for g in scorer.groups(np.arange(2))] == [[0], [1]]


def test_mode_setting(monkeypatch):
    assert scorer.mode_of({}) == ("fast", None)
    assert scorer.mode_of({"STEP4_MODE": "reference"}) == ("reference", None)
    with pytest.raises(SystemExit):
        scorer.mode_of({"STEP4_MODE": "turbo"})
    import builtins
    real = builtins.__import__

    def no_numba(name, *a, **k):
        if name == "numba":
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_numba)
    m, note = scorer.mode_of({})
    assert m == "reference" and "numba" in note


def test_step4_fine_groups_match_v31():
    import step4_score
    top = np.array([5, 3, 9, 1, 7, 2])
    assert [(list(g), c) for g, c in step4_score.fine_groups(top)] == \
           [(list(g), None) for g in np.array_split(top, 4) if g.size]
    clocks = [(1.0, 5.0), (2.0, 5.0)]
    pc = np.zeros(10, int)
    pc[[3, 1]] = 1
    got = step4_score.fine_groups(top, clocks, pc)
    want = [(list(g), ck) for k, ck in enumerate(clocks) for g in np.array_split(top[pc[top] == k], 4) if g.size]
    assert [(list(g), c) for g, c in got] == want


def test_step4_prune_is_a_frozen_override():
    from common import frozen_overrides
    assert frozen_overrides({"STEP4_PRUNE": "500", "STEP4_MODE": "reference", "STEP4_WORKERS": "2"}) == \
        ["STEP4_PRUNE"]
    text = (US / "run.sh").read_text()
    assert "^STEP4_PRUNE$" in text


def test_golden_close():
    import sys
    sys.path.insert(0, str(US / "dev"))
    import golden
    a = {"total": 20.000001, "n": 3, "s": "x", "l": [1.0, 2.0]}
    assert golden.close_values(a, dict(a, total=20.00003), 1e-5, 1e-9) == []
    assert golden.close_values(a, dict(a, total=20.01), 1e-5, 1e-9)
    assert golden.close_values(a, dict(a, n=4), 1e-5, 1e-9)                # integers exact
    assert golden.close_values(a, dict(a, l=[2.0, 1.0]), 1e-5, 1e-9)       # order exact
    assert golden.close_text("VERDICT: located, p 0.012345", "VERDICT: located, p 0.012345", 1e-5, 1e-9)
    assert golden.close_text("  finalist 1 score 20.000001", "  finalist 1 score 20.000002", 1e-5, 1e-9)
    assert not golden.close_text("  finalist 1 score 20.0", "  finalist 2 score 20.0", 1e-5, 1e-9)
    assert not golden.close_text("VERDICT: located", "VERDICT: ambiguous", 1e-5, 1e-9)


def test_golden_close_compares_coordinates_and_times_absolutely():
    """5e review: one relative tolerance let an hour of start time (1e-5 x 1.8e9 s) and tens of metres pass."""
    import sys
    sys.path.insert(0, str(US / "dev"))
    import golden
    a = {"rec_start_utc": 1.795e9, "lat": 40.7, "lon": -73.5, "total": 20.0, "t_cpa_rx": 300.0}
    assert golden.close_values(a, dict(a, total=20.00003), 1e-5, 1e-9) == []
    assert golden.close_values(a, dict(a, rec_start_utc=1.795e9 + 3600), 1e-5, 1e-9)
    assert golden.close_values(a, dict(a, rec_start_utc=1.795e9 + 1e-4), 1e-5, 1e-9) == []
    assert golden.close_values(a, dict(a, lat=40.70035), 1e-5, 1e-9)
    assert golden.close_values(a, dict(a, t_cpa_rx=300.01), 1e-5, 1e-9)
    assert golden.close_values({"finalists": [{"lat": 1.0}]}, {"finalists": [{"lat": 1.000001}]}, 1e-5, 1e-9)
    assert golden.kind("hold_lat") == "coord" and golden.kind("clock_offset_s") == "time"
    assert golden.kind("p_luck") == "value"
    assert not golden.close_text("  finalist 40.70000, -73.50000", "  finalist 40.70035, -73.50060")
    assert golden.close_text("p_luck 0.0005", "p_luck 0.0006")              # a rounding edge: one unit
    assert not golden.close_text("p_luck 0.0005", "p_luck 0.0007")


def test_golden_close_covers_the_kc_folders(tmp_path):
    """5e review: close compared mode A's work folder only, while kt_score runs on the compiled scorer too."""
    import json
    import sys
    sys.path.insert(0, str(US / "dev"))
    import golden
    for side, p in (("A", 0.001), ("B", 0.9)):
        rd = tmp_path / side / "runs" / "X" / "k3"
        (rd / "walk" / "us" / "rec1" / "K-0123456789ab").mkdir(parents=True)
        (rd / "run.json").write_text(json.dumps({"clip": "X", "mode": "k3", "name": "rec1", "status": "done"}))
        (rd / "walk" / "us" / "rec1" / "K-0123456789ab" / "result_k.json").write_text(json.dumps({"p_luck": p}))
    diffs, n = golden.close_dev_outs(tmp_path / "A", tmp_path / "B", 1e-5, 1e-9)
    assert n == 1 and any("K-<tag>" in d and "result_k.json" in d for d in diffs), diffs
    (tmp_path / "B" / "runs" / "X" / "k3" / "walk" / "us" / "rec1" / "K-0123456789ab" / "result_k.json").write_text(
        json.dumps({"p_luck": 0.001}))
    assert golden.close_dev_outs(tmp_path / "A", tmp_path / "B", 1e-5, 1e-9)[0] == []


def test_only_the_pieces_in_use_are_resampled(world):
    """step4_score.resampled (v3.3): the pieces asked for, block by block, with the very values and slices of afg's
    Resampled over everything."""
    fl = _fl()
    n = fl.fid.size
    three = types.SimpleNamespace(**{k: np.concatenate([getattr(fl, k)] * 3) for k in s4.RAW})
    three.fid = np.concatenate([fl.fid, fl.fid + 2, fl.fid + 4])
    three.t = three.t + np.repeat([0.0, 5000.0, 9000.3], n)
    whole = Resampled(three, dt=1.0)
    for block in (1, 2, 2000):
        some = s4.resampled(three, [5, 1, 2, 1], block=block)
        assert sorted(some._first) == [1, 2, 5]
        assert some.n == sum(whole._last[f] - whole._first[f] + 1 for f in (1, 2, 5))
        for f in (1, 2, 5):
            t0 = whole.t[whole._first[f]]
            for span in ((None, None), (t0 + 100.4, t0 + 200.0), (t0 - 50.0, t0 + 1e6)):
                (a, b), (c, d) = some.flight_slice(f, *span), whole.flight_slice(f, *span)
                assert b - a == d - c > 0
                for k in ("t", "ecef", "vel", "ve", "vn"):
                    np.testing.assert_array_equal(getattr(some, k)[a:b], getattr(whole, k)[c:d])
        assert some.flight_slice(0) == (0, 0)
