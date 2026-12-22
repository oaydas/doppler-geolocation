"""v3.2 PR-2: the diagnostics sidecars' helpers (diagnostics.py), and that writing them changes no result."""
import json
from pathlib import Path
from types import SimpleNamespace

import golden
import numpy as np
import pytest
import step2_pairs as s2
import step5_holdout as s5

import common

from afg.geo import geodetic_to_ecef
from afg.physics import doppler_from_track, doppler_linear

from diagnostics import (
    CrossingCells,
    candidate_rows,
    clean,
    far_crossings,
    gate_label,
    gate_summary,
    gated_fraction,
    guarded,
    minima_per_piece,
    range_minima,
    read_trace_csv,
    trace_end_slopes,
)


def test_clean_makes_strict_json():
    obj = {"a": np.float64(np.nan), "b": [np.inf, -np.inf, 1.5], "c": np.int32(3), "d": np.bool_(True),
           "e": np.arange(3), "f": (1, "x"), 2: None}
    out = clean(obj)
    assert out == {"a": None, "b": [None, None, 1.5], "c": 3, "d": True, "e": [0, 1, 2], "f": [1, "x"], "2": None}
    assert type(out["c"]) is int and type(out["d"]) is bool
    json.dumps(out, allow_nan=False)


# ---- picker: trace end slopes and gated share -----------------------------------------------------------------

F0, V, D, TC = 120.0, 60.0, 800.0, 500.0


def _model(t):
    return doppler_linear(t, F0, V, D, TC, 343.0)


def _csv(path, t, f):
    with open(path, "w") as fh:
        fh.write("# win_s=1.0 hop_s=0.2 spec=x\nt,f,snr_db\n" + "".join(f"{a:.3f},{b:.4f},9.0\n" for a, b in zip(t, f)))
    return path


def test_read_trace_csv_reads_what_the_picker_counts(tmp_path):
    t = np.arange(400.0, 600.0, 0.2)
    tt, ff = read_trace_csv(_csv(tmp_path / "c.csv", t, _model(t)))
    assert tt.size == t.size and np.allclose(tt, t) and np.allclose(ff, _model(t), atol=1e-4)
    (tmp_path / "e.csv").write_text("# empty\nt,f,snr_db\n")
    assert read_trace_csv(tmp_path / "e.csv")[0].size == 0


def test_end_slopes_of_a_clean_trace_match_the_fit():
    t = np.arange(400.0, 600.0, 0.2)
    s = trace_end_slopes(t, _model(t), _model)
    for side, (a, b) in (("start", (400.0, 410.0)), ("end", (590.0, 600.0))):
        d = s[side]
        assert d["t0"] == pytest.approx(a, abs=0.25) and d["t1"] == pytest.approx(b, abs=0.25)
        assert d["n"] == 50 or d["n"] == 51
        assert d["slope_hz_s"] == pytest.approx(d["fit_slope_hz_s"], rel=1e-9)
        assert -0.2 < d["slope_hz_s"] < 0                 # far from closest approach the pitch barely falls


def test_end_slopes_see_a_trace_cut_near_closest_approach():
    t = np.arange(400.0, TC + 5.0, 0.2)                   # the box ends 5 s after closest approach (TS01's E2)
    s = trace_end_slopes(t, _model(t), _model)
    steep = (_model(TC + 1) - _model(TC - 1)) / 2
    assert s["end"]["slope_hz_s"] < 0.5 * steep < 0      # steeply falling where it stops
    assert abs(s["start"]["slope_hz_s"]) < 0.1 * abs(s["end"]["slope_hz_s"])


def test_end_slopes_need_points():
    assert trace_end_slopes(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == {"start": None, "end": None}
    t = np.array([0.0, 0.2, 0.4, 0.6, 50.0, 100.0, 100.2, 100.4, 100.6, 100.8])
    s = trace_end_slopes(t, 2 * t)
    assert s["start"] is None and s["end"]["slope_hz_s"] == pytest.approx(2.0) and s["end"]["fit_slope_hz_s"] is None


def test_gated_fraction():
    spec = {"t": np.arange(0.0, 100.0, 0.2), "gated": np.zeros(500, bool)}
    spec["gated"][50:100] = True                          # 10-20 s gated
    assert gated_fraction(spec, 10.0, 19.9) == 1.0
    assert gated_fraction(spec, 0.0, 40.0) == pytest.approx(50 / 201)
    assert gated_fraction(spec, 200.0, 300.0) is None
    assert gated_fraction({"t": spec["t"]}, 0.0, 10.0) is None
    assert gated_fraction(None, 0.0, 10.0) is None


# ---- step 2: crossings beyond the scoring grid ----------------------------------------------------------------

def test_far_crossings_counts_a_second_meeting_beyond_1_6_km():
    lat0, lon0 = 40.0, -73.0
    dlat = 1000.0 / 6371000.0 * 180 / np.pi                # 1 km north
    keys = np.array([[1, 2], [3, 4], [5, 6]])
    fa = np.array([1, 1, 1, 3, 3, 5])
    fb = np.array([2, 2, 2, 4, 4, 6])
    lat = np.array([lat0, lat0 + 0.1 * dlat, lat0 + 2.0 * dlat, lat0, lat0 + 1.5 * dlat, lat0])
    lon = np.full(6, lon0)
    t = np.array([100.0, 104.0, 400.0, 100.0, 900.0, 5.0])
    count, far, out, dt = far_crossings(fa, fb, lat, lon, keys, [lat0] * 3, [lon0] * 3, 1600.0, t,
                                        [100.0, 100.0, 5.0])
    assert count.tolist() == [3, 2, 1]
    assert far == pytest.approx([2000.0, 1500.0, 0.0], abs=0.5)
    assert out.tolist() == [True, False, False]
    assert dt.tolist() == [300.0, 0.0, 0.0]               # only crossings beyond 1.6 km count for the time apart
    assert far_crossings(fa, fb, lat, lon, keys, [lat0] * 3, [lon0] * 3, 1600.0)[3].tolist() == [0, 0, 0]
    c0, f0, o0, d0 = far_crossings([], [], [], [], keys, [lat0] * 3, [lon0] * 3, 1600.0)
    assert c0.tolist() == [0, 0, 0] and f0.tolist() == [0, 0, 0] and d0.tolist() == [0, 0, 0] and not o0.any()


def test_far_crossings_uses_the_grid_square_and_the_strip_band():
    lat0, lon0 = 40.0, -73.0
    dlat = 1000.0 / 6371000.0 * 180 / np.pi
    dlon = dlat / np.cos(np.radians(lat0))
    keys = np.array([[1, 2], [3, 4], [5, 6]])
    # pair 1: a crossing 1.5 km north and 1.5 km east (2.1 km away, but inside the square grid); pair 2: a strip
    # running north with half-length 2 km, a crossing 2.3 km north (inside its band) and pair 3 the same strip
    # with a crossing 1 km east of it (outside the +-800 m across)
    fa, fb = np.array([1, 3, 5]), np.array([2, 4, 6])
    lat = lat0 + np.array([1.5, 2.3, 0.0]) * dlat
    lon = lon0 + np.array([1.5, 0.0, 1.0]) * dlon
    reach = np.array([1600.0, 2400.0, 2400.0])
    across = np.array([1600.0, 800.0, 800.0])
    _, far, out, _ = far_crossings(fa, fb, lat, lon, keys, [lat0] * 3, [lon0] * 3, reach, axis_e=[1.0, 0.0, 0.0],
                                   axis_n=[0.0, 1.0, 1.0], reach_across=across)
    assert far[0] > 1600.0 and out.tolist() == [False, False, True]
    assert far_crossings(fa, fb, lat, lon, keys, [lat0] * 3, [lon0] * 3, 1600.0)[2].tolist() == [False, True, False]


def test_crossing_cells_keep_counts_and_time_ends():
    rng = np.random.default_rng(3)
    n = 5000
    fa, fb = rng.integers(0, 4, n), rng.integers(10, 12, n)
    lat, lon = 40.0 + rng.uniform(0, 0.02, n), -73.0 + rng.uniform(0, 0.02, n)
    t = rng.uniform(0, 1000, n)
    cells = CrossingCells(compact_at=500)
    for s in range(0, n, 700):                           # chunks, compacted on the way
        assert cells.add(fa[s:s + 700], fb[s:s + 700], lat[s:s + 700], lon[s:s + 700], t[s:s + 700]) is True
    assert cells.add([], [], [], [], []) is True
    ca, cb, clat, clon, cn, lo, hi = cells.arrays()
    assert cn.sum() == n and not cells.incomplete
    assert len(np.unique(np.column_stack([ca, cb, clat, clon]), axis=0)) == ca.size   # one row per cell
    assert np.abs(clat - 40.01).max() <= 0.011 and lo.min() == t.min() and hi.max() == t.max()
    for k in range(4):                                    # each pair's earliest and latest time survive
        m, mc = (fa == k) & (fb == 10), (ca == k) & (cb == 10)
        assert cn[mc].sum() == m.sum() and lo[mc].min() == t[m].min() and hi[mc].max() == t[m].max()
    small = CrossingCells(max_cells=10, compact_at=1)
    small.add(fa, fb, lat, lon, t)
    assert small.incomplete and small.add(fa, fb, lat, lon, t) is True
    assert small.arrays()[4].sum() == n                   # nothing more was taken in
    assert CrossingCells().arrays()[0].size == 0


def test_write_pairs_diag(tmp_path):
    dlat = 1000.0 / 6371000.0 * 180 / np.pi
    keys = np.array([[0, 1], [2, 3]])
    v = np.zeros((2, 11))
    v[:, 1], v[:, 2] = 40.0, -73.0
    v[:, 3] = 500.0                                       # plane A's time at the kept crossing
    v[1, 8] = 300.0                                       # the second pair is a strip running north
    v[1, 10] = 1.0
    cells = CrossingCells()
    cells.add([0, 2], [1, 3], [40.0, 40.0], [-73.0, -73.0], [500.0, 500.0])
    # pair 0: a crossing 3 km north, 5 min later; pair 1 (the strip): 0.6 km north, inside its band of
    # +-(300 + 400) m, and 1.0 km north, outside it
    cells.add([0, 2, 2], [1, 3, 3], [40.0 + 3 * dlat, 40.0 + 0.6 * dlat, 40.0 + 1.0 * dlat], [-73.0] * 3,
              [800.0, 520.0, 530.0])
    s2.write_pairs_diag(keys, v, cells, tmp_path / "pairs_diag.json")
    d = json.loads((tmp_path / "pairs_diag.json").read_text())
    assert d["far_m"] == common.NODE_HALF * common.NODE_STEP == 1600.0 and d["incomplete"] is False
    assert d["pairs"] == 2 and d["valid_crossings"] == 5 and d["pairs_with_several_crossings"] == 2
    assert d["pairs_with_a_crossing_beyond_reach"] == 2 and d["of_which_crossing_pairs"] == 1
    assert d["of_which_strips"] == 1 and d["of_which_another_meeting"] == 1 and d["another_meeting_s"] == 120.0
    assert d["largest"][0][:2] == [0, 2] and d["largest"][0][2] == pytest.approx(3.0, abs=0.2)   # cell centres
    assert d["largest"][0][3:] == [300.0, False]
    assert d["largest"][1][:2] == [1, 3] and d["largest"][1][3:] == [30.0, True]
    s2.write_pairs_diag(np.zeros((0, 2), np.int64), np.zeros((0, 11)), CrossingCells(), tmp_path / "empty.json")
    e = json.loads((tmp_path / "empty.json").read_text())
    assert e["pairs"] == 0 and e["pairs_with_a_crossing_beyond_reach"] == 0 and e["largest"] == []


# ---- step 5: range minima, the power gate's criteria, the sidecar ----------------------------------------------

def _circuits():
    """Two pieces as common.resample lays them out (consecutive samples): piece 0 flies past the microphone twice
    (a circuit), piece 1 ends while still closing in (a track end)."""
    t = np.arange(0.0, 400.0, 4.0)
    x0 = 1000.0 * np.cos(2 * np.pi * t / 200.0) + 1500.0    # nearest at t = 100 and 300
    p0 = np.column_stack([x0, np.full(t.size, 200.0), np.zeros(t.size)])
    p1 = np.column_stack([np.linspace(5000.0, 800.0, 30), np.zeros(30), np.zeros(30)])
    X = np.vstack([p0, p1])
    fid = np.concatenate([np.zeros(t.size, int), np.ones(30, int)])
    return X, fid, np.concatenate([t, np.arange(30) * 4.0])


def test_range_minima_finds_each_pass_and_track_ends():
    X, fid, _ = _circuits()
    o = np.zeros(3)
    idx = np.flatnonzero(np.linalg.norm(X - o, axis=1) <= 10000.0)
    rng = np.linalg.norm(X[idx] - o, axis=1)
    is_min, edge = range_minima(X, fid, idx, rng, o)
    mins = idx[is_min]
    assert np.count_nonzero(fid[mins] == 0) == 2 and np.count_nonzero(fid[mins] == 1) == 1
    assert edge[is_min].tolist() == [False, False, True]
    # the same samples in another order, and a ball that leaves some out, give the same minima
    perm = np.random.default_rng(1).permutation(idx.size)
    m2, e2 = range_minima(X, fid, idx[perm], rng[perm], o)
    assert sorted(idx[perm][m2]) == sorted(mins) and sorted(idx[perm][e2]) == sorted(idx[edge])
    near = idx[rng < 1500.0]
    m3, _ = range_minima(X, fid, near, np.linalg.norm(X[near] - o, axis=1), o)
    assert sorted(near[m3]) == sorted(mins)


def test_minima_per_piece():
    rows = minima_per_piece([7, 7, 7, 3, 3, 9], [1, 1, 0, 1, 0, 1], [0, 0, 0, 1, 0, 0], [1, 1, 1, 1, 1, 0],
                            [1, 0, 1, 1, 1, 1])
    assert rows == [[3, 1, 1, 1], [7, 2, 0, 1]]           # piece 9's minimum is outside the window
    assert minima_per_piece([1], [0], [0], [1], [1]) == []


def _track(vz_before, vz_after, gs=50.0, n=121):
    t = np.arange(n, dtype=float) - 60.0
    vel = np.zeros((n, 3))
    vel[:, 0] = gs
    vel[:, 2] = np.where(t < 0, vz_before, vz_after)
    return SimpleNamespace(t=t, vel=vel)


OBS = np.array([0.0, 0.0, 6.37e6])


@pytest.mark.parametrize("vzb,vza,gs,v,a", [(0.0, -1.5, 50.0, 50.0, 0), (0.0, -1.4, 50.0, 50.0, 0),
                                             (0.0, 0.0, 40.0, 50.0, 0), (0.0, 0.0, 41.0, 50.0, 0),
                                             (0.0, -3.0, 30.0, 50.0, 0), (0.0, 0.0, 10.0, None, 0),
                                             (0.0, -3.0, 50.0, 50.0, 56), (0.0, -3.0, 50.0, 50.0, 55)])
def test_power_gate_why_agrees_with_power_gate(vzb, vza, gs, v, a):
    R, h = _track(vzb, vza, gs), {"v": v}
    why = s5.power_gate_why(R, a, 121, OBS, 0.0, h)
    assert s5.power_gate(R, a, 121, OBS, 0.0, h) == (why["samples_ok"] and (why["vz_open"] or why["speed_open"]))


def test_power_gate_why_names_each_criterion():
    lab = lambda *x: gate_label(s5.power_gate_why(_track(*x[:3]), x[3], 121, OBS, 0.0, {"v": 50.0}))
    assert lab(0.0, -1.5, 50.0, 0) == "vz"
    assert lab(0.0, 0.0, 40.0, 0) == "speed"
    assert lab(0.0, -2.0, 30.0, 0) == "vz+speed"
    assert lab(0.0, 0.0, 50.0, 0) == "closed"
    assert lab(0.0, -3.0, 50.0, 56) == "short"
    assert gate_label({}) is None
    why = s5.power_gate_why(_track(0.0, -2.0, 40.0), 0, 121, OBS, 0.0, {"v": 50.0})
    assert why["dvz"] == pytest.approx(-2.0) and why["v_ratio"] == pytest.approx(1.25, rel=2e-3)   # 3-D speed


def test_gate_summary_counts_confirmations_only():
    rows = [{"ok": True, "rms_hz": 0.5, "gate": "closed", "pitch_step": 0.0, "ok_without_speed": True},
            {"ok": True, "rms_hz": 0.6, "gate": "speed", "pitch_step": -0.1, "ok_without_speed": False},
            {"ok": True, "rms_hz": 0.6, "gate": "speed", "pitch_step": -0.1, "ok_without_speed": True},
            {"ok": True, "rms_hz": 0.7, "gate": "vz", "pitch_step": 0.12, "ok_without_speed": True},
            {"ok": True, "rms_hz": None, "timing_only": True},
            {"ok": False, "rms_hz": 9.0, "gate": "speed", "pitch_step": 0.1, "ok_without_speed": False}]
    g = gate_summary(rows)
    assert g["confirmations"] == 5 and g["timing_only"] == 1
    assert (g["closed"], g["speed"], g["vz"], g["vz+speed"], g["short"]) == (1, 2, 1, 0, 0)
    assert g["with_pitch_step"] == 3 and g["only_by_speed_gate"] == 1


def _resampled(lat, lon, elev, t_cpa=1000.0, v=50.0, d=1200.0, h=300.0):
    """One straight flight past the spot at 1 s samples, as afg's Resampled holds it (flight 0)."""
    obs = geodetic_to_ecef(lat, lon, elev + 2.0)
    up = obs / np.linalg.norm(obs)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    t = np.arange(t_cpa - 400.0, t_cpa + 400.0, 1.0)
    x = v * (t - t_cpa)
    ecef = obs + x[:, None] * east + d * north + h * up
    vel = np.tile(v * east, (t.size, 1)) + np.where(t[:, None] > t_cpa, -2.0, 0.0) * up   # a descent after CPA
    R = SimpleNamespace(t=t, ecef=ecef, vel=vel, dt=1.0)
    R.flight_slice = lambda f, ta, tb: (max(0, int(np.ceil(ta - t[0]))), min(t.size, int(np.floor(tb - t[0])) + 1))
    return R


def test_curve_check_gives_the_same_answer_with_diagnostics(monkeypatch, capsys):
    lat, lon, elev, rec0 = 40.0, -73.0, 10.0, 946728000.0
    R = _resampled(lat, lon, elev, t_cpa=rec0 + 1000.0)
    obs = geodetic_to_ecef(lat, lon, elev + 2.0)
    t_rx, ratio, rng = doppler_from_track(R.t, R.ecef, R.vel, obs, 1.0, common.C)
    th = float(t_rx[np.argmin(rng)] - rec0)
    tt = np.arange(th - s5.CURVE_HALF, th + s5.CURVE_HALF, 0.25)
    ff = 1.05 * 120.0 * np.interp(tt + rec0, t_rx, ratio)
    ff = np.where(tt < th, ff, ff * 0.92)                 # a power cut at closest approach
    h = {"trace": (tt, ff), "f0": 120.0, "rms": 0.2, "t": th, "v": 50.0}
    r = {"lat": lat, "lon": lon, "elev": elev, "rec_start_utc": rec0}
    owner = {0: (5, R.t[0], R.t[-1])}
    te = rec0 + 1000.0
    plain = s5.curve_check(R, owner, 5, te, r, h)
    d = {}
    assert s5.curve_check(R, owner, 5, te, r, h, d) == plain
    assert plain[2] is True and plain[1] != 0.0 and s5.ok_rule(plain[0], h)
    assert gate_label(d) == "vz" and d["dvz"] == pytest.approx(-2.0, abs=1e-6)
    assert d["rms_one_pitch"] > plain[0] and not s5.ok_rule(d["rms_one_pitch"], h)
    assert d["rms_one_pitch_min"] == d["rms_one_pitch"]
    assert d["rms_without_speed_min"] == plain[0]          # the climb-rate criterion opens the gate on its own
    assert s5.curve_check(R, owner, 6, te, r, h, d) == (np.inf, 0.0, False)        # no piece of that row
    monkeypatch.setattr(s5, "power_gate_why", lambda *x: 1 / 0)                     # a diagnostics bug
    d2 = {}
    assert s5.curve_check(R, owner, 5, te, r, h, d2) == plain and d2 == {}
    assert "diagnostics skipped: holdout_diag: ZeroDivisionError" in capsys.readouterr().err


def test_gate_diag_takes_the_best_piece_without_the_speed_criterion(monkeypatch):
    """Two pieces of one plane: the first wins with a pitch step through a gate only the speed criterion opens, the
    second confirms with one pitch. Without the speed criterion the plane still confirms (through the second)."""
    h = {"rms": 0.2}
    open_by = {"speed": {"samples_ok": True, "vz_open": False, "speed_open": True},
               "vz": {"samples_ok": True, "vz_open": True, "speed_open": False}}
    one = iter([3.0, 9.0])                                # each piece's one-pitch rms, in the order asked
    monkeypatch.setattr(s5, "curve_fits", lambda *x: (next(one), 1.0, 0.0))
    for which in ("speed", "vz"):
        monkeypatch.setattr(s5, "power_gate_why", lambda *x, w=which: dict(open_by[w]))
        d = {}
        s5._gate_diag(d, (0.4, 1.0, 0.1), True, True, *[None] * 9)       # piece 1: wins, split rms 0.4
        assert d["rms_one_pitch"] == d["rms_one_pitch_min"] == (3.0 if which == "speed" else 9.0)
        s5._gate_diag(d, (0.5, 1.0, 0.0), False, False, *[None] * 9)     # piece 2: gate shut, one pitch 0.5
        assert gate_label(d) == which and d["rms_one_pitch_min"] == 0.5
        assert d["rms_without_speed_min"] == (0.5 if which == "speed" else 0.4)
        assert s5.ok_rule(d["rms_without_speed_min"], h)
    rows = []
    s5.add_check(rows, 0, {"name": "H1", "rms": 0.2}, 4, 0.0, 900.0, {"rec_start_utc": 0.0}, 0.4, 0.1, d)
    assert rows[0]["ok_without_speed"] is True and gate_summary(rows)["only_by_speed_gate"] == 0


def test_write_holdout_diag(monkeypatch, tmp_path):
    fly = [{"name": "E1", "trace": None, "rms": 0.3}, {"name": "H1", "trace": ([0.0], [1.0]), "rms": 0.2}]
    monkeypatch.setattr(s5, "FLY", fly)
    monkeypatch.setattr(s5, "WORK", tmp_path)
    checks = [{"finalist": 0, "flyover": "H1", "row": 4, "t_heard_s": 1.0, "dist_m": 900.0, "rms_hz": np.inf,
               "ok": False, "pitch_step": 0.0, "gate": None, "ok_one_pitch": None},
              {"finalist": 0, "flyover": "H1", "row": 5, "t_heard_s": 2.0, "dist_m": 800.0, "rms_hz": 0.3,
               "ok": True, "pitch_step": 0.1, "gate": "speed", "ok_one_pitch": False, "ok_without_speed": False}]
    null_best = {(0, 1, 3): [0.9, 2, 1.5], (0, 1, 4): [5.0, 1, 5.0], (1, 1, 3): [np.inf, 1, np.inf]}
    minima = [{"finalist": 0, "pieces_in_reach": 3, "pieces": [[1, 10, 2, 0, 2], [2, 11, 1, 1, 1]], "n_hour": 2},
              {"finalist": 1, "pieces_in_reach": 0, "pieces": [], "n_hour": 0}]
    s5.write_holdout_diag([{}, {}], checks, null_best, minima, np.array([0, 40]), np.array([False, True]),
                          np.array([1.0, 2 / 41]))
    d = json.loads((tmp_path / "holdout_diag.json").read_text())
    assert d["finalists"] == 2 and d["power_gate"]["only_by_speed_gate"] == 1
    assert d["checks"][0]["rms_hz"] is None
    assert d["null"][0] == [0, "H1", 3, pytest.approx(float(s5.SHIFTS[3])), 0.9, 2, True, 1.5, False]
    assert d["null"][2][4] is None and d["null"][2][6] is False
    p = d["null_per_flyover"]["H1"]
    assert p["tries"] == 40 and p["with_plane"] == 3 and p["confirmed"] == 1 and p["rms_threshold_hz"] == 1.2
    assert p["confirmed_without_speed"] == 0 and p["null_only_by_speed_gate"] == 1
    assert p["q_without_speed"] == pytest.approx(1 / 41)
    assert p["best_rms_hz_min"] == 0.9 and "E1" not in d["null_per_flyover"]
    assert d["minima_summary"] == {"pieces_with_minima": 2, "pieces_with_several_minima": 1,
                                   "finalists_with_such_a_piece": 1}


def test_null_add():
    nb = {}
    s5.null_add(nb, (0, 1, 2), 0.9, {"rms_without_speed_min": 1.4})
    s5.null_add(nb, (0, 1, 2), 2.0, {"rms_without_speed_min": 1.1})
    s5.null_add(nb, (0, 1, 2), np.inf, {})                 # a plane with no piece in the window
    assert nb == {(0, 1, 2): [0.9, 3, 1.1]}


# ---- picker: what became of each box ---------------------------------------------------------------------------

def test_candidate_rows_status():
    kept_e, named, repl, drop = {"_name": None}, {"_name": "E1"}, {}, {}
    merged = {"_name": "H1"}
    tried = [{"tag": "c1", "_e": kept_e, "_why": [], "fit": 1},
             {"tag": "c2", "_e": repl, "_why": []},
             {"tag": "c3", "_e": drop, "_why": ["12 points"]},
             {"tag": "c4", "_e": None, "_why": None, "error": "trace failed"},
             {"tag": "c2+c5", "_e": merged, "_why": []},
             {"tag": "c6", "_e": named, "_why": []}]
    rows = candidate_rows(tried, [kept_e, merged, named], {id(repl): "c2+c5"})
    assert [r["status"] for r in rows] == ["kept", "replaced", "dropped", "failed", "kept", "kept"]
    assert rows[1]["replaced_by"] == "c2+c5" and rows[2]["drop"] == ["12 points"] and rows[3]["drop"] == []
    assert [r.get("name") for r in rows] == [None, None, None, None, "H1", "E1"]
    assert all(not k.startswith("_") for r in rows for k in r) and rows[0]["fit"] == 1
    tried[2]["_why"].append("same pass as a stronger one")           # read when written, not when tried
    assert candidate_rows(tried, [], {})[2]["drop"] == ["12 points", "same pass as a stronger one"]


def test_guarded_reports_and_carries_on(capsys):
    assert guarded("x", lambda a, b=0: a + b, 1, b=2) == 3
    assert guarded("pairs_diag", lambda: [][1]) is None
    assert "(diagnostics skipped: pairs_diag: IndexError" in capsys.readouterr().err


def test_a_broken_sidecar_leaves_step_2_and_5_alone(monkeypatch, tmp_path, capsys):
    """The steps call their sidecar writers only through guarded(): a writer that raises costs the file only."""
    monkeypatch.setattr(s2, "far_crossings", lambda *x, **k: 1 / 0)
    assert guarded("pairs_diag", s2.write_pairs_diag, np.zeros((1, 2), np.int64), np.zeros((1, 11)),
                   CrossingCells(), tmp_path / "p.json") is None
    assert not (tmp_path / "p.json").exists()
    monkeypatch.setattr(s5, "WORK", tmp_path)
    monkeypatch.setattr(s5, "FLY", [])
    assert guarded("holdout_diag", s5.write_holdout_diag, [{}], [{"ok": True}], {}, [], [], [], []) is None
    assert capsys.readouterr().err.count("diagnostics skipped") == 2
    here = Path(s2.__file__).parent                       # and no step calls a writer directly
    for f, name in (("step2_pairs.py", "write_pairs_diag"), ("step5_holdout.py", "write_holdout_diag"),
                    ("pick_events.py", "write_candidates")):
        src = (here / f).read_text()
        assert f"{name}, " in src and not [ln for ln in src.splitlines() if f"{name}(" in ln and "def " not in ln]


# ---- golden: sidecars are hashed apart and never count as a difference -----------------------------------------

def test_golden_keeps_diagnostics_apart(tmp_path):
    def run(root, diag):
        work, rec = root / "walk" / "us" / "R", root / "rec" / "R"
        work.mkdir(parents=True)
        rec.mkdir(parents=True)
        np.savez(work / "pairs.npz", lat=np.array([40.0]))
        (work / "holdout.json").write_text(json.dumps({"verdict": "located"}))
        (rec / "config.json").write_text(json.dumps({"name": "R"}))
        if diag is not None:
            (work / "holdout_diag.json").write_text(json.dumps({"n": diag}))
            (work / "pairs_diag.json").write_text(json.dumps({"n": diag}))
        return golden.run_hashes("R", work, rec, root / "none.log", roots=(root,))
    old, new, other = run(tmp_path / "a", None), run(tmp_path / "b", 1), run(tmp_path / "c", 2)
    assert sorted(new["files"]) == sorted(old["files"]) == ["rec/config.json", "work/holdout.json", "work/pairs.npz"]
    assert sorted(new["diag"]) == ["work/holdout_diag.json", "work/pairs_diag.json"] and old["diag"] == {}
    assert golden.compare({"runs": {"x": old}}, {"runs": {"x": new}}) == []
    assert golden.compare({"runs": {"x": new}}, {"runs": {"x": other}}) == []
    del old["diag"]                                        # a record made before PR-2
    assert golden.compare({"runs": {"x": old}}, {"runs": {"x": new}}) == []
