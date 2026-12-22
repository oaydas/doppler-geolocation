"""v3.2 PR-5a, mode C in step 2: v3.1's clock filter over the union of the alternatives' windows, on a synthetic day.

The day: the true pair (fly-overs E1 and E2 heard at 600 s and 1500 s of a recording that starts at T0), and two
copies of the same two passes elsewhere at other clocks (T0 + 2 h, 60 km east; T0 - 1.5 h, 60 km north). With no
clock all three pairs survive; each window set keeps exactly the pairs whose clock it holds. One window gives v3.1's
config "clock" output exactly, and mode A (no windows, no clock) is unchanged. Sites, speeds and times: choice."""
import numpy as np
import pytest
import step2_pairs as s2

from flyloc import geo

LAT, LON, C = 38.2, -97.4, 343.0
T0 = float(np.datetime64("2024-01-01T12:00:00", "s").astype("int64"))


def _pass(t_heard, v, trk_deg, r_side, h, de=0.0, dn=0.0, dt=4.0):
    """A straight pass heard closest at t_heard (recording s on the true clock), 4 s samples over +-900 s."""
    d = np.hypot(r_side, h)
    t_emit = T0 + t_heard - d / C
    t = np.arange(np.ceil((t_emit - 900) / dt) * dt, t_emit + 900, dt)
    th = np.radians(trk_deg)
    u = np.array([np.sin(th), np.cos(th)])
    nrm = np.array([-u[1], u[0]])
    s = v * (t - t_emit)
    lat, lon = geo.offset(np.full(t.size, LAT), np.full(t.size, LON), s * u[0] + r_side * nrm[0] + de,
                          s * u[1] + r_side * nrm[1] + dn)
    return {"t": t, "lat": lat, "lon": lon, "h": np.full(t.size, h - 30.0), "gs": np.full(t.size, v),
            "trk": np.full(t.size, th)}


SHIFTS = {"true": (0.0, 0.0, 0.0), "later": (7200.0, 60000.0, 0.0), "earlier": (-5400.0, 0.0, 60000.0)}


def _day():
    """common.resample's columns for the six planes (two per pair); src = plane index."""
    pieces = []
    for dt_, de, dn in SHIFTS.values():
        pieces.append(_pass(600.0 + dt_, 60.0, 90.0, 1500.0, 300.0, de, dn))      # E1's plane
        pieces.append(_pass(1500.0 + dt_, 70.0, 0.0, -1800.0, 600.0, de, dn))     # E2's plane
    S = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    S["fid"] = np.concatenate([np.full(p["t"].size, i, np.int32) for i, p in enumerate(pieces)])
    S["src"] = np.arange(len(pieces))
    return S


def _ev(t_rec, v, d, k_lo, k_hi):
    return {"name": f"E{int(t_rec)}", "t_rec": t_rec, "t_tol": 5.0, "v_min": v * 0.8, "v_max": v * 1.2,
            "k_min": k_lo, "k_max": k_hi, "d_min": d * 0.5, "d_max": d * 1.6, "f0": 120.0}


EVS = (_ev(600.0, 60.0, 1530.0, 1.5, 3.5), _ev(1500.0, 70.0, 1900.0, 1.6, 3.6))


class Flat:
    def prefetch(self, lat, lon, keep=True):
        return 1

    def sample(self, lat, lon, keep=True):
        return np.zeros(np.shape(lat))


@pytest.fixture
def run(monkeypatch, tmp_path):
    S = _day()
    monkeypatch.setattr(s2, "load_cache", lambda: (None, None))
    monkeypatch.setattr(s2, "day_samples", lambda z, cls, classes: S)
    monkeypatch.setattr(s2, "Terrain", Flat)
    monkeypatch.setattr(s2, "events", lambda: (EVS, None, None))

    def go(windows=(), clock=None, name="out"):
        work = tmp_path / name
        work.mkdir()
        monkeypatch.setattr(s2, "WORK", work)
        monkeypatch.setattr(s2, "WINDOWS", tuple(windows))
        monkeypatch.setattr(s2, "CLOCK", clock)
        s2.main()
        with np.load(work / "pairs.npz") as z:
            out = {k: z[k] for k in z.files}
        pairs = {(int(a), int(b)) for a, b in zip(out["row_a"], out["row_b"])}
        return pairs, out
    return go


TRUE, LATER, EARLIER = (0, 1), (2, 3), (4, 5)


def test_without_a_clock_every_copy_survives(run):
    pairs, _ = run()
    assert {TRUE, LATER, EARLIER} <= pairs


def test_union_keeps_the_true_pair_and_drops_pairs_outside_every_window(run):
    pairs, _ = run([(T0, 60.0), (T0 + 3600.0, 60.0), (T0 - 2400.0, 60.0)])
    assert TRUE in pairs and LATER not in pairs and EARLIER not in pairs
    pairs, _ = run([(T0 + 3600.0, 60.0), (T0 + 7200.0, 30.0)], name="b")
    assert LATER in pairs and TRUE not in pairs and EARLIER not in pairs
    pairs, c = run([(T0 + 7200.0, 30.0), (T0 - 5400.0, 900.0), (T0, 20.0)], name="c")
    assert {TRUE, LATER, EARLIER} <= pairs
    win = {(int(a), int(b)): int(k) for a, b, k in zip(c["row_a"], c["row_b"], c["win"])}
    assert (win[TRUE], win[LATER], win[EARLIER]) == (2, 0, 1)          # each pair's window, for step 4's clock
    pairs, _ = run([(T0 + 3600.0, 60.0), (T0 - 3600.0, 60.0)], name="d")      # whole hours off: nothing
    assert not pairs & {TRUE, LATER, EARLIER}


def test_kept_pairs_are_the_same_rows_as_without_a_clock(run):
    """The filter only drops pairs: a kept pair's row (spot, times, distances) is the one mode A finds."""
    _, a = run(name="a")
    _, c = run([(T0, 60.0), (T0 + 7200.0, 60.0)], name="c")
    assert "win" not in a and "win" in c                               # mode A's pairs.npz is v3.1.1's
    key = lambda z: {(int(x), int(y)): i for i, (x, y) in enumerate(zip(z["row_a"], z["row_b"]))}
    ka, kc = key(a), key(c)
    assert set(kc) <= set(ka) and {TRUE, LATER} <= set(kc)
    for p, i in kc.items():
        for k in a:
            assert np.array_equal(a[k][ka[p]], c[k][i]), (p, k)


@pytest.mark.parametrize("tol", [3.0, 15.0, 60.0])
@pytest.mark.parametrize("off", [0.0, 2.0, -40.0])
def test_one_window_is_v31s_config_clock_exactly(run, tol, off):
    """v3.2.1 (PLAN_v3.2-exact §3 "Check"): mode C with one window at tau gives the same pairs.npz as v3.1's config
    clock at tau (3 and 15 s: the exact times C now serves instead of K; 60 s), the start on time, a little off, or
    off by more than tau, whatever survives."""
    _, w = run([(T0 + off, tol)], name="w")
    _, c = run(clock={"rec_start_utc": T0 + off, "tol_s": tol}, name="c")
    assert w.keys() - {"win"} == c.keys() and all(np.array_equal(w[k], c[k]) for k in c)
    assert not w["win"].any()                                          # every pair: the one window
    pairs = {(int(a), int(b)) for a, b in zip(w["row_a"], w["row_b"])}
    assert pairs <= {TRUE} and (TRUE in pairs or abs(off) > tol)
    if abs(off) <= tol:
        assert pairs == {TRUE}


def test_the_v31_clock_path_ignores_windows(run):
    """The config clock keeps v3.1's single-clock code: with both set (common.py refuses that), CLOCK decides."""
    _, c = run(clock={"rec_start_utc": T0 + 7200.0, "tol_s": 60.0}, name="c")
    _, both = run([(T0, 60.0)], clock={"rec_start_utc": T0 + 7200.0, "tol_s": 60.0}, name="both")
    assert c.keys() == both.keys() and all(np.array_equal(c[k], both[k]) for k in c)


def test_mode_c_prints_its_windows(run, capsys):
    run([(T0, 60.0), (T0 + 3600.0, 120.0)])
    out = capsys.readouterr().out
    assert "mode C: 2 clock window(s), the union searched; tolerances 60, 120 s" in out
    assert "clock given" not in out
