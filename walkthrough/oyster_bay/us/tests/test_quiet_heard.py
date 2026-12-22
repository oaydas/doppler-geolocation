"""Tests of the "heard" quiet check on synthetic data only: no flight cache, no audio, a few seconds.

    cd walkthrough/oyster_bay/us && python -m pytest tests -q

The synthetic world is flat: the microphone is at the origin, x is east, y is north, z is up. The pure
functions only need one Cartesian frame, so this stands in for ECEF. conftest.py sets the fixture recording,
a temporary WALK_DATA and clears every QUIET_*/HEARD_* override before common.py is imported.
"""
import json

import numpy as np
import pytest
from conftest import US

import quiet_heard as qh

REC_LEN = 1800.0
REC0 = 1.7e9                                      # UTC of recording second 0
EVS = [{"t_rec": 300.0, "half_span_s": 60.0}, {"t_rec": 1500.0, "half_span_s": 50.0}]
GUARD = 25.0
QUIET = qh.quiet_time(EVS, REC_LEN, GUARD)
MIC = np.zeros(3)
ST = qh.Settings()


def noise(seed=0):
    """A whitened noise spectrogram like afg's: 0.244 Hz bins from 18 to 600 Hz, 0.2 s hop, dB about a 0 median."""
    rng = np.random.default_rng(seed)
    f = 18.0 + 0.244140625 * np.arange(2385)
    t = 0.5 + 0.2 * np.arange(int(REC_LEN / 0.2) - 4)
    W = 10 * np.log10(rng.standard_exponential((len(f), len(t)), dtype=np.float32) / np.log(2.0) + 1e-9)
    return W.astype(np.float32), f, t


def track(t_cpa, d=1500.0, v=55.0, h=600.0, half=400.0, dt=4.0, heading_y=False):
    """A straight, level pass: UTC samples every dt s, positions and velocities. Closest approach at
    t_cpa (recording seconds, emission time), d metres to the side."""
    t = np.arange(-half, half + 1e-6, dt)
    along = v * t
    X = np.stack([np.full(len(t), d), along, np.full(len(t), h)] if heading_y else
                 [along, np.full(len(t), d), np.full(len(t), h)], axis=1)
    V = np.zeros_like(X)
    V[:, 1 if heading_y else 0] = v
    return REC0 + t_cpa + t, X, V


def heard_time(t, X, mic=MIC):
    """Recording second at which the closest approach to mic is heard (dense, so not tied to the samples)."""
    tq, Xq = qh.densify(t, X, 0.1)
    r = np.linalg.norm(Xq - mic, axis=1)
    j = int(np.argmin(r))
    return float(tq[j] + r[j] / qh.C - REC0)


def draw(W, f, t, tr, mic, f0, level_db=10.0, harmonics=(1, 2), when=lambda t_rec: True, f0_after=None):
    """Add a propeller tone as a microphone at `mic` hears it from the track: power added to the dB map along
    f0 x g(t) and its harmonics, +-2 bins wide like a 1 s Hann window. level_db is the level at the closest
    approach; it falls with distance as 20 log10(range). f0_after: rest pitch after the closest approach (a
    power change mid-pass)."""
    tt, X, V = tr
    tq, XV = qh.densify(tt, np.hstack([X, V]), 0.2)
    t_rx, g, R = qh.doppler_factor(tq, XV[:, :3], XV[:, 3:], mic[None, :])
    g_at = np.interp(REC0 + t, t_rx[0], g[0], left=np.nan, right=np.nan)
    lvl = level_db - 20 * np.log10(np.interp(REC0 + t, t_rx[0], R[0]) / R[0].min())
    t_c = t_rx[0][np.argmin(R[0])] - REC0
    df = f[1] - f[0]
    for j in np.flatnonzero(np.isfinite(g_at)):
        if not when(t[j]):
            continue
        base = f0_after if (f0_after is not None and t[j] > t_c) else f0
        for hh in harmonics:
            b = int(round((hh * base * g_at[j] - f[0]) / df))
            for off, w in zip((-2, -1, 0, 1, 2), (0.25, 0.75, 1.0, 0.75, 0.25)):
                if 0 <= b + off < len(f):
                    W[b + off, j] = 10 * np.log10(10 ** (W[b + off, j] / 10) + w * 10 ** (lvl[j] / 10))


def null_ok(hm):
    tc = hm.t0 + hm.dt * np.arange(len(hm.ok))
    return ~qh.inside(tc, qh.event_spans(EVS, GUARD))


def judge(W, f, t, tr, st=ST, gated=None, offsets=None, quiet=QUIET):
    hm = qh.build_map(W, f, t, gated)
    off = np.array(st.offsets if offsets is None else offsets, float)
    mics = MIC + np.column_stack([off, np.zeros(len(off))])
    return qh.judge_track(hm, tr[0], tr[1], tr[2], mics, REC0, heard_time(tr[0], tr[1]), quiet, null_ok(hm), st,
                          detail=True)


# ---- time -----------------------------------------------------------------------------------------------

def test_quiet_time_is_the_whole_recording_minus_the_event_spans():
    assert QUIET == [(0.0, 215.0), (385.0, 1425.0), (1575.0, 1800.0)]
    assert qh.quiet_time(EVS, REC_LEN, GUARD, extra_busy=[(900.0, 1000.0)]) == \
        [(0.0, 215.0), (385.0, 900.0), (1000.0, 1425.0), (1575.0, 1800.0)]
    assert qh.quiet_time([{"t_rec": 20.0, "half_span_s": 60.0}], 100.0, 25.0) == []   # an event can cover a short clip


def test_v2_quiet_intervals_unchanged(monkeypatch):
    """v2's rule must not move: only between the two search fly-overs, minus hold-outs and detection boxes."""
    import common
    monkeypatch.setattr(common, "QUIET_MODE", "v2")
    monkeypatch.setattr(common, "HOLDOUT_S", [700.0])
    monkeypatch.setattr(common, "DETECTIONS", [(1000.0, 1010.0), (1380.0, 1390.0)])
    lo, hi = 300 + 25 + 60, 1500 - 25 - 50
    assert common.quiet_intervals(EVS) == [(lo, 575.0), (825.0, 970.0), (1040.0, 1350.0), (1420.0, hi)]
    assert common.quiet_intervals(EVS, mode="heard") == [(0.0, 215.0), (385.0, 1425.0), (1575.0, common.REC_LEN)]
    monkeypatch.setattr(common, "HOLDOUT_S", [])
    monkeypatch.setattr(common, "DETECTIONS", [])
    ob = US / "recordings" / "oyster_bay"                      # the public Oyster Bay config: the logged v2 stretch
    monkeypatch.setattr(common, "REC", ob)
    monkeypatch.setattr(common, "CFG", json.loads((ob / "config.json").read_text()))
    evs, _, _ = common.events()
    assert [(round(a), round(b)) for a, b in common.quiet_intervals(evs)] == [(2282, 2945)]


# ---- which aircraft, and when -----------------------------------------------------------------------------

def test_class_cleanup_drops_things_without_a_propeller():
    assert qh.makes_no_tone("GLID", "", "L0-")                     # generic glider
    assert qh.makes_no_tone("BALL", "B2", "B0-")                   # balloon
    assert qh.makes_no_tone("SHIP", "", "B0-")                     # airship
    assert qh.makes_no_tone("DRON", "B6", "D0-")
    assert qh.makes_no_tone("GND", "C2", "V0-")                    # ground vehicle
    assert qh.makes_no_tone("DG1T", "B1", "")                      # a glider type the table does not know
    assert qh.makes_no_tone("", "C3", "")                          # obstacle
    assert not qh.makes_no_tone("C172", "A1", "L1P")
    assert not qh.makes_no_tone("C172", "B1", "L1P")               # a known type beats a wrong category
    assert not qh.makes_no_tone("ULAC", "", "L0-")                 # microlights have engines
    assert not qh.makes_no_tone("R44", "A7", "H1P")
    assert not qh.makes_no_tone("", "", "")                        # "unknown" stays counted, as in v2
    assert not qh.makes_no_tone("", "A1", "")


def test_interval_test_catches_a_pass_between_4s_samples():
    """A 3 s quiet stretch (TS01 had one): no 4 s sample is heard inside it, the interpolated track is."""
    t, X, _ = track(t_cpa=1000.0, d=1000.0)
    t, X = t + 2.0, X + np.array([2.0 * 55.0, 0.0, 0.0])            # the closest approach falls between two samples
    r = np.linalg.norm(X - MIC, axis=1)
    heard = t + r / qh.C - REC0
    t_c = heard_time(t, X)
    quiet = [(t_c - 1.5, t_c + 1.5)]
    assert not qh.inside(heard, quiet).any()                       # v2's sample test sees nothing
    p = qh.closest_pass(t, X, MIC, REC0, 3000.0, quiet)
    assert p is not None and not p["hidden"] and p["r"] == pytest.approx(np.hypot(1000.0, 600.0), abs=2.0)
    assert 2.5 <= p["quiet_s"] <= 3.5 and not p["edge"] and p["heard"] == pytest.approx(t_c, abs=0.5)
    assert qh.closest_pass(t, X, MIC, REC0, 1000.0, quiet) is None  # never inside 1 km: not a candidate


def test_only_the_far_end_in_quiet_time_is_reported_but_hidden():
    """The closest approach is heard just outside the quiet stretch: the pass is listed, flagged, never judged."""
    t, X, _ = track(t_cpa=1000.0, d=1000.0)
    t_c = heard_time(t, X)
    p = qh.closest_pass(t, X, MIC, REC0, 3000.0, [(t_c + 10.0, t_c + 30.0)])
    assert p is not None and p["hidden"] and p["quiet_s"] == pytest.approx(19.0, abs=2.0)


def test_circling_aircraft_makes_several_passes():
    """Two closest approaches without leaving the radius: the one in quiet time is the one judged."""
    t = REC0 + np.arange(0.0, 400.0, 4.0)
    x = 2000.0 * np.cos(2 * np.pi * (t - REC0) / 200.0)             # back and forth along x, 1 km to the side
    X = np.stack([x, np.full(len(t), 1000.0), np.full(len(t), 300.0)], axis=1)
    quiet = [(140.0, 400.0)]                                        # the first crossing (t = 50 s) is not quiet
    p = qh.closest_pass(t, X, MIC, REC0, 3000.0, quiet)
    assert p is not None and not p["hidden"] and p["heard"] == pytest.approx(150.0 + 1044.0 / qh.C, abs=1.0)


def test_fast_pass_cutting_the_edge_of_the_sphere_is_seen():
    """A chord shorter than one sample step: both neighbours are outside the radius, the pass is inside."""
    t, X, _ = track(t_cpa=1000.0, d=2990.0, v=120.0, h=0.0)
    t, X = t + 2.0, X + np.array([240.0, 0.0, 0.0])                # samples at +-2 s around the closest approach
    assert (np.linalg.norm(X, axis=1) > 2995.0).all()
    assert qh.closest_pass(t, X, MIC, REC0, 2995.0, QUIET) is not None


def test_event_aircraft_is_exempt_only_near_its_own_event():
    ev = (EVS[0]["t_rec"], ST.exempt_s)
    t, X, _ = track(t_cpa=EVS[0]["t_rec"] + 100.0, d=1000.0, v=20.0)   # slow: still in range after the span ends
    assert qh.closest_pass(t, X, MIC, REC0, 3000.0, QUIET) is not None          # another aircraft would count
    assert qh.closest_pass(t, X, MIC, REC0, 3000.0, QUIET, exempt=[ev]) is None  # the event's own aircraft does not
    t2, X2, _ = track(t_cpa=EVS[0]["t_rec"] + 600.0, d=1000.0)                   # ... but its return pass does
    p = qh.closest_pass(t2, X2, MIC, REC0, 3000.0, QUIET, exempt=[ev])
    assert p is not None and abs(p["heard"] - 903.4) < 2.0
    both = qh.closest_pass(np.concatenate([t, t2]), np.concatenate([X, X2]), MIC, REC0, 3000.0, QUIET, exempt=[ev])
    assert both is not None and abs(both["heard"] - 903.4) < 2.0                 # one piece, two passes


def test_track_end_inside_the_radius_is_flagged():
    t, X, _ = track(t_cpa=1000.0, d=1000.0)
    half = t <= REC0 + 1000.0 - 20.0                                # the data stop 20 s before the closest approach
    p = qh.closest_pass(t[half], X[half], MIC, REC0, 3000.0, QUIET)
    assert p is not None and p["edge"]


def test_doppler_factor_matches_afg():
    import common  # noqa: F401  (puts afg on the path)

    from afg.physics import doppler_from_track
    t, X, V = track(t_cpa=1000.0, d=800.0)
    mics = np.array([[0.0, 0.0, 0.0], [500.0, -300.0, 0.0]])
    t_rx, g, R = qh.doppler_factor(t, X, V, mics)
    for m in range(2):
        a, b, c = doppler_from_track(t, X, V, mics[m], 1.0, qh.C)
        assert np.allclose(t_rx[m], a) and np.allclose(g[m], b) and np.allclose(R[m], c)
    assert g[0, 0] > 1.1 and g[0, -1] < 0.9                         # approaching high, receding low


# ---- the heard test ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def clean():
    return noise(0)


def test_tone_at_the_right_site_is_heard_and_absent_is_unheard(clean):
    W0, f, t = clean
    tr = track(t_cpa=1000.0)
    res = judge(W0, f, t, tr)
    assert res["verdict"] == qh.UNHEARD and res["z"] < ST.z and res["n_null"] >= ST.min_null
    W = W0.copy()
    draw(W, f, t, tr, MIC, 110.0, level_db=8.0)
    res = judge(W, f, t, tr)
    assert res["verdict"] == qh.HEARD and res["z"] > 3 * ST.z
    assert res["f0"] == pytest.approx(110.0, rel=0.02)


def test_faint_tone_is_still_heard(clean):
    """Far below the 8 dB of the detectability check: the test is what decides, not the injection level."""
    W0, f, t = clean
    tr = track(t_cpa=700.0, d=2500.0)
    W = W0.copy()
    draw(W, f, t, tr, MIC, 95.0, level_db=4.0, harmonics=(1,))
    assert judge(W, f, t, tr)["verdict"] == qh.HEARD


def test_tone_of_another_aircraft_does_not_excuse_this_one(clean):
    """A tone that is in the recording, but along a different curve at a different time."""
    W0, f, t = clean
    W = W0.copy()
    draw(W, f, t, track(t_cpa=1200.0, d=600.0, v=80.0), MIC, 120.0, level_db=12.0)
    assert judge(W, f, t, track(t_cpa=1000.0))["verdict"] != qh.HEARD


def test_site_offset_of_700m_is_found_through_the_offset_search(clean):
    """The pair's nominal spot is some hundreds of metres from the real one: the curve of a close pass is then
    heard seconds earlier or later and bends differently. The offset search has to recover it."""
    W0, f, t = clean
    tr = track(t_cpa=1000.0, d=900.0)
    true_mic = np.array([700.0 * np.cos(0.3), 700.0 * np.sin(0.3), 0.0])   # ~12 s of flight along the track
    W = W0.copy()
    draw(W, f, t, tr, true_mic, 105.0, level_db=7.0)
    with_search = judge(W, f, t, tr)
    alone = judge(W, f, t, tr, offsets=[(0.0, 0.0)])
    assert with_search["verdict"] == qh.HEARD and with_search["offset"] != 0
    assert with_search["z"] > alone["z"] + 5.0


def test_broadband_burst_gives_masked(clean):
    """A loud broadband noise over the pass: a tone could not be seen there, so silence proves nothing."""
    W0, f, t = clean
    tr = track(t_cpa=1000.0)
    W = W0.copy()
    W[:, (t > 930.0) & (t < 1075.0)] += 30.0
    res = judge(W, f, t, tr)
    assert res["verdict"] == qh.MASKED and "test tone" in res["why"]
    gated = (t > 930.0) & (t < 1075.0)                               # ... and the same when the gate blanked it
    Wg = W0.copy()
    Wg[:, gated] = 0.0
    res = judge(Wg, f, t, tr, gated=gated)
    assert res["verdict"] == qh.MASKED and "usable" in res["why"]


def test_power_change_mid_pass_is_still_heard(clean):
    W0, f, t = clean
    tr = track(t_cpa=1000.0, d=1000.0)
    W = W0.copy()
    draw(W, f, t, tr, MIC, 79.0, level_db=7.0, f0_after=64.0)        # throttle back at the closest approach
    res = judge(W, f, t, tr)
    assert res["verdict"] == qh.HEARD
    W = W0.copy()
    t_c = heard_time(tr[0], tr[1])
    draw(W, f, t, tr, MIC, 79.0, level_db=7.0, when=lambda x: x < t_c)   # engine to idle: only the approach
    res = judge(W, f, t, tr)
    assert res["verdict"] == qh.HEARD and res["part"] == "approach"


def test_only_quiet_frames_are_used(clean):
    """A pass whose closest approach is inside an event span: its tone there must not excuse it, and with too
    little of the window in quiet time it is masked, not unheard."""
    W0, f, t = clean
    tr = track(t_cpa=EVS[0]["t_rec"] + 40.0)                         # heard about 45 s into the span's last 85 s
    W = W0.copy()
    in_span = lambda x: qh.inside(x, qh.event_spans(EVS, GUARD))
    draw(W, f, t, tr, MIC, 110.0, level_db=10.0, when=in_span)
    res = judge(W, f, t, tr)
    assert res["verdict"] != qh.HEARD and res["usable_s"] < 30.0
    tr = track(t_cpa=EVS[0]["t_rec"] - 20.0)
    assert judge(W0, f, t, tr)["verdict"] == qh.MASKED               # the whole window is inside the span


def test_steady_tone_removal_is_known_to_the_test_tone(clean):
    """With afg's steady-tone view a machine hum is gone, and so is the flat tone of a slow, distant pass.
    The detectability check must know that: a curve too flat to survive is "masked", never "unheard"."""
    import common  # noqa: F401  (puts afg on the path)

    from afg.audio import remove_steady
    W0, f, t = clean
    W0, f = W0[:1000], f[:1000]                                                  # 18-262 Hz is enough here (speed)
    assert qh.tone_survives(np.full(60, 100.0), 1.0, 20.0).sum() == 0            # a steady tone is erased ...
    assert qh.tone_survives(100.0 + 0.2 * np.arange(60), 1.0, 20.0).all()        # ... one moving 2 Hz in 10 s is not
    assert qh.tone_survives(np.full(60, 100.0), 1.0, 0.0).all()                  # nothing removed, nothing lost

    def judge_steady(W, tr):
        hm = qh.build_map(remove_steady(W, 0.2, 20.0), f, t, steady_s=20.0)
        return qh.judge_track(hm, *tr, MIC[None, :], REC0, heard_time(tr[0], tr[1]), QUIET, null_ok(hm), ST)

    W = W0.copy()
    W[(f > 119.6) & (f < 120.4)] += 12.0                                         # hum, the whole recording long
    close = track(t_cpa=1000.0, d=1200.0)
    assert judge_steady(W, close)["verdict"] == qh.UNHEARD                       # the hum does not pose as the pass
    draw(W, f, t, close, MIC, 110.0, level_db=10.0)
    res = judge_steady(W, close)
    assert res["verdict"] == qh.HEARD and res["f0"] == pytest.approx(110.0, rel=0.02)
    slow = track(t_cpa=1000.0, d=2900.0, v=12.0)                                 # 12 m/s: its pitch barely moves
    assert judge_steady(W0, slow)["verdict"] == qh.MASKED


def test_test_tone_on_one_half_at_a_time_is_stricter(clean):
    """HEARD_TONE=halves: a pass that could only be judged on its way in is not called unheard on the strength
    of a whole-pass tone. With the receding half blanked by a burst the default says unheard, halves says masked."""
    W0, f, t = clean
    tr = track(t_cpa=1000.0)
    t_c = heard_time(tr[0], tr[1])
    W = W0.copy()
    W[:, (t > t_c + 2.0) & (t < t_c + 75.0)] += 30.0
    halves = qh.Settings(**{**ST.__dict__, "tone": "halves"})
    assert judge(W, f, t, tr)["verdict"] == qh.UNHEARD
    assert judge(W, f, t, tr, st=halves)["verdict"] == qh.MASKED
    assert judge(W0, f, t, tr, st=halves)["verdict"] == qh.UNHEARD               # nothing in the way: unheard


def test_test_tone_must_beat_every_wrong_time_by_default(clean):
    """A loud aircraft elsewhere in the recording, on a similar curve: a wrong time then scores as high as the
    test tone would, so the default will not call this pass unheard. HEARD_TONE=whole-z does."""
    W0, f, t = clean
    tr = track(t_cpa=1000.0)
    W = W0.copy()
    other = track(t_cpa=600.0, d=1400.0)
    draw(W, f, t, other, MIC, 95.0, level_db=15.0, harmonics=(1, 2, 3))
    res = judge(W, f, t, tr)
    assert res["verdict"] == qh.MASKED and res["z"] < ST.z
    loose = qh.Settings(**{**ST.__dict__, "tone": "whole-z"})
    assert judge(W, f, t, tr, st=loose)["verdict"] == qh.UNHEARD


def test_short_recording_is_masked_not_unheard():
    """Too few wrong-time blocks to judge anything: say so."""
    rng = np.random.default_rng(1)
    f = 18.0 + 0.244140625 * np.arange(2385)
    t = 0.5 + 0.2 * np.arange(2000)                                  # 400 s
    W = 10 * np.log10(rng.standard_exponential((len(f), len(t)), dtype=np.float32) / np.log(2.0) + 1e-9)
    hm = qh.build_map(W, f, t)
    tr = track(t_cpa=200.0)
    res = qh.judge_track(hm, tr[0], tr[1], tr[2], MIC[None, :], REC0, heard_time(tr[0], tr[1]), [(0.0, 400.0)],
                         np.ones(len(hm.ok), bool), ST)
    assert res["verdict"] == qh.MASKED and "blocks" in res["why"]


def test_null_blocks_avoid_events_and_the_pass_itself(clean):
    W0, f, t = clean
    hm = qh.build_map(W0, f, t)
    nh, ns = 60, 6
    on, starts, L = qh.null_blocks(hm, hm.col(1000.0) - nh, 2 * nh + 1, ns, null_ok(hm))
    a = hm.t0 + (starts - hm.pad) * hm.dt
    spans = qh.event_spans(EVS, GUARD)
    assert len(starts) >= ST.min_null
    assert (a >= 0).all() and (a + L * hm.dt <= REC_LEN).all()
    assert not any(((a < s1) & (a + L * hm.dt > s0)).any() for s0, s1 in spans)
    assert (np.abs(starts - on) >= 3 * (L // 2)).all()               # 1.5 blocks: clear of the pass itself


def flat_tracks(passes):
    """qh.Tracks in the flat test world from [(airframe row, track, radius)], and the axes that go with it."""
    cols = {k: [] for k in ("t", "X", "gs", "trk", "h", "fid")}
    for k, (_, (t, X, V), _) in enumerate(passes):
        cols["t"].append(t)
        cols["X"].append(X)
        cols["gs"].append(np.hypot(V[:, 0], V[:, 1]))
        cols["trk"].append(np.arctan2(V[:, 0], V[:, 1]))
        cols["h"].append(X[:, 2])
        cols["fid"].append(np.full(len(t), k))
    tr = qh.Tracks(src=np.array([p[0] for p in passes]), radius=np.array([p[2] for p in passes]),
                   **{k: np.concatenate(v) for k, v in cols.items()})
    return tr, (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))


def test_check_spot_counts_airframes_and_stops_at_the_first_unheard(clean):
    W0, f, t = clean
    loud, silent, far = track(t_cpa=600.0, d=800.0), track(t_cpa=900.0, d=1800.0), track(t_cpa=1200.0, d=2700.0)
    own = track(t_cpa=EVS[0]["t_rec"] + 100.0, d=1000.0, v=20.0, half=100.0)   # the event's own aircraft, leaving
    # slowly; its data stop 100 s on, because the return pass's null avoids every second the airframe is within 8 km
    back = track(t_cpa=EVS[0]["t_rec"] + 700.0, d=2500.0)            # ... and its return pass
    rotor = track(t_cpa=1300.0, d=2800.0)                            # outside a helicopter's 2.5 km
    W = W0.copy()
    draw(W, f, t, loud, MIC, 100.0, level_db=12.0)
    hm = qh.build_map(W, f, t)
    tr, axes = flat_tracks([(7, loud, 3000.0), (8, silent, 3000.0), (9, far, 3000.0), (5, own, 3000.0),
                            (5, back, 3000.0), (6, rotor, 2500.0)])
    args = (tr, np.arange(len(tr.t)), MIC, axes, REC0, REC_LEN, hm, QUIET, null_ok(hm), ST)
    exempt = {5: [(EVS[0]["t_rec"], ST.exempt_s)]}
    lst = qh.check_spot(*args, exempt=exempt, stop_at=1)
    assert [c["row"] for c in lst] == [7, 8, 5, 9]                   # closest first; the helicopter is out of range
    assert [c["verdict"] for c in lst] == [qh.HEARD, qh.UNHEARD, "", ""]   # testing stops: the spot is rejected
    lst = qh.check_spot(*args, exempt=exempt, stop_at=None)
    assert [c["verdict"] for c in lst] == [qh.HEARD, qh.UNHEARD, qh.UNHEARD, qh.UNHEARD]
    assert lst[2]["heard"] == pytest.approx(EVS[0]["t_rec"] + 700.0 + 2571.0 / qh.C, abs=2.0)   # the return pass
    n, ok = qh.pair_verdict([c["verdict"] for c in lst])
    assert not ok and n[qh.HEARD] == 1 and n[qh.UNHEARD] == 3
    assert [c["row"] for c in qh.check_spot(*args, stop_at=None)][:2] == [7, 5]   # not exempt: its own pass counts
    lst = qh.check_spot(*args, exempt=exempt, stop_at=None, radius=4000.0)        # the audit's single radius
    assert sorted(c["row"] for c in lst) == [5, 6, 7, 8, 9]


def test_pair_verdict_counts_airframes():
    n, ok = qh.pair_verdict([qh.HEARD, qh.MASKED, qh.SKIPPED])
    assert ok and n == {qh.HEARD: 1, qh.MASKED: 1, qh.SKIPPED: 1, qh.UNHEARD: 0}
    assert not qh.pair_verdict([qh.HEARD, qh.UNHEARD])[1]
    assert qh.pair_verdict([qh.UNHEARD], min_unheard=2)[1]
    assert qh.pair_verdict([])[1]
