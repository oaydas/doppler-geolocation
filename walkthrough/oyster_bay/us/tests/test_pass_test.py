"""v3.2 PR-5f: the pass test (pass_test.py) on synthetic data only: no ADS-B day, no real spectrogram, no network.

The world is test_quiet_heard's flat one: the microphone at the origin, x east, y north, z up (the spec's "mic" and
"axes" stand in for a finalist's ECEF spot), noise spectrograms like afg's whitened ones, and tones drawn along chosen
planes' predicted curves (test_quiet_heard.draw). Nothing here is real (2024-01-01-style made-up times; REC0 is an
arbitrary UTC second)."""
import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_quiet_heard import MIC, REC0, REC_LEN, draw, flat_tracks, heard_time, noise, track

import pass_test as pt
import quiet_heard as qh

import settings

ALPHA = settings.PT_ALPHA


def _spec(evs=(), slack_s=None, rec0=REC0):
    return {"mic": MIC, "axes": (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])), "rec0": rec0,
            "slack_s": slack_s, "evs": list(evs)}


def _trace(tr, f0, t_lo, t_hi):
    """The points a tracer would give for a tone drawn at f0 along track tr: (t recording s, f Hz) every 0.5 s."""
    tq, XV = qh.densify(tr[0], np.hstack([tr[1], tr[2]]), 1.0)
    t_rx, g, _ = qh.doppler_factor(tq, XV[:, :3], XV[:, 3:], MIC[None])
    tt = np.arange(t_lo, t_hi, 0.5)
    return tt, f0 * np.interp(REC0 + tt, t_rx[0], g[0])


def _run(pm, passes, spec=None, kept=(), **kw):
    tr, _ = flat_tracks(passes)
    return pt.test_spot(pm, tr, cKDTree(tr.X), spec or _spec(), list(kept), rec_len=REC_LEN, **kw)


def _by_row(res):
    return {p["row"]: p for p in res["passes"]}


A = track(t_cpa=1000.0)                                  # heard: its tone is drawn at 110 Hz
B = track(t_cpa=800.0, d=-1500.0)                        # silent, inside QUIET_R
C = track(t_cpa=1350.0, d=1200.0, v=60.0, heading_y=True)   # another plane, heard (its tone at 150 Hz)


@pytest.fixture(scope="module")
def world():
    """One 30 min noise map with A's and C's tones; the kept fly-over is A's traced ridge."""
    W, f, t = noise(4)
    draw(W, f, t, A, MIC, 110.0, level_db=10.0)
    draw(W, f, t, C, MIC, 150.0, level_db=10.0)
    pm = pt.map_from_spec({"f": f, "t": t, "W": W})
    return pm, [_trace(A, 110.0, 960.0, 1040.0)], (W, f, t)


# ---- the settings -----------------------------------------------------------------------------------------------

def test_the_settings_are_their_sources():
    import kt_evidence as ke
    import step5_holdout as s5
    assert pytest.approx(1.0 / (len(ke.K_SHIFTS) + 1)) == settings.PT_ALPHA and len(ke.K_SHIFTS) == 52
    assert settings.PT_GATE_S == s5.GATE_S and settings.PT_REACH == settings.HOLD_R == 10000.0
    assert settings.PT_V == settings.HOLD_V and qh.Settings.f0_band == settings.PT_F0_BAND
    assert settings.QUIET_DEFAULTS["HEARD_STEADY_S"] == settings.PT_STEADY_S
    st = pt.PassSettings()
    assert (st.alpha, st.cover, st.half, st.n_sample, st.hop, st.sat_q, st.gate_vz, st.step_max) == \
        (settings.PT_ALPHA, 0.6, (30.0, 120.0), 41, 0.8, 0.99, settings.STEP_GATE_VZ, settings.STEP_MAX)
    assert st.slack_s == qh.Settings.slack_s == 6.0 and st.inject_f0 == qh.Settings.inject_f0
    assert settings.KC_PASS_TEST == "heard"


def test_the_map_is_log_rows_hop_columns_clipped_and_padded(world):
    pm, _, (W, f, t) = world
    assert pm.hop == pytest.approx(0.8) and pm.nr == len(t) // 4
    assert pm.WL.shape[1] == pm.nr + pm.pad and pm.pad * pm.hop >= settings.PT_HALF[1]
    assert not pm.usable[pm.nr:].any() and (pm.WL[:, pm.nr:] == 0).all()      # padding: unusable, reads 0
    assert pm.WL.min() >= 0.0 and pm.WL.max() <= pm.sat + 1e-6
    assert pm.f_lo * np.exp(pm.lnr * pm.b0) == pytest.approx(40.0, rel=0.005)
    assert pm.f_lo * np.exp(pm.lnr * (pm.b0 + pm.n0 - 1)) == pytest.approx(400.0, rel=0.005)
    assert (pm.WL[pm.n_real:] == 0).all() and pm.f_lo * np.exp(pm.lnr * pm.n_real) >= f[-1]
    g = np.zeros(len(t), bool)
    g[1000:1010] = True                                  # one gated frame makes its whole column unusable
    pg = pt.map_from_spec({"f": f, "t": t, "W": W, "gated": g}, pt.PassSettings(steady_s=0.0))
    assert set(np.flatnonzero(~pg.usable[:pg.nr])) == {250, 251, 252} and (pg.WL[:, 250:253] == 0).all()


# ---- 1, 2, 7: found, silent, the test tone ------------------------------------------------------------------------

def test_a_planted_plane_is_found_with_a_small_rank_at_its_pitch(world):
    pm, kept, _ = world
    res = _run(pm, [(3, A, 3000.0)], kept=kept)
    p = _by_row(res)[3]
    assert p["verdict"] == pt.FOUND and p["f0"] == pytest.approx(110.0, rel=0.01)
    w = res["w"]
    assert p["p_rank"] <= (2 * w + 1) / p["n"] + 1e-12               # its own plateau: the +-w clock filter
    h = res["holdouts"][0]
    assert h["conf"] and h["q"] <= ALPHA and h["q"] == p["q"]
    # q is exact: the share of the valid placements that would pass the same rule, each ranked among the same n
    sc = res["scans"][0]
    vals = sc["sp"][sc["valid"]]
    share = np.mean([(vals >= v).sum() <= sc["m"] for v in vals])
    assert h["q"] == pytest.approx(share) and sc["m"] == int(np.floor(ALPHA * vals.size + 1e-9))
    assert pt.found_at(sc, [0.0])[0] and not pt.found_at(sc, [200.0])[0]


def test_a_silent_plane_is_never_found_unheard_in_range_not_found_beyond(world):
    pm, kept, _ = world
    far = track(t_cpa=500.0, d=4500.0)                   # within PT_REACH, beyond QUIET_R: never asked for silence
    res = _run(pm, [(4, B, 3000.0), (6, far, 3000.0)], kept=kept)
    by = _by_row(res)
    assert by[4]["verdict"] == pt.UNHEARD and by[6]["verdict"] == pt.NOT_FOUND
    assert not any(h["conf"] for h in res["holdouts"])
    assert res["unheard"] == [{"row": 4, "t": by[4]["t"], "r": by[4]["r"]}]
    assert res["level"] == pytest.approx(pt.tone_level(pm, kept))
    res0 = _run(pm, [(4, B, 3000.0)])                    # no kept fly-over: no level, so not "unheard"
    assert _by_row(res0)[4]["verdict"] == pt.MASKED and res0["level"] is None and res0["unheard"] == []


def test_the_test_tone_says_unheard_on_a_clean_map_and_masked_where_gated(world):
    """A slow, far pass (30 m/s at 2.5 km): its tone survives steady-tone removal only within about +-60 s of closest
    approach. On the clean map a tone at L_tone is found: unheard. With +-45 s round closest approach gated the curve is
    still readable (over 60 % of it usable), but the tone could only be drawn on its surviving, ungated part: masked."""
    pm, kept, (W, f, t) = world
    slow = track(t_cpa=600.0, d=2500.0, v=30.0, half=600.0)
    assert _by_row(_run(pm, [(5, slow, 3000.0)], kept=kept))[5]["verdict"] == pt.UNHEARD
    hc = heard_time(slow[0], slow[1])
    pg = pt.map_from_spec({"f": f, "t": t, "W": W, "gated": np.abs(t - hc) <= 45.0})
    p = _by_row(_run(pg, [(5, slow, 3000.0)], kept=kept))[5]
    assert p["verdict"] == pt.MASKED and p["p_rank"] is not None


def test_the_tone_level_is_the_faintest_kept_fly_overs(world):
    pm, kept, _ = world
    loud = pt.tone_level(pm, kept)
    faint = pt.tone_level(pm, [_trace(B, 110.0, 760.0, 840.0)])          # B is silent: its "trace" reads noise
    assert loud > faint > 0 and pt.tone_level(pm, kept + [_trace(B, 110.0, 760.0, 840.0)]) == faint
    assert pt.tone_level(pm, []) is None


# ---- 3: luck ------------------------------------------------------------------------------------------------------

def _random_planes(rng, n, row0):
    out = []
    for k in range(n):
        tr = track(t_cpa=float(rng.uniform(-60.0, REC_LEN + 60.0)), d=float(rng.uniform(300.0, 6000.0)),
                   v=float(rng.uniform(25.0, 80.0)), h=float(rng.uniform(300.0, 1200.0)), heading_y=bool(k % 2))
        if rng.random() < 0.5:                           # fly the other way
            tr = (tr[0], tr[1] * np.array([-1.0, 1.0, 1.0]) if k % 2 == 0 else tr[1] * np.array([1.0, -1.0, 1.0]),
                  -tr[2])
        out.append((row0 + k, tr, 0.0))                  # radius 0: no silence test (luck is about "found" only)
    return out


def test_under_luck_the_rank_is_a_p_value(tmp_path):
    """Many random planes that make no sound, on noise maps that also carry other planes' tones (traffic that is not
    the tested plane's): the share of tested passes with q_rank <= x stays within x + 3 sigma for several x, and the
    found rate within PT_ALPHA + 3 sigma. Steady-tone removal is off here (it does not touch the argument)."""
    st = pt.PassSettings(steady_s=0.0)
    ranks, found = [], 0
    for seed in range(3):
        rng = np.random.default_rng(100 + seed)
        W, f, t = noise(10 + seed)
        for k in range(4):                               # traffic: four other planes' tones
            draw(W, f, t, track(t_cpa=float(rng.uniform(100, REC_LEN - 100)), d=float(rng.uniform(500, 2500)),
                                heading_y=bool(k % 2)), MIC, float(rng.uniform(70, 250)), level_db=10.0)
        pm = pt.map_from_spec({"f": f, "t": t, "W": W}, st)
        res = _run(pm, _random_planes(rng, 40, 100), spec=_spec(evs=[{"t_rec": 900.0, "half_span_s": 60.0}]), st=st)
        ranks += [h["p_rank"] for h in res["holdouts"]]
        found += sum(h["conf"] for h in res["holdouts"])
    ranks = np.array(ranks)
    n = ranks.size
    assert n >= 90
    for x in (0.02, 0.05, 0.1, 0.2, 0.5):
        assert (ranks <= x).mean() <= x + 3 * np.sqrt(x * (1 - x) / n), x
    assert found / n <= ALPHA + 3 * np.sqrt(ALPHA * (1 - ALPHA) / n)


# ---- 4, 5: other planes and the own stretches ---------------------------------------------------------------------

def test_another_planes_tone_elsewhere_does_not_credit_a_silent_plane(world):
    """C's tone is in the recording at 1350 s. A silent plane with C's very geometry, predicted at 500 s, is not
    found: its predicted placement is one placement among the rest, and C's ridge is another."""
    pm, kept, _ = world
    twin = track(t_cpa=500.0, d=1200.0, v=60.0, heading_y=True)
    res = _run(pm, [(7, twin, 0.0), (8, C, 0.0)], kept=kept)
    by = _by_row(res)
    assert by[8]["verdict"] == pt.FOUND and by[7]["verdict"] == pt.NOT_FOUND and by[7]["p_rank"] > 0.05


def test_the_own_stretches_are_masked_identically_at_every_placement(world):
    """An own fly-over's stretch covers 10-40 s before A's closest approach: at every placement the curve is read on
    its clear points only (the usable count at each column is exactly the curve points that fall outside the stretch
    and inside the recording), A is still found on its clear part, and a pass heard closest inside the stretch is not
    tested at all."""
    pm, kept, _ = world
    hc = heard_time(A[0], A[1])
    evs = [{"t_rec": hc - 25.0, "half_span_s": 15.0}]
    fm = pt.finalist_map(pm, evs, REC_LEN)
    tr, _ = flat_tracks([(3, A, 3000.0)])
    V = qh.velocity(tr.t, tr.gs, tr.trk, tr.h, _spec()["axes"])
    cv = pt.pass_curve(tr.t, tr.X, V, MIC, np.array([0, 0, 1.0]), REC0, REC0 + 1000.0, pm, pt.PassSettings())
    _S, _row, n_use = pt.profile(pm, fm, cv, pt.PassSettings(), counts=True)
    nt = pm.WL.shape[1]
    us = pm.usable & ~pt.own_mask(pm, evs)
    want = np.array([us[(j + cv.ck) % nt].sum() for j in range(nt)])
    assert (n_use == want).all() and want[cv.j0] < cv.ck.size                  # the stretch bites at j0 too
    res = _run(pm, [(3, A, 3000.0)], spec=_spec(evs=evs), kept=kept)
    assert _by_row(res)[3]["verdict"] == pt.FOUND
    inside = _run(pm, [(3, A, 3000.0)], spec=_spec(evs=[{"t_rec": hc, "half_span_s": 20.0}]), kept=kept)
    p = _by_row(inside)[3]
    assert p["verdict"] == pt.SKIPPED and "own" in p["why"] and inside["holdouts"] == inside["scans"] == []
    assert not fm.cand[pt.own_mask(pm, evs)[:nt]].any()                          # never a valid placement either


# ---- 6: the pitch step --------------------------------------------------------------------------------------------

def _climbing(t_cpa=1000.0, d=1500.0, v=55.0, vz_after=3.0):
    t, X, V = track(t_cpa=t_cpa, d=d, v=v)
    after = t > REC0 + t_cpa
    X = X.copy()
    X[after, 2] += vz_after * (t[after] - REC0 - t_cpa)
    V = V.copy()
    V[after, 2] = vz_after
    return t, X, V


def test_the_pitch_step_is_allowed_only_when_the_ads_b_gate_opens(world):
    """A tone that steps from 110 to 118 Hz at closest approach (7 %, under STEP_MAX). On a level track the gate stays
    shut and the two halves must share one pitch; on a track that starts climbing at 3 m/s there (an energy-rate
    change of 3 >= STEP_GATE_VZ) the after-half may take its own pitch, and the curve reads brighter."""
    _, _kept, (_W0, f, t) = world
    st = pt.PassSettings()
    up = np.array([0, 0, 1.0])
    level, climb = track(t_cpa=1000.0), _climbing()
    for tr_ in (level, climb):
        Wx = noise(7)[0]
        draw(Wx, f, t, tr_, MIC, 110.0, level_db=10.0, f0_after=118.0)
        pm = pt.map_from_spec({"f": f, "t": t, "W": Wx})
        tr, axes = flat_tracks([(9, tr_, 0.0)])
        V = qh.velocity(tr.t, tr.gs, tr.trk, tr.h, axes)
        gate = pt.power_change(tr.t, V, up, REC0 + 1000.0, st)
        cv = pt.pass_curve(tr.t, tr.X, V, MIC, up, REC0, REC0 + 1000.0, pm, st)
        assert cv.split is gate
        fm = pt.finalist_map(pm, [], REC_LEN)
        S1 = pt.profile(pm, fm, cv, st)[0][cv.j0]
        from dataclasses import replace
        S0 = pt.profile(pm, fm, replace(cv, split=False), st)[0][cv.j0]
        if tr_ is level:
            assert not gate and S1 == S0
        else:
            assert gate and S1 > S0 + 0.5
            assert _by_row(_run(pm, [(9, tr_, 0.0)]))[9]["verdict"] == pt.FOUND
    # the gate itself: level flight shut; a climb change, or a speed change in level flight (energy rate), open
    t = REC0 + np.arange(-200.0, 200.0, 4.0)
    V = np.zeros((t.size, 3))
    V[:, 0] = 55.0
    assert not pt.power_change(t, V, up, REC0, st)
    Vc = V.copy()
    Vc[t > REC0, 2] = 1.6
    assert pt.power_change(t, Vc, up, REC0, st)
    Vs = V.copy()
    Vs[t > REC0, 0] = 55.0 - 0.4 * (t[t > REC0] - REC0)             # decelerating at 0.4 m/s^2: (V/g) dV/dt ~ -2
    assert pt.power_change(t, Vs, up, REC0, st)
    assert not pt.power_change(t[:3], V[:3], up, REC0, st)          # too few samples either side


# ---- the scan ------------------------------------------------------------------------------------------------------

def test_the_found_rule_at_shifted_clocks_finds_the_clock_error(world):
    """A clock 40 s early predicts A 40 s late: A is not found at the predicted placement, and found_at finds it at
    +40 s (a later start hears the pass earlier), not at 0."""
    pm, kept, _ = world
    res = _run(pm, [(3, A, 3000.0)], spec=_spec(rec0=REC0 - 40.0), kept=kept)
    assert not res["holdouts"][0]["conf"]
    on = pt.found_at(res["scans"][0], np.arange(-60.0, 61.0, 1.0))
    offs = np.arange(-60.0, 61.0, 1.0)
    assert on[offs == 40.0][0] and not on[offs == 0.0][0] and on[np.abs(offs - 40.0) > 15.0].sum() == 0


def test_a_test_tone_that_can_be_drawn_nowhere_counts_as_tried_and_not_found(world, monkeypatch):
    """quiet_heard's rule: an f0 whose tone would survive steady-tone removal on no usable column is tried and not
    found (it is not left out of the majority). With 3 of the 5 f0s drawable nowhere, a pass that would be unheard on
    the clean map (every drawn f0 found) is masked: 2 found of 5 tried."""
    pm, kept, _ = world
    tr, axes = flat_tracks([(4, B, 3000.0)])
    V = qh.velocity(tr.t, tr.gs, tr.trk, tr.h, axes)
    st = pt.PassSettings()
    cv = pt.pass_curve(tr.t, tr.X, V, MIC, np.array([0, 0, 1.0]), REC0, REC0 + 800.0, pm, st)
    fm = pt.finalist_map(pm, [], REC_LEN)
    level = pt.tone_level(pm, kept)
    w = pt.slack_cols(pm, _spec(), st)
    assert pt.silence_test(pm, fm, cv, w, level, st) == (pt.UNHEARD, 5, 5)
    real = pt.draw_tone
    monkeypatch.setattr(pt, "draw_tone", lambda pm_, fm_, cv_, f0, lv: (fm_.WL2.copy(), 0) if f0 < 150.0
                        else real(pm_, fm_, cv_, f0, lv))
    assert pt.silence_test(pm, fm, cv, w, level, st) == (pt.MASKED, 2, 5)


# ---- the PR-5f review ------------------------------------------------------------------------------------------------

def test_every_pass_of_an_own_search_plane_is_skipped(world):
    """Step 6's rule (its own planes are not tested): a circling own search plane (row 3, two laps) whose first lap is
    the own fly-over (heard inside its stretch) and whose second lap carries a tone (C's, at 1350 s) would be found on
    that lap without the rule; with spec["own_rows"] every pass of it is skipped, "own search plane", and another
    airframe (row 8, A's pass) is still tested and found."""
    pm, kept, _ = world
    lap1 = track(t_cpa=400.0, d=1200.0, v=60.0, heading_y=True)
    evs = [{"t_rec": heard_time(lap1[0], lap1[1]), "half_span_s": 30.0}]
    passes = [(3, lap1, 3000.0), (3, C, 3000.0), (8, A, 3000.0)]
    free = _run(pm, passes, spec=_spec(evs=evs), kept=kept)
    laps = [p for p in free["passes"] if p["row"] == 3]
    assert sorted(p["verdict"] for p in laps) == [pt.FOUND, pt.SKIPPED]          # lap 2 found, lap 1 inside its stretch
    own = _run(pm, passes, spec=dict(_spec(evs=evs), own_rows=[3]), kept=kept)
    laps = [p for p in own["passes"] if p["row"] == 3]
    assert len(laps) == 2 and all(p["verdict"] == pt.SKIPPED and p["why"] == "own search plane" for p in laps)
    assert [h["row"] for h in own["holdouts"]] == [8] and own["holdouts"][0]["conf"]
    assert all(s["row"] == 8 for s in own["scans"]) and own["unheard"] == []


def test_a_silent_follower_on_the_same_path_chains_with_the_heard_plane(tmp_path):
    """The review's repro (F5): a silent plane 35 s behind a heard one on the same path reads the heard one's ridge
    through its long curve (30 m/s at 1.5 km: half = sqrt(3) d / v, 87 s) and the clock filter, and is "found" too
    (a 2 h recording: m = n/53 placements reach that far). combine()'s K_GROUP_GAP of 30 s kept them apart, so one tone
    gave two confirmed items; combine_pass chains passes whose curves can share a ridge (|dt| <= min(half) + w x hop),
    so they are one item, its q the union bound. The heard test's items (no curve reach) keep the 30 s rule.
    Steady-tone removal off, as in the luck test (a slow plane's ends are steady tones)."""
    import kt_evidence as ke
    st = pt.PassSettings(steady_s=0.0)
    length = 7200.0
    rng = np.random.default_rng(3)
    f = 18.0 + 0.244140625 * np.arange(1155)
    t = 0.5 + 0.4 * np.arange(int(length / 0.4) - 4)
    W = (10 * np.log10(rng.standard_exponential((len(f), len(t)), dtype=np.float32) / np.log(2.0) + 1e-9)
         ).astype(np.float32)
    lead, follower = track(t_cpa=3000.0, v=30.0, half=600.0), track(t_cpa=3035.0, v=30.0, half=600.0)
    draw(W, f, t, lead, MIC, 110.0, level_db=10.0)
    pm = pt.map_from_spec({"f": f, "t": t, "W": W}, st)
    tr, _ = flat_tracks([(3, lead, 0.0), (5, follower, 0.0)])
    res = pt.test_spot(pm, tr, cKDTree(tr.X), _spec(), [], st, rec_len=length)
    hs = res["holdouts"]
    assert [(h["row"], h["conf"]) for h in hs] == [(3, True), (5, True)]          # both "found": one tone
    gap = hs[1]["t"] - hs[0]["t"]
    assert ke.K_GROUP_GAP < gap < min(h["half"] for h in hs) + hs[0]["w_s"]
    heard_schema = [{k: v for k, v in h.items() if k not in ("half", "w_s")} for h in hs]
    before = ke.combine({}, heard_schema, {})                                       # the 30 s rule: two items
    assert [x["rows"] for x in before] == [[3], [5]] and all(x["conf"] for x in before)
    items = ke.combine({}, hs, {})
    assert len(items) == 1 and items[0]["rows"] == [3, 5] and items[0]["conf"] and items[0]["kind"] == "heard"
    assert items[0]["q"] == pytest.approx(hs[0]["q"] + hs[1]["q"])
    assert ke.score_items(items)[0] == pytest.approx(np.log(1.0 / items[0]["q"]))  # one tone, counted once
