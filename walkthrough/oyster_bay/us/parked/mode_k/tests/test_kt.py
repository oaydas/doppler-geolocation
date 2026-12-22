"""v3.2 PR-5b, mode K (PLAN_v3.2 §1.2 steps 1-3): K's admission rule and hold-out groups (kt_fits.py), the patches a
seed lays beside each candidate track (kt_seed.py), and mode K end to end on a synthetic one-fly-over recording
(kt_world.py, kt_e2e.py): the picker stopped, and K still produces finalists. No ADS-B day, no network."""
import inspect
import json
import os
import subprocess
import sys

import kt_score
import kt_seed
import kt_world
import numpy as np
import pick_events
import pytest
import step2_pairs
from conftest import US, write_recording

import common

from afg import physics
from afg.geo import latlon_to_local_en

import kt_fits
import modes
import settings

T0 = kt_world.REC0


def fit(t, v=60.0, d=1500.0, f0=100.0, rms=0.2, n_eff=40.0, **kw):
    return {"t_cpa_rx": t, "v": v, "d": d, "f0": f0, "rms_hz": rms, "n_eff": n_eff,
            "sigma": {"t_cpa_rx": 0.5, "v": 1.0, "d": 30.0, "f0": 0.05}, **kw}


def write_box(work, tag, f, name="syn", points=60):
    """The picker's files for one box: work/NAME.TAG.json (an afg fit file) and .csv (its trace)."""
    cons = {"t_rec": f["t_cpa_rx"], "t_tol": 4.0, "v_min": f["v"] * 0.76, "v_max": f["v"] * 1.24, "k_min": 1.5,
            "k_max": 3.1, "d_min": 600.0, "d_max": 3700.0, "f0": f["f0"]}
    (work / f"{name}.{tag}.json").write_text(json.dumps({"name": tag, "fit": f, "constraints": cons}))
    (work / f"{name}.{tag}.csv").write_text("t,f\n" + "".join(f"{f['t_cpa_rx'] + k:.1f},100\n" for k in range(points)))


def candidates(work, rows, name="syn", stage="measured"):
    (work / f"{name}.candidates.json").write_text(json.dumps({"name": name, "stage": stage, "candidates": rows}))


# ---- admission (kt_fits.admit_reasons, load_fits) -------------------------------------------------------------------

def test_admission_keeps_a_1_5_percent_residual_fit_and_drops_junk(tmp_path):
    """K has no residual cut and ignores afg's implausible flags (PLAN_v3.2 PR-5); its junk guards drop a fit fitted
    near the speed of sound, at d's bound, with too few points or too few effective points."""
    good = fit(500.0, rms=1.5)                                    # 1.5 % of its pitch: mode A's picker drops it
    assert pick_events.drop_reasons({"fit": good, "implausible": ["v=..."]}, 60) == ["implausible", "residual 1.5 %"]
    assert kt_fits.admit_reasons(good, 60) == []
    junk = fit(900.0, v=0.7 * settings.C, d=60000.0, n_eff=3.0)
    assert kt_fits.admit_reasons(junk, 12) == ["n_eff 3.0 < 8", "speed 240 m/s >= 0.5 c",
                                               "distance 60000 m at the fit's bound", "12 points"]
    assert kt_fits.admit_reasons(fit(1.0, d=5.0), 60) == ["distance 5 m at the fit's bound"]
    assert kt_fits.admit_reasons(fit(1.0, n_eff=8.0), 25) == []                  # the edges are admitted
    assert kt_fits.admit_reasons(fit(1.0, n_eff=7.99), 25) == ["n_eff 8.0 < 8"]
    assert kt_fits.admit_reasons(fit(1.0, n_eff=None), 25) == ["n_eff None < 8"]
    assert kt_fits.admit_reasons(fit(1.0, v=float("nan")), 60) == ["not finite"]
    work = tmp_path / "work"
    work.mkdir()
    for tag, f in (("c1", fit(300.0)), ("c2", good), ("c4", fit(303.0, v=63.0)), ("c5", junk),
                   ("c7", fit(700.0, n_eff=5.0)), ("c8", fit(304.0))):
        write_box(work, tag, f)
    candidates(work, [{"tag": "c1", "status": "kept", "fit": fit(300.0), "points": 60},
                      {"tag": "c7", "status": "kept", "fit": fit(700.0, n_eff=5.0), "points": 60},  # kept, n_eff 5
                      {"tag": "c9", "status": "kept", "fit": fit(1100.0), "points": 60},      # its files are gone
                      {"tag": "c2", "status": "dropped", "drop": ["implausible", "residual 1.5 %"], "fit": good,
                       "points": 60},
                      {"tag": "c4", "status": "dropped", "fit": fit(303.0, v=63.0), "points": 60},   # c1's harmonic
                      {"tag": "c5", "status": "dropped", "fit": junk, "points": 12},
                      {"tag": "c6", "status": "failed", "error": "x"},
                      {"tag": "c8", "status": "replaced", "replaced_by": "c1+c8", "fit": fit(304.0, v=40.0),
                       "points": 60}])                         # not the same pass by same_pass, but a part of c1+c8
    fits, dropped = kt_fits.load_fits({"name": "syn", "events": []}, tmp_path, work, "syn")
    assert [(f["name"], f["source"]) for f in fits] == [("c1", "kept"), ("c2", "admitted")]
    assert fits[1]["constraints"]["name"] == "c2" and fits[1]["points"] == 60
    assert {d["tag"]: (d["source"], d["why"][0]) for d in dropped} == {
        "c7": ("kept", "n_eff 5.0 < 8"),                       # PR-5b review: kept fits pass K's rule too
        "c9": ("kept", "fit or trace file missing"),           # (was an uncaught FileNotFoundError)
        "c4": ("candidate", "same pass as one already taken"), "c5": ("candidate", "n_eff 3.0 < 8"),
        "c6": ("candidate", "no fit"), "c8": ("candidate", "replaced by c1+c8")}


def test_a_stale_or_wrong_stage_candidates_file_is_refused(tmp_path):
    """PR-5b review: a pick that failed before writing candidates.json leaves an earlier one, older than boxes.json;
    with no config.json the file must be the stopped pick's ("measured"), and must exist."""
    work = tmp_path / "work"
    work.mkdir()
    cfg = {"name": "syn", "events": []}
    with pytest.raises(SystemExit, match=r"no config\.json and no"):
        kt_fits.load_fits(cfg, tmp_path, work, "syn")
    write_box(work, "c1", fit(300.0))
    candidates(work, [{"tag": "c1", "status": "kept", "fit": fit(300.0), "points": 60}])
    (work / "syn.boxes.json").write_text("[]")
    t = (work / "syn.boxes.json").stat().st_mtime_ns
    os.utime(work / "syn.candidates.json", ns=(t - 10**9, t - 10**9))
    with pytest.raises(SystemExit, match=r"older than syn\.boxes\.json"):
        kt_fits.load_fits(cfg, tmp_path, work, "syn")
    os.utime(work / "syn.candidates.json", ns=(t + 10**9, t + 10**9))
    assert [f["name"] for f in kt_fits.load_fits(cfg, tmp_path, work, "syn")[0]] == ["c1"]
    candidates(work, [{"tag": "c1", "status": "kept", "fit": fit(300.0), "points": 60}], stage="picked")
    with pytest.raises(SystemExit, match="stage 'picked'"):
        kt_fits.load_fits(cfg, tmp_path, work, "syn")


def test_falling_boxes_the_picker_never_tried_are_counted(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    assert kt_fits.untried_falling(work, "syn") is None
    (work / "syn.boxes.json").write_text(json.dumps([{"trend": "descending"}] * 30 + [{"trend": "ascending"}] * 4))
    (work / "syn.candidates.json").write_text(json.dumps({"name": "syn", "falling": 25, "max_try": 25}))
    assert kt_fits.untried_falling(work, "syn") == {"falling": 30, "tried": 25, "untried": 5, "max_try": 25}


def test_kept_fits_come_from_the_config_when_there_is_one(tmp_path):
    """With a config.json the picker's kept fits are its events and hold-outs (with their fit files), each through
    K's rule; a candidates.json row marked kept that is a config event is the same pass (not taken twice), and one
    that is not (a hand-written config) is still used (PR-5b review)."""
    rec = write_recording(tmp_path / "recs", "syn")
    for n in ("E1", "E2", "H1"):                                  # the fixture's fits, with afg's n_eff (H1's low)
        e = json.loads((rec / f"{n}.json").read_text())
        e["fit"]["n_eff"] = 5.0 if n == "H1" else 30.0
        (rec / f"{n}.json").write_text(json.dumps(e))
    work = tmp_path / "work"
    work.mkdir()
    write_box(work, "c9", fit(1800.0, rms=1.2))
    write_box(work, "c3", fit(2000.0))
    candidates(work, [{"tag": "c1", "status": "kept", "fit": fit(600.0), "points": 60},          # = E1, files gone
                      {"tag": "c3", "status": "kept", "fit": fit(2000.0), "points": 60},         # not in the config
                      {"tag": "c9", "status": "dropped", "fit": fit(1800.0, rms=1.2), "points": 60}], stage="picked")
    cfg = json.loads((rec / "config.json").read_text())
    fits, dropped = kt_fits.load_fits(cfg, rec, work, "syn")
    assert [(f["name"], f["source"]) for f in fits] == [("E1", "kept"), ("E2", "kept"), ("c3", "admitted"),
                                                        ("c9", "admitted")]
    assert fits[0]["trace_csv"] == str(rec / "E1.csv")
    assert {d["tag"]: (d["source"], d["why"][0]) for d in dropped} == {
        "H1": ("kept", "n_eff 5.0 < 8"), "c1": ("candidate", "same pass as one already taken")}
    fits, _ = kt_fits.load_fits(cfg, rec, work, "other")                  # another recording's candidates: unread
    assert [f["name"] for f in fits] == ["E1", "E2"]


def test_fit_d_bounds_are_afgs():
    src = inspect.getsource(physics.fit_linear)
    lo, hi = settings.FIT_D_BOUNDS
    assert f"lo = [0.5 * f.min(), 1.0, {lo}, t.min() - 600]" in src
    assert f"hi = [2.0 * f.max(), 0.85 * c, {hi}, t.max() + 600]" in src


def test_k_settings():
    assert settings.K_GROUP_GAP == 2 * settings.HOLD_TOL == 30.0
    assert settings.K_TOP_PLANES == settings.TOP_PAIRS
    f = {"v": 60.0, "d": 1500.0, "t_cpa_rx": 300.0, "f0": 100.0, "sigma": {"v": 1.0, "d": 30.0, "t_cpa_rx": 0.2,
                                                                         "f0": 0.05}}
    assert physics.search_constraints(f)["t_tol"] == 4.0               # afg's t_tol floor: the patch's along window
    assert physics.search_constraints(dict(f, sigma=dict(f["sigma"], t_cpa_rx=2.0)))["t_tol"] == 6.0   # 3 sigma
    assert settings.K_MIN_NEFF == 8.0 and settings.K_V_MAX_C == 0.5


# ---- hold-out groups ------------------------------------------------------------------------------------------------

def test_grouping_merges_two_detections_10_s_apart():
    fits = [{"name": n, "fit": fit(t)} for n, t in (("a", 300.0), ("b", 310.0), ("c", 400.0), ("d", 900.0))]
    assert not pick_events.same_pass(fits[1]["fit"], [fits[0]])      # 10 s apart: two detections, not one pass
    assert kt_fits.group_holdouts(fits) == [[0, 1], [2], [3]]
    chain = [{"name": n, "fit": fit(t)} for n, t in (("x", 350.0), ("y", 300.0), ("z", 325.0), ("w", 380.01))]
    assert kt_fits.group_holdouts(chain) == [[1, 2, 0], [3]]            # windows overlap in a chain; 30.01 s apart
    assert kt_fits.group_holdouts([]) == []
    assert kt_fits.shift_group([300.0, 310.0], 120.0) == [420.0, 430.0]    # one shared shift for the group


# ---- patches (kt_seed.seed_patches) ---------------------------------------------------------------------------------

def _day():
    tr = kt_world.TRUE
    planes = [("t00", kt_world.straight(tr["t_rec"], tr["v"], tr["trk"], tr["r_side"], tr["h"])),
              ("fast", kt_world.straight(tr["t_rec"], 120.0, 0.0, 1500.0, 400.0)),       # outside the speed window
              ("gone", kt_world.straight(tr["t_rec"] + 400.0, 60.0, 30.0, -1500.0, 400.0, t_span=150.0)),  # not
                                                                                       # airborne at the heard time
              ("twin", kt_world.straight(tr["t_rec"], 62.0, 200.0, -1800.0, 500.0))]          # another candidate
    z, cls = kt_world.cache(planes)
    S = common.resample(z, cls, ("prop",))
    return S, S["h"] - settings.GEOID_N                        # flat ground at sea level: hagl = h - GEOID_N


E = {"t_rec": 300.0, "t_tol": 4.0, "v_min": 48.0, "v_max": 74.0, "k_min": 1.8, "k_max": 2.9, "d_min": 700.0,
     "d_max": 3700.0, "f0": 100.0}


def _site_in_patch(S, P, Q, row_fid, site=(kt_world.LAT, kt_world.LON), side=1.0):
    """The true site's (along, across) from the true plane's patch on that side, the patch's half length and across
    range, the nearest of its spots, and the patch index."""
    k = [i for i in range(len(P["fid"])) if P["fid"][i] == row_fid and P["side"][i] == side]
    assert len(k) == 1
    k = k[0]
    de, dn = latlon_to_local_en(site[0], site[1], P["lat"][k], P["lon"][k])
    tr = P["trk"][k]
    along, across = de * np.sin(tr) + dn * np.cos(tr), -de * np.cos(tr) + dn * np.sin(tr)
    m = Q["patch"] == k
    spot = np.min(np.hypot(*latlon_to_local_en(Q["lat"][m], Q["lon"][m], site[0], site[1])))
    return along, across, P["half"][k], (P["r_lo"][k], P["r_hi"][k]), spot, k


def _row_centre(P, k, d, start, e):
    """Where a microphone at slant d is abeam the plane, along the track from the patch's reference point: the plane
    is abeam it at start + t_rec - d / c."""
    return P["gs"][k] * (start + e["t_rec"] - d / settings.C - P["t_c"][k])


def test_the_true_planes_patch_contains_the_true_site():
    S, hagl = _day()
    idx, th = step2_pairs.pick(S, E, hagl, step2_pairs.prefilter(S, E))
    tau = 3.0
    tr = kt_world.TRUE
    d_site = np.hypot(tr["r_side"], tr["h"] - settings.GEOID_N)
    true_fid = int(np.flatnonzero(S["src"] == 0)[0])
    for err in (0.0, 3.0, -3.0):                             # the given start off by up to tau
        P, Q, cnt = kt_seed.seed_patches(S, hagl, idx, th, E, T0 + err, tau)
        fids = set(P["fid"].tolist())
        assert true_fid in fids and cnt["planes"] == 2 and cnt["patches"] == 4     # t00 and twin, both sides
        assert int(np.flatnonzero(S["src"] == 1)[0]) not in fids          # too fast
        assert int(np.flatnonzero(S["src"] == 2)[0]) not in fids          # landed before it
        along, across, half, (rlo, rhi), spot, k = _site_in_patch(S, P, Q, true_fid)
        a0 = _row_centre(P, k, d_site, T0 + err, E)
        assert along - a0 == pytest.approx(-60.0 * err, abs=5.0)                     # the start error, along
        assert abs(along - a0) <= half and rlo <= across <= rhi, (err, along, a0, across, half, rlo, rhi)
        assert half == pytest.approx(60.0 * (tau + E["t_tol"]), rel=1e-6)            # 2 v (tau + t_tol) long
        assert spot <= np.hypot(settings.NODE_STEP, settings.NODE_STEP) / 2          # spots at most NODE_STEP apart
        assert cnt["spots"] == len(Q["lat"]) and set(Q["patch"]) == set(range(cnt["patches"]))
    P, Q, cnt = kt_seed.seed_patches(S, hagl, idx, th, E, T0 + 30.0, tau)            # a clock 30 s off: the patch
    along, across, half, _, spot, k = _site_in_patch(S, P, Q, true_fid)              # moves 30 v along the track
    assert along - _row_centre(P, k, d_site, T0 + 30.0, E) == pytest.approx(-30.0 * 60.0, abs=30.0)
    assert spot > 1000.0


@pytest.mark.parametrize("v, r_side, d_max", [(60.0, 2600.0, 3700.0), (60.0, 1020.0, 3700.0), (100.0, 6900.0, 8000.0),
                                              (100.0, -2970.0, 8000.0)])
def test_a_site_far_from_the_nominal_slant_is_inside_its_patch(v, r_side, d_max):
    """PR-5b review: a microphone at slant d is abeam the plane at start + t_rec - d / c, gs (d_nom - d) / c along the
    track from where a nominal-slant one would be; each across row is centred there. With a wide k window (so d runs
    from about d_lo to d_hi) and the start off by +-tau, the true site stays inside, a spot near it, on either side.
    (Centred on the nominal slant with 3 sigma_t = 1.5 s, the 100 m/s, 6.9 km case put the nearest spot 626 m from
    the site.)"""
    h = 400.0
    e = dict(E, v_min=0.8 * v, v_max=1.2 * v, k_min=1.3, k_max=3.4, d_max=d_max)
    planes = [("t00", kt_world.straight(300.0, v, 90.0, r_side, h))]
    z, cls = kt_world.cache(planes)
    S = common.resample(z, cls, ("prop",))
    hagl = S["h"] - settings.GEOID_N
    idx, th = step2_pairs.pick(S, e, hagl, step2_pairs.prefilter(S, e))
    d_site = np.hypot(r_side, h - settings.GEOID_N)
    d_nom = v ** 2 / (0.5 * (e["k_min"] + e["k_max"]))
    assert abs(d_site - d_nom) > 400.0                                              # far from the nominal slant
    for err in (-3.0, 0.0, 3.0):
        P, Q, _ = kt_seed.seed_patches(S, hagl, idx, th, e, T0 + err, 3.0)
        along, across, half, (rlo, rhi), spot, k = _site_in_patch(S, P, Q, 0, side=np.sign(r_side))
        a0 = _row_centre(P, k, d_site, T0 + err, e)
        assert abs(along - a0) <= half and rlo <= abs(across) <= rhi, (err, along, a0, half)
        assert spot <= np.hypot(settings.NODE_STEP, settings.NODE_STEP) / 2, spot
        m = Q["patch"] == k                                   # every spot: abeam at start + t_rec - d / c +- window
        t_ab = T0 + err + e["t_rec"] - Q["d"][m] / settings.C
        assert np.all(np.abs(Q["t_cpa"][m] - t_ab) <= half / P["gs"][k] + 1e-6)


def test_patch_geometry_is_the_slant_window():
    """Across the track a patch runs from sqrt(d_lo^2 - h^2) to sqrt(d_hi^2 - h^2), d's window at the plane's own
    speed (step 2's strip windows), on both sides, and a region flags the spots outside it (it removes none: the
    region is applied at the verdict)."""
    S, hagl = _day()
    idx, th = step2_pairs.pick(S, E, hagl, step2_pairs.prefilter(S, E))
    P, Q, cnt = kt_seed.seed_patches(S, hagl, idx, th, E, T0, 3.0)
    assert Q["in_region"].all() and cnt["spots_outside_region"] == 0
    for k in range(cnt["patches"]):
        gs, h = P["gs"][k], P["hagl"][k]
        dlo, dhi = max(gs ** 2 / E["k_max"], E["d_min"]), min(gs ** 2 / E["k_min"], E["d_max"])
        assert P["r_lo"][k] == pytest.approx(np.sqrt(dlo ** 2 - h ** 2))
        assert P["r_hi"][k] == pytest.approx(np.sqrt(dhi ** 2 - h ** 2))
        m = Q["patch"] == k
        assert np.all(np.sign(Q["across"][m]) == P["side"][k])
        assert np.allclose(Q["d"][m], np.hypot(Q["across"][m], h))
        assert np.allclose(Q["t_cpa"][m], P["t_c"][k] + Q["along"][m] / gs)
    region = [kt_world.LAT - 0.005, kt_world.LON - 0.2, kt_world.LAT + 0.2, kt_world.LON + 0.2]   # north of the site
    _, Q2, c2 = kt_seed.seed_patches(S, hagl, idx, th, E, T0, 3.0, region)
    assert c2["spots"] == cnt["spots"] and np.array_equal(Q2["lat"], Q["lat"]) and c2["patches"] == cnt["patches"]
    assert 0 < c2["spots_outside_region"] < cnt["spots"] and c2["spots_outside_region"] == (~Q2["in_region"]).sum()
    assert np.array_equal(Q2["in_region"], kt_fits.in_region(Q2["lat"], Q2["lon"], region))
    assert np.all((Q2["lat"][Q2["in_region"]] >= region[0]) & (Q2["lat"][Q2["in_region"]] <= region[2]))
    assert not kt_fits.in_region([kt_world.LAT - 0.01], [kt_world.LON], region)[0]


def test_top_planes():
    cs = np.array([1.0, 5.0, -np.inf, 3.0, 4.0])
    assert kt_score.top_planes(cs, np.array([7, 7, 8, 9, 9]), np.zeros(5, int), 5) == [(0, 7), (0, 9)]
    assert kt_score.top_planes(cs, np.array([7, 7, 8, 9, 9]), np.zeros(5, int), 1) == [(0, 7)]
    assert kt_score.top_planes(cs, np.array([7, 7, 8, 9, 9]), np.zeros(5, int)) == [(0, 7), (0, 9)]


def test_the_fine_pass_runs_more_batches_while_they_give_finalists():
    """PR-5b review: the first K_TOP_PLANES planes by coarse rank are not a cut. A window runs its next batch while the
    last gave a finalist, and stops at a batch without one or when every plane is scored; each finalist records its
    plane's coarse rank."""
    good = {5, 101, 150, 230}                               # trace-consistent planes, three of them below the first 100
    order = {0: list(range(1, 251)), 1: list(range(1001, 1031)), 2: []}
    calls = []

    def run(planes):
        calls.append({w: (fw[0], fw[-1]) for w, fw in planes.items()})
        out = []
        for w, fw in planes.items():
            for f in fw:
                ok = f in good or f == 1001
                out.append({"win": w, "fid1": f, "total": -f, "trace_check": {"consistent": ok}})
        return out

    fin, wst, n_hyp, n_not = kt_score.fine_in_batches(order, 100, run)
    assert calls == [{0: (1, 100), 1: (1001, 1030)}, {0: (101, 200)}, {0: (201, 250)}]
    assert sorted((r["win"], r["fid1"], r["coarse_rank"], r["fine_batch"]) for r in fin) == [
        (0, 5, 5, 1), (0, 101, 101, 2), (0, 150, 150, 2), (0, 230, 230, 3), (1, 1001, 1, 1)]
    assert [x["stop"] for x in wst] == ["every plane scored", "every plane scored", "no plane scored inside the clock"]
    assert [x["fine_planes"] for x in wst] == [250, 30, 0] and [x["batches"] for x in wst] == [3, 1, 0]
    assert n_hyp == 280 and n_not == 275
    good.discard(230)
    fin, wst, _, _ = kt_score.fine_in_batches({0: list(range(1, 251))}, 100, run)
    assert wst[0]["stop"] == "a batch without a finalist" and wst[0]["batches"] == 3   # batch 3 ran, found none
    fin, wst, _, _ = kt_score.fine_in_batches({0: list(range(1, 251))}, 300, run)
    assert wst[0]["batches"] == 1 and len(fin) == 3
    good.discard(5)                                         # nothing in the first batch: it stops there
    fin, wst, _, _ = kt_score.fine_in_batches({0: list(range(1, 251))}, 100, run)
    assert wst[0]["batches"] == 1 and fin == [] and wst[0]["stop"] == "a batch without a finalist"


# ---- the K folder and the steps -------------------------------------------------------------------------------------

def test_steps_2_to_5_refuse_mode_k():
    modes.not_in_k(None, "step2_pairs.py")
    modes.not_in_k({"mode": "C"}, "step2_pairs.py")
    with pytest.raises(SystemExit, match=r"kt_seed\.py and kt_score\.py"):
        modes.not_in_k({"mode": "K"}, "step4_score.py")
    for f in ("step2_pairs.py", "step3_quiet.py", "step4_score.py", "step5_holdout.py"):
        head = (US / f).read_text().split("\ndef main():\n", 1)[1].splitlines()[:2]
        assert any(ln.strip().startswith(f'not_in_k(RUN, "{f}")') for ln in head), f   # main's first lines


def test_k_folders_are_not_mode_as_outputs(tmp_path):
    """A K folder made before mode A wrote anything (the picker stopped) does not make A's folder look old."""
    (tmp_path / "K-0123456789ab").mkdir()
    (tmp_path / "K-0123456789ab" / "k_base.json").write_text("{}")
    assert not common._has_outputs(tmp_path)
    (tmp_path / "pairs.npz").write_text("x")
    assert common._has_outputs(tmp_path)


def test_k_base_stands_in_for_a_missing_config(tmp_path):
    w = kt_world.build(tmp_path / "w", n_traffic=0)
    env = dict(os.environ, WALK_DATA=str(w["walk"]))
    r = subprocess.run([sys.executable, "modes.py", "kbase", str(w["inputs"]), "--name", "syn", "--date", "2024-01-01",
                        "--spec", str(w["work"] / "syn.spec.npz"), "--boxes", str(w["work"] / "syn.boxes.json"),
                        "--repo", str(w["root"])], cwd=US, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    salt = modes.kc_salt(w["walk"])
    tag = f"K-{modes.input_hash(modes.load(w['inputs']), salt)}"
    base = json.loads((w["walk"] / "us" / "syn" / tag / "k_base.json").read_text())
    assert base["name"] == "syn" and base["rec_len"] == kt_world.REC_LEN and base["spec"] == "work/syn.spec.npz"
    assert base["events"] == [] and base["detections"] == [[260.0, 330.0]] and base["date"] == "2024-01-01"
    assert (w["walk"] / "us" / "syn" / tag / "VERSION").read_text().split()[0] == "v3.2.1"
    got = modes.k_base(w["rec"], w["walk"], {"INPUTS": str(w["inputs"])})
    assert got == base
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"start_utc": T0, "tol_s": 60}))
    with pytest.raises(SystemExit, match="no K run"):              # v3.2.1: K is the fallback over tol <= 15 s
        modes.k_base(w["rec"], w["walk"], {"INPUTS": str(c)})
    with pytest.raises(SystemExit, match="mode C searches pairs"):
        modes.k_base(w["rec"], w["walk"], {"INPUTS": str(c), "INPUTS_MODE": "C"})
    with pytest.raises(SystemExit, match="no mode K base"):
        modes.k_base(w["rec"], tmp_path / "other_walk", {"INPUTS": str(w["inputs"])})
    code = "import common, json; print(json.dumps([common.CFG['name'], common.RUN['mode'], str(common.WORK)]))"
    r = subprocess.run([sys.executable, "-c", code], cwd=US, capture_output=True, text=True,
                       env=dict(env, RECORDING=str(w["rec"]), INPUTS=str(w["inputs"])))
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["syn", "K", str((w["walk"] / "us" / "syn" / tag).resolve())]
    r = subprocess.run([sys.executable, "-c", code], cwd=US, capture_output=True, text=True,
                       env={k: v for k, v in env.items() if k not in ("INPUTS", "INPUTS_MODE")} | {
                           "RECORDING": str(w["rec"])})
    assert r.returncode != 0 and "config.json" in r.stderr                     # mode A still needs its config


def test_mode_k_on_a_one_fly_over_recording_produces_finalists(tmp_path):
    """The picker kept one fly-over and stopped ("the search needs two"): mode A has nothing to search. Mode K seeds a
    search with that one fit and, with the start known to 3 s (given 2 s off), puts finalists on the true plane next
    to the true site (along the track only as well as the clock allows: +-v (tau + CLOCK_SLACK))."""
    w = kt_world.build(tmp_path / "w")
    r = subprocess.run([sys.executable, str(US / "tests" / "kt_e2e.py"), str(w["root"])], cwd=US, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    work = next((w["walk"] / "us" / "syn").glob("K-*"))
    seeds = json.loads((work / "seeds_k.json").read_text())
    assert [f["name"] for f in seeds["fits"]] == ["c1"] and seeds["groups"] == [["c1"]]
    assert {d["tag"] for d in seeds["dropped"]} == {"c2", "c3"}
    assert seeds["seeds"][0]["spots"] > 0 and "spots" in r.stdout
    P = np.load(work / "patches_k.npz")
    true = P["row"] == 0                                          # the true plane's cache row
    assert true.any() and set(P["side"][true]) == {-1.0, 1.0}
    d = np.hypot(*latlon_to_local_en(P["lat"][true], P["lon"][true], kt_world.LAT, kt_world.LON))
    assert d.min() <= np.hypot(settings.NODE_STEP, settings.NODE_STEP) / 2      # a spot of its patch at the site
    ranked = json.loads((work / "ranked_k.json").read_text())
    fin = ranked["finalists"]
    assert fin and all(f["seed"] == "c1" and f["window"] == "given" for f in fin)
    assert all(abs(f["rec_start_utc"] - (T0 + 2.0)) <= 3.0 + settings.CLOCK_SLACK for f in fin)
    assert all(f["trace_check"]["consistent"] is True for f in fin)
    tf = [f for f in fin if f["hex"] == "t00"]
    dist = [float(np.hypot(*latlon_to_local_en(f["lat"], f["lon"], kt_world.LAT, kt_world.LON))) for f in tf]
    assert min(dist) <= 60.0 * (3.0 + settings.CLOCK_SLACK) + 200.0, dist
    assert ranked["run"]["mode"] == "K" and ranked["seeds"][0]["finalists"] == len(fin)
    assert seeds["base"] == "k_base.json" and seeds["fits"][0]["group"] == 0 and P["in_region"].all()
    assert seeds["falling_boxes"] == {"falling": 1, "tried": 1, "untried": 0, "max_try": 25}
    assert all(f["group"] == 0 and f["in_region"] is True and f["coarse_rank"] >= 1 for f in fin)
    assert not (w["walk"] / "us" / "syn" / "ranked.json").exists()             # nothing written into mode A's folder


def test_mode_k_with_a_config_two_seeds_and_two_windows(tmp_path):
    """PR-5b review: with a config.json (one kept event, E1), K also seeds the second heard pass (a dropped row it
    admits), leaves out the picker's kept row that is E1 and a merged box's replaced part, and searches two clock
    windows (the given start and an alternative 600 s earlier): every finalist lies inside the window it names, each
    seed finds its own true plane near the site, and the two seeds are two hold-out groups."""
    w = kt_world.build(tmp_path / "w", n_traffic=12, config=True)
    r = subprocess.run([sys.executable, str(US / "tests" / "kt_e2e.py"), str(w["root"])], cwd=US, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    work = next((w["walk"] / "us" / "syn").glob("K-*"))
    assert not (work / "k_base.json").exists()
    seeds = json.loads((work / "seeds_k.json").read_text())
    assert [(f["name"], f["source"], f["group"]) for f in seeds["fits"]] == [("E1", "kept", 0), ("c4", "admitted", 1)]
    assert {d["tag"]: d["why"][0] for d in seeds["dropped"]} == {
        "c1": "same pass as one already taken", "c2": "n_eff 3.0 < 8", "c3": "no fit", "c5": "replaced by c1+c5"}
    assert seeds["base"] == "config.json" and seeds["groups"] == [["E1"], ["c4"]]
    labels = [x["label"] for x in seeds["run"]["windows"]]
    assert len(labels) == 2 and [(x["seed"], x["window"]) for x in seeds["seeds"]] == [
        (s, lab) for s in ("E1", "c4") for lab in labels]
    ranked = json.loads((work / "ranked_k.json").read_text())
    start = {x["label"]: T0 + 2.0 + x["offset_s"] for x in ranked["run"]["windows"]}
    fin = ranked["finalists"]
    assert {f["seed"] for f in fin} == {"E1", "c4"}
    for f in fin:                                             # the window each finalist names is the one it used
        assert abs(f["rec_start_utc"] - start[f["window"]]) <= 3.0 + settings.CLOCK_SLACK, f["window"]
        assert f["clock_offset_s"] == pytest.approx(f["rec_start_utc"] - start[f["window"]])
        assert f["group"] == {"E1": 0, "c4": 1}[f["seed"]] and f["trace_check"]["consistent"] is True
    for seed, hexid in (("E1", "t00"), ("c4", "t50")):
        tf = [f for f in fin if f["seed"] == seed and f["hex"] == hexid]
        assert tf and all(f["window"] == "given" for f in tf), seed
        dist = [float(np.hypot(*latlon_to_local_en(f["lat"], f["lon"], kt_world.LAT, kt_world.LON))) for f in tf]
        assert min(dist) <= 60.0 * (3.0 + settings.CLOCK_SLACK) + 200.0, (seed, dist)
    for st in ranked["seeds"]:
        assert [x["window"] for x in st["windows"]] == labels and all(x["stop"] for x in st["windows"])
