"""v3.1.1 (PLAN_v3.2 PR-4b): step 5's speed window HOLD_V is 15 m/s to V_MAX x V_WINDOW = 186 m/s (v3.1: 15-120).
Where the bound comes from (afg's plausibility cut and its search window, read from afg itself), that it follows
V_MAX instead of being a literal, and what pass 1 does with it: planes between 120 and 186 m/s are matched in the
test, in the luck null and in n_hour alike, faster and slower ones are not, and every v3.1 tuple stays."""
import ast
import inspect
import math

import numpy as np
import pytest
import step5_holdout as s5
from scipy.spatial import cKDTree

import common

from afg import physics
from flyloc import geo

import settings

LAT, LON, REC0 = 38.0, -97.0, 946728000.0   # arbitrary synthetic spot and epoch (as the other step 5 tests)
DT = 4.0                                     # common.resample's step


# ---- the bound and its source ---------------------------------------------------------------------------------

def test_holdv_is_15_to_186_mps():
    assert settings.HOLD_V == (15.0, settings.V_MAX * settings.V_WINDOW)
    assert settings.HOLD_V[1] == pytest.approx(186.0, abs=1e-9)
    assert common.HOLD_V is settings.HOLD_V and s5.HOLD_V is settings.HOLD_V
    assert common.V_WINDOW is settings.V_WINDOW


def test_v_window_is_afgs_narrowest_search_window():
    """1.24 = 1 + afg search_constraints' default v_rel_margin (0.20) + c_rel_uncert (0.04), read from afg."""
    par = inspect.signature(physics.search_constraints).parameters
    assert par["v_rel_margin"].default == 0.20 and par["c_rel_uncert"].default == 0.04
    assert pytest.approx(1 + par["v_rel_margin"].default + par["c_rel_uncert"].default, abs=1e-12) == settings.V_WINDOW


def test_v_max_is_afgs_plausibility_cut():
    assert inspect.signature(physics.plausibility).parameters["v_max"].default == settings.V_MAX == 150.0


@pytest.mark.parametrize("sv", [0.0, 1.0, 5.0, 20.0])
def test_afgs_search_window_for_a_fit_at_v_max_ends_at_or_above_holdv(sv):
    """A fit at V_MAX gets afg's speed window up to exactly HOLD_V[1] when its speed is well determined, and wider
    when it is not: step 5 never refuses a plane afg's own search would match to its narrowest window."""
    fit = {"v": settings.V_MAX, "d": 1500.0, "f0": 100.0, "t_cpa_rx": 500.0,
           "sigma": {"v": sv, "d": 50.0, "t_cpa_rx": 1.0, "f0": 0.1}}
    top = physics.search_constraints(fit)["v_max"]
    assert top >= settings.HOLD_V[1] - 1e-9
    if 3 * sv <= 0.20 * settings.V_MAX:                          # the relative margin is the larger one
        assert top == pytest.approx(settings.HOLD_V[1], abs=1e-9)


def test_holdv_is_defined_from_v_max_not_a_literal():
    """settings.py builds HOLD_V's top from V_MAX and V_WINDOW, so a change to V_MAX moves it too."""
    src = (common.HERE / "settings.py").read_text()
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "HOLD_V" for t in n.targets))
    assert isinstance(node.value, ast.Tuple)
    lo, hi = node.value.elts
    assert isinstance(lo, ast.Constant) and lo.value == 15.0
    assert isinstance(hi, ast.BinOp) and {n.id for n in ast.walk(hi) if isinstance(n, ast.Name)} == {"V_MAX",
                                                                                                         "V_WINDOW"}
    assert "V_MAX = 150.0" in src                                 # the anchor the replace below needs
    ns = {}
    exec(compile(src.replace("V_MAX = 150.0", "V_MAX = 100.0", 1), "settings.py", "exec"), ns)
    assert ns["HOLD_V"] == (15.0, 100.0 * 1.24)


def test_heard_mode_and_step5_share_the_bound():
    """PLAN_v3.2 PR-1b's guard for "unknown" jets reuses 4b's bound: one number, not two. Both are written as
    V_MAX x V_WINDOW in settings.py (AST), so neither can drift from the other."""
    assert settings.HOLD_V[1] == settings.UNKNOWN_JET_GS
    tree = ast.parse((common.HERE / "settings.py").read_text())
    exprs = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("HOLD_V",
                                                                                                  "UNKNOWN_JET_GS"):
            exprs[n.targets[0].id] = ast.dump(n.value.elts[1] if n.targets[0].id == "HOLD_V" else n.value)
    want = ast.dump(ast.parse("V_MAX * V_WINDOW", mode="eval").body)
    assert exprs == {"HOLD_V": want, "UNKNOWN_JET_GS": want}


# ---- pass 1 with the window ------------------------------------------------------------------------------------

def _piece(fid, src, t_cpa, v, side, h=300.0, span=300.0):
    """A straight piece flying east at ground speed v, closest to (LAT, LON) at UTC REC0 + t_cpa, side m north."""
    t = np.arange(t_cpa - span, t_cpa + span, DT)
    lat, lon = geo.offset(np.full(t.size, LAT), np.full(t.size, LON), v * (t - t_cpa), np.full(t.size, side))
    return {"fid": np.full(t.size, fid), "t": REC0 + t, "lat": lat, "lon": lon, "h": np.full(t.size, h),
            "gs": np.full(t.size, float(v)), "src": src}


def _day(*pieces):
    S = {k: np.concatenate([p[k] for p in pieces]) for k in ("fid", "t", "lat", "lon", "h", "gs")}
    S["src"] = np.array([p["src"] for p in pieces])
    X = geo.ecef(S["lat"], S["lon"], S["h"])
    return S, X, cKDTree(X)


def _spot(ids):
    return {"lat": LAT, "lon": LON, "elev": 28.0, "rec_start_utc": REC0, "holdout_ids": list(ids)}


def _heard(t_cpa, side, h=300.0):
    return t_cpa + math.hypot(side, h) / common.C


# speeds (m/s), one piece each, heard 300 s apart: below, at and above each end of v3.1's and v3.1.1's windows
SPEEDS = [10.0, 15.0, 60.0, 120.0, 121.0, 150.0, 180.0, settings.V_MAX * settings.V_WINDOW, 190.0, 250.0]


def _fast_day():
    pieces = [_piece(k, 50 + k, 200.0 + 300.0 * k, v, 700.0 + 50.0 * k) for k, v in enumerate(SPEEDS)]
    return (*_day(*pieces), [_heard(200.0 + 300.0 * k, 700.0 + 50.0 * k) for k in range(len(SPEEDS))])


@pytest.mark.parametrize("traced", [True, False])
def test_pass1_matches_planes_inside_the_window_only(traced):
    """One hold-out per piece, heard 3 s after it: a plane is matched exactly when 15 <= gs <= 186 m/s (both ends
    included, as in v3.1), traced or timing-only alike."""
    S, X, tree, heard = _fast_day()
    fly = [{"t": t + 3.0, "trace": ([0.0], [1.0]) if traced else None} for t in heard]
    r = _spot(range(len(SPEEDS)))
    timing, null, minima = s5.pass1([r], fly, [set()] * len(fly), S, X, tree)
    got = sorted({j for _, j, *_ in timing})
    assert got == [k for k, v in enumerate(SPEEDS) if 15.0 <= v <= settings.HOLD_V[1]]
    assert [SPEEDS[j] for j in got] == [15.0, 60.0, 120.0, 121.0, 150.0, 180.0, settings.HOLD_V[1]]
    assert null == []
    assert minima[0]["n_hour"] == len(got)                       # n_hour counts the same window (one per piece)
    assert r["holdout_chance_each"] == pytest.approx(min(1.0, len(got) / (s5.REC_LEN + 7200.0) * 2 * s5.HOLD_TOL))


def test_the_luck_null_uses_the_same_window():
    """A traced hold-out moved by luck shift q meets each plane where the test would: a plane at 150 or 180 m/s is
    a luck trial (v3.1: never), one at 190 m/s is not."""
    q = 4
    sh = float(s5.SHIFTS[q])
    S, X, tree = _day(*[_piece(k, 60 + k, 1500.0 + sh + 40.0 * k, v, 900.0) for k, v in
                        enumerate((60.0, 150.0, 180.0, 190.0))])
    fly = [{"t": _heard(1500.0 + 40.0 * k, 900.0), "trace": ([0.0], [1.0])} for k in range(4)]
    r = _spot(range(4))
    _, null, _ = s5.pass1([r], fly, [{q}] * 4, S, X, tree)
    assert sorted((j, row) for _, j, qq, row, *_ in null if qq == q) == [(0, 60), (1, 61), (2, 62)]
    moved = [{"t": f["t"] + sh, "trace": f["trace"]} for f in fly]       # the test at the moved times: the same
    timing, _, _ = s5.pass1([_spot(range(4))], moved, [set()] * 4, S, X, tree)
    assert sorted((j, row) for _, j, row, *_ in timing) == [(0, 60), (1, 61), (2, 62)]


def test_v31s_tuples_stay_and_only_planes_above_120_mps_are_added(monkeypatch):
    """Against pass 1 with v3.1's window (15-120 m/s), the new window keeps every old tuple exactly, and every new
    one is a plane flying above 120 m/s and at most 186 m/s."""
    g = np.random.default_rng(11)                                 # choice: an arbitrary seed
    pieces, fly = [], []
    for k in range(40):
        t_cpa, side, v = g.uniform(-600.0, 3000.0), g.uniform(-8000.0, 8000.0), g.uniform(20.0, 230.0)
        pieces.append(_piece(k, 100 + k, t_cpa, v, side, h=g.uniform(200.0, 1500.0)))
        if g.random() < 0.6:
            fly.append({"t": _heard(t_cpa, side) + g.uniform(-10.0, 10.0),
                        "trace": ([0.0], [1.0]) if g.random() < 0.7 else None})
    S, X, tree = _day(*pieces)
    oks = [set(g.choice(len(s5.SHIFTS), 6, replace=False).tolist()) if f["trace"] else set() for f in fly]
    spots = [{**_spot(range(len(fly))), "lat": float(la), "lon": float(lo)} for la, lo in
             (geo.offset(LAT, LON, *g.uniform(-2000.0, 2000.0, 2)) for _ in range(3))]
    new = s5.pass1([dict(r) for r in spots], fly, oks, S, X, tree)
    monkeypatch.setattr(s5, "HOLD_V", (15.0, 120.0))
    old = s5.pass1([dict(r) for r in spots], fly, oks, S, X, tree)
    gs_of = {int(p["src"]): float(p["gs"][0]) for p in pieces}
    for a, b, row in ((old[0], new[0], 2), (old[1], new[1], 3)):  # timing, null; row: the cache row's position
        assert set(a) <= set(b)
        added = set(b) - set(a)
        assert all(120.0 < gs_of[x[row]] <= settings.HOLD_V[1] for x in added)
    assert len(new[0]) > len(old[0]) and len(new[1]) > len(old[1])  # the day has fast planes that now count
    assert all(mn["n_hour"] >= mo["n_hour"] for mn, mo in zip(new[2], old[2]))


def test_holdout_diag_counts_minima_at_a_matched_speed_with_the_same_window():
    """holdout_diag's minima rows flag the minima step 5 matches by speed (last column), with HOLD_V's bounds."""
    S, X, tree = _fast_day()[:3]
    o = geo.ecef(LAT, LON, 0.0)
    idx = np.asarray(tree.query_ball_point(o, s5.HOLD_R), np.int64)
    rng = np.linalg.norm(X[idx] - o, axis=1)
    mrow = {}
    s5.minima_row(mrow, X, S, idx, rng, o, REC0)
    speed_ok = {SPEEDS[p]: n_spd for p, _row, _n, _edge, n_spd in mrow["pieces"]}
    assert speed_ok == {v: int(15.0 <= v <= 186.0 + 1e-9) for v in SPEEDS}
