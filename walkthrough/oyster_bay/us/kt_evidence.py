"""v3.2 modes K and C, evidence (PLAN_v3.2 §1.2 step 4, §1.3, PR-1b's role, PR-5c): how much the rest of the recording
confirms each finalist, and how often luck would do as well.

Hold-outs. Every fit K admits (kt_fits.load_fits: the picker's kept fits and every other traced, falling detection)
is a hold-out, and fits heard within K_GROUP_GAP = 2 HOLD_TOL of each other form one group (kt_fits.group_holdouts):
one test, confirmed when any member is, scored as the best of the group. A finalist holds out every group but its
own search's: in K every group but its seed's (a seed's whole group is not evidence for it); in C every group with
no member that is one of its search's two fly-overs (the picker's same_pass, or the same fit file). Mode C searches
v3.1's kept set (step 3's quiet windows need it), and the extra detections enter here only (PLAN_v3.2 §1.3).

The test is step 5's, unchanged: pass1 (every local range minimum of every ADS-B piece within HOLD_R of the spot,
heard within +-HOLD_TOL, at a speed inside HOLD_V) and curve_check against the group's traced ridges (ok_rule).

Luck. The same test with the group moved to 52 wrong times, K_SHIFTS: a 30 s grid of non-overlapping +-HOLD_TOL
windows tiling 120..900 s either way (step 5's range; 52 = 2 (900 - 120) / 30). The whole group moves by one shared
shift (kt_fits.shift_group), and a shift that lands a member within HOLD_TOL + 5 s of a fly-over of another group is
skipped, as step 5 skips it. Per group and finalist, q_own = (lucky shifts + 1) / (shifts + 1); pooled over every
finalist that holds the group out, q_pool = (sum of lucky shifts + 1) / (sum of shifts + 1); the finalist's q is
max(q_pool, q_own) (PLAN_v3.2 §1.2 step 4): a busy spot cannot borrow a quiet spot's luck rate.

Heard planes (PLAN_v3.2 PR-1b, its role in K/C). At every finalist, quiet_heard.check_spot asks every non-jet airframe
in range (QUIET_R) whether its own tone is in the recording, every pass, with the finalist's clock: in K the given
window's start, its clock slip +-tau instead of the 6 s that a pair's clock needs; in C the pair's clock and the 6 s.
Quiet time is the recording less the finalist's own search fly-overs' spans (step 3's heard mode). A pass the test
could judge (its statistic ran: finite z) is a hold-out with q = 1 / (wrong-time blocks + 1), its rank among the
test's own wrong-time null: "heard" needs it to beat every block. It is confirmed when "heard". A heard pass within
K_GROUP_GAP of a detection group's member joins that group (one plane at one time counts once, and a pass 15-30 s
from a detection may be that detection's own ridge); the group's q is then the union bound min(1, q_group + the
joined passes' q). Other heard passes chain by K_GROUP_GAP into groups of their own. An "unheard" airframe is never
evidence against a site: it only turns "located" into "ambiguous" (PLAN_v3.2 §1.2 step 6, PR-1b).

The pass test instead (v3.2 PR-5f, KC_PASS_TEST=pass; pass_test.py). One measurement per predicted pass: every pass
of every non-jet airframe within HOLD_R heard inside the recording, its Doppler curve's best-pitch brightness laid at
every placement of the recording, the finalist's own search fly-overs' stretches masked identically at every placement,
and an exchangeable rank: found when it ranks among the best PT_ALPHA = 1/53 of the valid placements, q its exact luck
rate (the share of placements that would pass). A found pass is a hold-out where a heard pass is (combine(), one
airframe once), but chained by its curve's reach (combine_pass, the PR-5f
review): two passes are one test when |t_i - t_j| <= min(half_i, half_j) + w x hop, and a pass joins a detection
group within min(half, CURVE_HALF) + w x hop of a member (never less than K_GROUP_GAP), since one tone can make passes
up to a curve's length apart "found". Every pass of a finalist's own search airframes is skipped (own_search_rows,
step 6's rule). An "unheard" airframe (within QUIET_R, not found, a test tone at the faintest kept fly-over's level
would have been) only downgrades located, as before, but at the answer's representative only (the best sub-answer's,
whose evidence the answer scores), not at any member: the any-member rule (V3.2.md c9) was set for the heard test,
whose 16-spot ring up to 1 km absorbs a member's spot error; the pass test has no ring, so each extra member up to
MERGE_KM away would be one more chance to lose "located". The offset scan reads the same statistic at each offset
(pass_test.found_at).
KC_PASS_TEST=heard (the default, settings.py) is the heard test above, its code path unchanged; KC_PASS_TEST=off uses
neither (no heard/pass evidence, no unheard downgrade). The mode is recorded in evidence_k.json ("pass_test"), and
kt_verdict refuses evidence made with another mode than KC_PASS_TEST.

Answers. Finalists within MERGE_KM and MERGE_S of each other (step 5's numbers, any seed or search, chained; the
answer's diameter is reported) are one answer, scored by sub-answer (answer_subs):
  - in K, one sub-answer per seed group: a member found through seed group s holds out every group but s, and two
    seeds' finalists on one site are one coincidence (if a wrong site of seed A confirms B, seed B's finalist next to
    it confirms A almost for free), so the union of their groups is never taken: the answer is its best sub-answer,
    its p_luck the union bound over its sub-answers (answer_p: min(1, p_best + each other sub-answer's chance to
    reach p_best)). Two fly-overs at a known time are worth about one hold-out (PLAN_v3.2 §1);
  - in C, one sub-answer: v3.1's union rule across searches (step 5).
A sub-answer's group is confirmed when any member holding it out confirms it, so its luck counts a shift as lucky
when any such member is lucky there: q = max(q_pool, (|union of lucky shifts| + 1) / (shifts + 1)) (answer_det).
Its heard passes are its representative's (most confirmed detection groups, then the audio total: chosen without
the heard test, so the heard null prices it). Its evidence is the sum of ln(1/q) over its confirmed items, and
p_luck the chance that luck alone, each item lucky with chance q independently, gives at least that much: an exact
dynamic program over the evidence sums (luck_dist; the enumeration of step5_holdout.p_luck is O(2^n), and p_reach's
O(4^n)). E[others] = the sum over every other answer with something to test, confirming or not (step 5's rule), of
the chance that luck gives it a p_luck at most the best one's (answer_reach). PLAN_v3.2 §1.2 step 4 says "every
patch group that confirms anything": that sum conditions on the competitors' outcomes (it left a luck-only run
"located" most of the time), so it is only reported, as e_others_confirming. With a region (inputs.json), the best
answer is taken among the answers inside it, and the best one outside is reported (PLAN_v3.2 §1).
  located      one best answer (in the region), E[others] < KC_E_OTHERS_MAX (step 5's bar), no unheard airframe
  ambiguous    best answers tied on p_luck, E[others] at the bar or more, or an unheard airframe at the best answer (at
               any member with the heard test, at its representative with the pass test)
  not located  no answer confirms anything
Logged only, never in the verdict (PLAN_v3.2 PR-5, §1.2 step 6): the audio margin (audio_margin: v3.1's (#1 - #2) /
#1 per search and at the best answer; kt_verdict.py reports it), graded hold-out p-values (per
finalist and group: the rank of its best curve-check rms among its luck trials' best rms) and a pitch-step ordering
(the confirming answers ordered by the groups they confirm only with a pitch step, then p_luck).
This is the K/C run's own verdict; kt_verdict.py adds the offset scan and mode A when it ran (PLAN_v3.2-exact §3).

Offset scan (PLAN_v3.2 §1.4 check 2; fair since v3.2.1). At the representative site of each of the KC_SCAN_TOP best
answers (the best first; scan_answers), every one of its groups and heard passes is scored again with the start moved
by delta over scan_grid's offsets, with no time gate: E(delta) = the sum of ln(1/q) over the groups confirmed at that
start (the curve check, and the heard test's statistic against its own null at that clock). The given start's window
(every offset within +-(tau + CLOCK_SLACK), the window K's and C's scorer searches) is ranked by its best E against
same-width windows of other starts tiled out to +-KC_SCAN_REACH (900 s, the luck null's range): p = (1 + other
windows at least as good) / (others + 1), flagged when p > KC_SCAN_P_MAX (0.5). The day's positions are built once
for all scans (scan_day). evidence_k.json: "scans" (one per scanned answer) and "scan" (the best answer's).

Output: WORK/evidence_k.json. Modes K and C only; mode A never reaches this file.
"""
import multiprocessing as mp
import time
from dataclasses import replace

import numpy as np
from numpy.lib.stride_tricks import as_strided
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import quiet_heard as qh
from common import (
    CFG,
    CLOCK_SLACK,
    GEOID_N,
    GUARD,
    HOLD_TOL,
    K_GROUP_GAP,
    K_SHIFT_RANGE,
    K_SHIFT_STEP,
    KC_DP_MAX_STATES,
    KC_DP_RES,
    KC_E_OTHERS_MAX,
    KC_PASS_TEST,
    KC_SCAN_HALF_POINTS,
    KC_SCAN_MIN_WINDOWS,
    KC_SCAN_P_MAX,
    KC_SCAN_REACH,
    KC_SCAN_STEP,
    KC_SCAN_TOP,
    KC_VERSION,
    NAME,
    PICK_WORK,
    QUIET_R,
    QUIET_WORKERS,
    REC,
    REC_LEN,
    RUN,
    SPEC,
    WORK,
    afg_tracks,
    day_samples,
    ecef_day,
    load_cache,
    read_json,
    read_trace,
    write_json,
)

from afg.tracks import Flights, Resampled
from flyloc import geo

from kt_fits import group_holdouts, in_region, load_fits
from modes import PARKED_K, describe
from modes import pass_test_mode as modes_pass_test_mode

BALL_MARGIN = 100.0                              # m, step3_quiet.BALL_MARGIN: a pass can dip inside between samples
G = {}                                           # read-only state the heard workers inherit when they fork


def shift_grid(rng=K_SHIFT_RANGE, step=K_SHIFT_STEP):
    """The luck null's shifts: the centres of the step-wide windows tiling rng (s) either way, negative first. With
    step 5's 120..900 s and 30 s (2 HOLD_TOL): 135, 165, .., 885 s, 2 x 26 = 52 shifts whose +-HOLD_TOL windows never
    overlap (PLAN_v3.2 PR-5)."""
    n = int(round((rng[1] - rng[0]) / step))
    return tuple(sign * (rng[0] + step * (k + 0.5)) for sign in (-1.0, 1.0) for k in range(n))


K_SHIFTS = shift_grid()


# ---- p_luck as a dynamic program --------------------------------------------------------------------------------

def _w(q):
    """Step 5's evidence weight of one confirmation: ln(1 / q), q clipped to [1e-9, 1]."""
    return np.log(1.0 / np.clip(np.asarray(q, float), 1e-9, 1.0))


def luck_dist(q, w, res=KC_DP_RES, max_states=KC_DP_MAX_STATES):
    """The distribution of luck's evidence: hold-out j is lucky with chance q[j], independently, and is then worth
    w[j] >= 0. Returns (sums ascending, their probabilities, the grid used). One hold-out at a time, the sums so far
    with and without it; sums within res of each other are merged (res = KC_DP_RES: exact up to float rounding), and
    while more than max_states sums remain the grid coarsens x10 (then a sum is good to n x res / 2)."""
    s, p = np.zeros(1), np.ones(1)
    for qj, wj in zip(np.asarray(q, float), np.asarray(w, float)):
        s, p = np.concatenate([s, s + wj]), np.concatenate([p * (1.0 - qj), p * qj])
        while True:
            key = np.round(s / res).astype(np.int64)
            u, inv = np.unique(key, return_inverse=True)
            if len(u) <= max_states:
                break
            res *= 10.0
        s, p = u * res, np.bincount(inv.ravel(), weights=p, minlength=len(u))
    return s, p, res


def _tol(n, res_used, res=KC_DP_RES):
    """The tolerance a luck_dist sum is compared with: the enumeration's 1e-9 on the exact grid; once the grid has
    coarsened (res_used > res), each of the n snaps may have moved a sum by res_used / 2, so n res_used / 2."""
    return 1e-9 if res_used <= res * (1 + 1e-9) else max(1e-9, 0.5 * n * res_used)


def p_luck_dp(q, w, e_min, **kw):
    """step5_holdout.p_luck over every hold-out of q, w: the chance that luck confirms a non-empty set worth at least
    e_min (1 when e_min <= 0), with its 1e-9 tolerance; on a coarsened grid the tolerance is n res / 2 (_tol), so the
    snapped value never understates p_luck."""
    if e_min <= 0:
        return 1.0
    q = np.asarray(q, float)
    s, p, res = luck_dist(q, w, **kw)
    th = e_min - _tol(q.size, res, kw.get("res", KC_DP_RES))
    out = float(p[s >= th].sum())
    if th <= 0:                                      # the enumeration never counts the empty set
        out -= float(np.prod(1.0 - q))
    return max(out, 0.0)


def p_reach_dp(q, w, p_star, **kw):
    """step5_holdout.p_reach over every hold-out of q, w: the chance that luck gives a non-empty confirmed set whose
    p_luck is at most p_star (+1e-12), from one pass of luck_dist: p_luck is the distribution's tail from a sum. On a
    coarsened grid each set's p_luck is taken from s + 2 tol (_tol), a lower bound, so p_reach is never understated."""
    q = np.asarray(q, float)
    if q.size == 0:
        return 0.0
    s, p, res = luck_dist(q, w, **kw)
    tol = _tol(q.size, res, kw.get("res", KC_DP_RES))
    th = s - 1e-9 if tol <= 1e-9 else s + 2.0 * tol
    empty = float(np.prod(1.0 - q))
    tail = np.concatenate([np.cumsum(p[::-1])[::-1], [0.0]])
    pl = tail[np.searchsorted(s, th, "left")]
    pl = np.where(th <= 0, pl - empty, pl)           # p_luck never counts the empty set ...
    pl = np.where(s <= 0, 1.0, pl)                   # ... and is 1 at evidence 0
    mass = p.copy()
    mass[0] -= empty if s[0] == 0 else 0.0           # the empty set is not an answer's confirmation
    return float(max(mass[pl <= p_star + 1e-12].sum(), 0.0))


# ---- hold-outs and their luck --------------------------------------------------------------------------------------

def fly_entry(fit, half=None):
    """A kt_fits fit as step 5's fly-over (step5_holdout.flyovers' fields): name, time, traced ridge within
    +-CURVE_HALF, f0, rms, speed."""
    import step5_holdout as s5
    half = s5.CURVE_HALF if half is None else half
    fi = fit["fit"]
    t0 = float(fi["t_cpa_rx"])
    t, f = read_trace(fit["trace_csv"]).T
    sel = np.abs(t - t0) <= half
    return {"name": fit["name"], "fit": fit.get("fit_json"), "t": t0, "trace": (t[sel], f[sel]), "f0": float(fi["f0"]),
            "rms": float(fi["rms_hz"]), "v": float(fi["v"])}


def group_shifts(fly, groups, shifts=K_SHIFTS):
    """Per group, the shifts (indices into shifts) its luck null uses: the whole group moves together, and a shift is
    skipped when it lands a member within HOLD_TOL + 5 s of a fly-over of another group (step 5's rule)."""
    out = []
    for g in groups:
        others = [fly[k]["t"] for k in range(len(fly)) if k not in g]
        out.append({q for q, sh in enumerate(shifts)
                    if all(abs(fly[j]["t"] + sh - t) > HOLD_TOL + 5.0 for j in g for t in others)})
    return out


def luck_q(lucky, n_shifts, held):
    """Per finalist and group: q = max(pooled q, the finalist's own q) (PLAN_v3.2 §1.2 step 4). lucky[i][g]: shifts at
    which luck confirmed group g at finalist i; n_shifts[g]: shifts tried per finalist; held[i]: the groups finalist i
    holds out. Returns (q_used, q_own, q_pool): q_used and q_own as {(i, g): q}, q_pool as {g: q}."""
    q_own, num, den = {}, {}, {}
    for i, gs in enumerate(held):
        for g in gs:
            q_own[(i, g)] = (lucky[i].get(g, 0) + 1.0) / (n_shifts[g] + 1.0)
            num[g] = num.get(g, 0) + lucky[i].get(g, 0)
            den[g] = den.get(g, 0) + n_shifts[g]
    q_pool = {g: (num[g] + 1.0) / (den[g] + 1.0) for g in num}
    return {k: max(q_pool[k[1]], v) for k, v in q_own.items()}, q_own, q_pool


def curve_pass(z, cls, timing, null, hyps, fly, shifts, path):
    """Step 5's pass 2 on pass1's output: (conf {(i, j): [(row, utc, range, rms, ok, pitch step)]}, null_conf
    {(i, j, q)}, null_rms {(i, j, q): the best rms over the trial's planes}) with step5_holdout.curve_check and
    ok_rule, the trace moved by shifts[q] in a luck trial (as step 5 does). null_rms feeds only the logged graded
    p-values (ok_rule is a bound on the rms, so null_conf is null_rms passing it)."""
    import step5_holdout as s5
    win = {}
    for row, te in [(x[2], x[3]) for x in timing] + [(x[3], x[4]) for x in null]:
        a, b = win.get(row, (np.inf, -np.inf))
        win[row] = (min(a, te - 400), max(b, te + 400))
    conf, null_conf, null_rms = {}, set(), {}
    if not win:
        return conf, null_conf, null_rms
    owner = afg_tracks(z, cls, win, path)
    R = Resampled(Flights(path), dt=1.0)
    for i, j, row, te, rng in timing:
        rms, step, _gated = s5.curve_check(R, owner, row, te, hyps[i], fly[j])
        conf.setdefault((i, j), []).append((int(row), float(te), float(rng), float(rms), bool(s5.ok_rule(rms, fly[j])),
                                            float(step or 0.0)))
    for i, j, q, row, te, _ in null:
        h = fly[j]
        hs = dict(h, trace=(h["trace"][0] + shifts[q], h["trace"][1]), t=h["t"] + shifts[q])
        rms = float(s5.curve_check(R, owner, row, te, hyps[i], hs)[0])
        null_rms[(i, j, q)] = min(null_rms.get((i, j, q), np.inf), rms)
        if s5.ok_rule(rms, h):
            null_conf.add((i, j, q))
    return conf, null_conf, null_rms


# ---- heard planes at finalists -------------------------------------------------------------------------------------

def load_heard():
    """step3_quiet's heard-mode tracks (non-jet airframes below 7 km, silent types and jet-fast unknowns left out), the
    KD-tree over them, the heard map of the spectrogram and step 3's heard settings."""
    import step3_quiet as s3
    tr, tree, _label = s3.load_tracks()
    return tr, tree, s3.load_map(), s3.heard_settings()


def _heard_one(i):
    sp = G["specs"][i]
    tr, hm = G["tr"], G["hm"]
    st = replace(G["st"], slack_s=float(sp["slack_s"])) if sp["slack_s"] is not None else G["st"]
    mic = geo.ecef(sp["lat"], sp["lon"], sp["elev"] + GEOID_N + 2.0)      # as step 3: sea level -> ellipsoid, + mic
    axes = qh.enu_axes(sp["lat"], sp["lon"])
    quiet = qh.quiet_time(sp["evs"], REC_LEN, GUARD)
    tc = hm.t0 + hm.dt * np.arange(len(hm.ok))
    null_ok = ~qh.inside(tc, qh.event_spans(sp["evs"], GUARD)) & (tc >= 0) & (tc <= REC_LEN)
    idx = G["tree"].query_ball_point(mic, max(QUIET_R.values()) + BALL_MARGIN)
    lst = qh.check_spot(tr, idx, mic, axes, sp["rec0"], REC_LEN, hm, quiet, null_ok, st, None, None)
    return i, lst


def heard_tests(specs, heard=None, workers=None):
    """The heard test at each finalist: specs [{lat, lon, elev, rec0, slack_s (None: step 3's), evs (the finalist's own
    search fly-overs: t_rec, half_span_s)}] -> per finalist check_spot's list (every airframe in range, every pass
    tested: stop_at None). heard: load_heard()'s (tracks, tree, map, settings), loaded when None."""
    if not specs:
        return []
    tr, tree, hm, st = load_heard() if heard is None else heard
    G.update(tr=tr, tree=tree, hm=hm, st=st, specs=specs)
    workers = QUIET_WORKERS if workers is None else workers
    if workers > 1 and len(specs) > 1 and "fork" in mp.get_all_start_methods():   # Windows has no fork: one process
        with mp.get_context("fork").Pool(min(workers, len(specs))) as pool:
            res = dict(pool.imap_unordered(_heard_one, range(len(specs))))
    else:
        res = dict(map(_heard_one, range(len(specs))))
    return [res[i] for i in range(len(specs))]


# ---- the pass test at finalists (v3.2 PR-5f) ----------------------------------------------------------------------

def pass_test_mode(mode=None):
    """The run's heard/pass evidence: common.KC_PASS_TEST (settings.py's "heard" unless the environment sets
    KC_PASS_TEST), or mode. SystemExit for any other value than "heard", "pass", "off" (modes.pass_test_mode, which
    run.sh's check before a K/C run uses too: modes.check_pass_test)."""
    return modes_pass_test_mode(KC_PASS_TEST if mode is None else mode)


def own_search_rows(r, icao):
    """The cache rows of a finalist's own search airframes, whose every pass the pass test skips (pass_test's header,
    5a; step 6's rule, by airframe): in K the finalist's matched plane (kt_score's "row" and "hex"), in C its pair's
    two planes (step 4's "hex1", "hex2"); every cache row with one of those ICAO addresses (one airframe can have
    several rows). icao: the day's cache z["icao"]."""
    hexes = [str(r[k]) for k in ("hex", "hex1", "hex2") if r.get(k)]
    rows = set(np.flatnonzero(np.isin(np.asarray(icao).astype(str), hexes)).tolist()) if hexes else set()
    if r.get("row") is not None:
        rows.add(int(r["row"]))
    return sorted(int(x) for x in rows)


def kept_traces(fits):
    """The picker's kept fly-overs' traced points [(t recording s, f Hz)]: the fits kt_fits.load_fits took as kept
    (source "kept"), whose faintest sets pass_test's test-tone level."""
    out = []
    for f in fits:
        if f.get("source") == "kept":
            tf = read_trace(f["trace_csv"])
            out.append((tf[:, 0], tf[:, 1]))
    return out


def pass_tests(specs, fits, tracks=None, pmap=None):
    """pass_test.test_spot at each finalist: specs as heard_tests', fits the run's admitted fits (kept_traces). tracks:
    (quiet_heard.Tracks, KD-tree) of step 3's heard mode, loaded once when None; pmap: the recording's PassMap, built
    once from SPEC when None. Finalists with the same own stretches share one masked map. A plain loop (no fork-only
    pool: Windows has none). Returns per finalist test_spot's dict."""
    if not specs:
        return []
    import pass_test as pt
    if tracks is None:
        import step3_quiet as s3
        tr, tree, _label = s3.load_tracks()
    else:
        tr, tree = tracks
    pm = pt.build_map(SPEC) if pmap is None else pmap
    st = pt.PassSettings()
    level = pt.tone_level(pm, kept_traces(fits), st.tone_slack_rows)
    fms, out = {}, []
    for sp in specs:
        key = tuple((float(e["t_rec"]), float(e.get("half_span_s", 60.0))) for e in sp["evs"])
        if key not in fms:
            fms[key] = pt.finalist_map(pm, sp["evs"], REC_LEN)
        out.append(pt.test_spot(pm, tr, tree, sp, [], st, REC_LEN, fm=fms[key], level=level))
    return out


def kc_tests(mode, specs, fits):
    """The heard or pass tests of a run's finalists, by mode: (heard, heard_lists, heard_items, pass results).
    "heard": load_heard() and heard_tests() exactly as before (heard_items None: evaluate takes heard_holdouts of the
    lists); "pass": pass_tests' hold-outs and unheard as heard_items; "off": no test (empty heard_items)."""
    if mode == "heard":
        heard = load_heard() if specs else None
        return heard, heard_tests(specs, heard) if specs else [], None, None
    if mode == "pass":
        res = pass_tests(specs, fits)
        return None, None, [(r["holdouts"], r["unheard"]) for r in res], res
    return None, None, [([], []) for _ in specs], None


def heard_holdouts(lst):
    """check_spot's list at one finalist -> (hold-outs, unheard airframes). A pass whose test statistic ran (finite z,
    wrong-time blocks) is a hold-out {row, piece, t (recording s heard), q = 1 / (blocks + 1), conf (verdict heard),
    verdict, z, r}; unheard: the airframes check_spot calls unheard (their deciding pass)."""
    out, unheard = [], []
    for a in lst:
        for p in a.get("passes", [a]):
            z, n = p.get("z"), int(p.get("n_null") or 0)
            if z is None or not np.isfinite(z) or n <= 0:
                continue
            out.append({"row": int(p["row"]), "piece": int(p["piece"]), "t": float(p["heard"]), "q": 1.0 / (n + 1.0),
                        "conf": p["verdict"] == qh.HEARD, "verdict": p["verdict"], "z": float(z), "r": float(p["r"])})
        if a.get("verdict") == qh.UNHEARD:
            unheard.append({"row": int(a["row"]), "t": float(a["heard"]), "r": float(a["r"]), "z": a.get("z")})
    return out, unheard


def combine(det, heard, times, gap=K_GROUP_GAP, tol=HOLD_TOL):
    """One finalist's or one answer's tests as one list of independent items. det {group: (q, confirmed)}; heard: heard
    hold-outs (heard_holdouts, of one finalist: an answer's representative); times {group: [member times]}. Heard
    passes of one airframe within tol of each other are one (largest q, confirmed if any); a heard pass within gap
    (K_GROUP_GAP, the grouping's own chaining rule) of a member of a group in det joins it (q: the union bound, min(1,
    sum); confirmed if any): a pass 15-30 s from a detection may be that detection's own ridge, so it never counts
    apart; the other heard passes chain by gap into heard-only items. Returns [{"kind": "detection" | "heard",
    "group", "rows", "passes" ((row, t) of each heard pass it holds), "t", "q", "conf"}].
    The pass test's hold-outs (each with its curve's "half" and "w_s", pass_test.test_spot) chain by their curves'
    reach instead (combine_pass); the heard test's have neither key and take the rule above, unchanged."""
    if heard and all("half" in h and "w_s" in h for h in heard):
        return combine_pass(det, heard, times, gap, tol)
    hs = sorted(heard, key=lambda h: (h["row"], h["t"]))
    one = []                                     # one airframe at one time
    for h in hs:
        if one and one[-1]["row"] == h["row"] and h["t"] - one[-1]["t1"] <= tol:
            x = one[-1]
            x.update(q=max(x["q"], h["q"]), conf=x["conf"] or h["conf"], t1=h["t"], t=0.5 * (x["t0"] + h["t"]))
            x["passes"].append((h["row"], h["t"]))
        else:
            one.append({"row": h["row"], "t": h["t"], "t0": h["t"], "t1": h["t"], "q": h["q"], "conf": h["conf"],
                        "passes": [(h["row"], h["t"])]})
    items = {g: {"kind": "detection", "group": int(g), "rows": [], "passes": [], "t": float(np.mean(times[g])),
                 "q": float(q), "conf": bool(c)} for g, (q, c) in det.items()}
    rest = []
    for x in one:
        near = [(min(abs(x["t"] - t) for t in times[g]), g) for g in det if min(abs(x["t"] - t) for t in times[g])
                <= gap]
        if near:
            it = items[min(near)[1]]
            it.update(q=min(1.0, it["q"] + x["q"]), conf=it["conf"] or x["conf"])
            it["rows"].append(x["row"])
            it["passes"] += x["passes"]
        else:
            rest.append(x)
    out = [items[g] for g in sorted(items)]
    rest.sort(key=lambda x: x["t"])
    chain = []
    for x in rest:
        if chain and x["t"] - chain[-1]["t1"] <= gap:
            c = chain[-1]
            c.update(q=min(1.0, c["q"] + x["q"]), conf=c["conf"] or x["conf"], t1=x["t"])
            c["rows"].append(x["row"])
            c["passes"] += x["passes"]
        else:
            chain.append({"kind": "heard", "group": None, "rows": [x["row"]], "passes": list(x["passes"]), "t": x["t"],
                          "t1": x["t"], "q": x["q"], "conf": x["conf"]})
    for c in chain:
        c.pop("t1")
    return out + chain


def combine_pass(det, heard, times, gap=K_GROUP_GAP, tol=HOLD_TOL, det_half=None):
    """combine() for the pass test's hold-outs (v3.2 PR-5f review). A pass's curve spans +-half round its closest
    approach (half = clip(sqrt(3) d / v, PT_HALF): 30-120 s) and is read through the +-w clock filter, so one tone can
    make two passes up to K_GROUP_GAP apart "found": a silent plane 35 s behind a heard one on the same path reads
    the heard one's ridge. Two passes are therefore one test when their curves can share a ridge: |t_i - t_j| <=
    min(half_i, half_j) + w_s (the curves' own reach, the shorter one, plus the clock filter's w x hop; never less
    than gap); a pass joins a detection group when it is within min(half, CURVE_HALF) + w_s of a member (step 5's
    +-CURVE_HALF is the reach of the detection's checked ridge; never less than gap). Passes of one airframe within
    tol are first one (largest q, largest half, confirmed if any), as in combine(). Detection groups and passes are
    the nodes of one graph (pass-pass and pass-group links as above; groups are never linked directly), and each
    connected component is one item, q combine()'s union bound min(1, sum), confirmed if any node is: a component
    with no group is a "heard" item; one with groups a "detection" item ("group" its first, "groups" all of them
    when it holds more than one). So a chain of passes that reaches two groups merges them rather than crediting one
    tone to two items (second review). Returns combine()'s items."""
    import step5_holdout as s5
    det_half = s5.CURVE_HALF if det_half is None else det_half
    hs = sorted(heard, key=lambda h: (h["row"], h["t"]))
    one = []                                     # one airframe at one time
    for h in hs:
        if one and one[-1]["row"] == h["row"] and h["t"] - one[-1]["t1"] <= tol:
            x = one[-1]
            x.update(q=max(x["q"], h["q"]), conf=x["conf"] or h["conf"], t1=h["t"], t=0.5 * (x["t0"] + h["t"]),
                     half=max(x["half"], float(h["half"])), w_s=max(x["w_s"], float(h["w_s"])))
            x["passes"].append((h["row"], h["t"]))
        else:
            one.append({"row": h["row"], "t": h["t"], "t0": h["t"], "t1": h["t"], "q": h["q"], "conf": h["conf"],
                        "passes": [(h["row"], h["t"])], "half": float(h["half"]), "w_s": float(h["w_s"])})
    one.sort(key=lambda x: x["t"])
    gs = sorted(det)
    ng, n = len(gs), len(one)
    t = np.array([x["t"] for x in one], float)
    half = np.array([x["half"] for x in one], float)
    ws = np.array([x["w_s"] for x in one], float)
    adj = np.zeros((ng + n, ng + n), bool)
    if n:
        reach = np.maximum(gap, np.minimum(half[:, None], half[None, :]) + np.maximum(ws[:, None], ws[None, :]))
        adj[ng:, ng:] = np.abs(t[:, None] - t[None, :]) <= reach
    for a_, g in enumerate(gs):
        tg = np.asarray(times[g], float)
        for k, x in enumerate(one):
            if tg.size and np.abs(x["t"] - tg).min() <= max(gap, min(x["half"], det_half) + x["w_s"]):
                adj[a_, ng + k] = adj[ng + k, a_] = True
    lab = connected_components(adj, directed=False)[1] if ng + n else np.zeros(0, int)
    out, chain = [], []
    for c in sorted(set(lab.tolist()), key=lambda c: int(np.flatnonzero(lab == c)[0])):
        nodes = np.flatnonzero(lab == c)
        cg = [gs[i] for i in nodes if i < ng]
        mem = [one[i - ng] for i in nodes if i >= ng]          # in time order
        q = sum(float(det[g][0]) for g in cg) + sum(x["q"] for x in mem)
        conf = any(bool(det[g][1]) for g in cg) or any(x["conf"] for x in mem)
        rows = [x["row"] for x in mem]
        passes = [p for x in mem for p in x["passes"]]
        if cg:
            it = {"kind": "detection", "group": int(cg[0]), "rows": rows, "passes": passes,
                  "t": float(np.mean([v for g in cg for v in times[g]])), "q": min(1.0, q) if mem or len(cg) > 1
                  else float(det[cg[0]][0]), "conf": conf}
            if len(cg) > 1:
                it["groups"] = [int(g) for g in cg]
            out.append(it)
        else:
            chain.append({"kind": "heard", "group": None, "rows": rows, "passes": passes, "t": mem[0]["t"],
                          "q": min(1.0, q), "conf": conf})
    return sorted(out, key=lambda x: x["group"]) + chain


def score_items(items):
    """(evidence, p_luck, q, w) of a list of combine()'s items."""
    q = np.array([x["q"] for x in items], float)
    w = _w(q)
    conf = np.array([x["conf"] for x in items], bool)
    e = float(w[conf].sum()) if conf.any() else 0.0
    return e, (p_luck_dp(q, w, e) if e > 0 else 1.0), q, w


# ---- answers and the run's own verdict -------------------------------------------------------------------------

def answer_groups(hyps, merge_km=None, merge_s=None):
    """Finalists within merge_km and merge_s of each other (chained) are one answer: the label of each finalist
    (step 5's MERGE_KM, MERGE_S by default, any seed or search)."""
    import step5_holdout as s5
    merge_km = s5.MERGE_KM if merge_km is None else merge_km
    merge_s = s5.MERGE_S if merge_s is None else merge_s
    n = len(hyps)
    if n == 0:
        return np.zeros(0, np.int64)
    la = np.array([r["lat"] for r in hyps], float)
    lo = np.array([r["lon"] for r in hyps], float)
    t0 = np.array([r["rec_start_utc"] for r in hyps], float)
    d = geo.dist_m(la[:, None], lo[:, None], la[None, :], lo[None, :])
    adj = (d <= merge_km * 1000.0) & (np.abs(t0[:, None] - t0[None, :]) <= merge_s)
    return connected_components(adj, directed=False)[1].astype(np.int64)


def answer_det(sm, held, lucky_sets, n_shifts, q_pool, det_conf):
    """One sub-answer's detection groups {g: (q, confirmed)} over the union of its members' held groups (in K the
    members of one sub-answer share one held set). A group is confirmed when any member that holds it out confirms
    it, so its luck null counts a shift as lucky when any such member is lucky there: q = max(q_pool[g], (|union of
    the members' lucky shifts| + 1) / (shifts + 1)), never below any member's own q. lucky_sets[i][g]: the shifts
    at which luck confirmed g at finalist i; n_shifts[g]: the shifts tried per finalist."""
    det = {}
    for g in sorted({g for i in sm for g in held[i]}):
        holders = [i for i in sm if g in held[i]]
        lucky = set().union(*(lucky_sets[i].get(g, set()) for i in holders))
        q_any = (len(lucky) + 1.0) / (n_shifts[g] + 1.0)
        det[g] = (max(q_pool[g], q_any), any((i, g) in det_conf for i in holders))
    return det


def answer_subs(mem, keys, held, lucky_sets, n_shifts, q_pool, det_conf, heard_h, times, totals):
    """An answer's sub-answers: its members split by keys[i] (K: the seed group, so a seed's own group is never
    evidence for a member found through it; C: one key, v3.1's union rule across searches). Each sub-answer is scored
    on answer_det's groups plus the heard passes of its representative (the member with the most confirmed detection
    groups, then the highest audio total: chosen without looking at the heard test, so the heard test's own null
    prices it). Returns [{"key", "members", "rep", "items", "evidence", "p_luck"}]."""
    subs = []
    for key in sorted({keys[i] for i in mem}, key=lambda k: (k is None, str(k))):
        sm = [i for i in mem if keys[i] == key]
        det = answer_det(sm, held, lucky_sets, n_shifts, q_pool, det_conf)
        rep = max(sm, key=lambda i: (sum((i, g) in det_conf for g in held[i]), totals[i], -i))
        items = combine(det, heard_h[rep], times)
        e, p, _, _ = score_items(items)
        subs.append({"key": key, "members": sm, "rep": rep, "items": items, "evidence": e, "p_luck": p})
    return subs


def sub_reach(sub, p_star):
    """The chance that luck gives one sub-answer a p_luck at most p_star (p_reach_dp over its items)."""
    q = np.array([x["q"] for x in sub["items"]], float)
    return p_reach_dp(q, _w(q), p_star) if q.size else 0.0


def subs_of(a):
    """An answer's sub-answers (an answer dict without "subs" is its own one sub-answer)."""
    return a.get("subs") or [a]


def answer_p(subs):
    """(index of the best sub-answer, the answer's p_luck). The best sub-answer has the smallest p_luck (ties: the
    larger evidence). With several sub-answers the answer took the best of them, so its p_luck is the chance that luck
    gives any of them a p_luck at most the best one's: min(1, p_best + the other sub-answers' sub_reach), a union
    bound (in K two seeds' finalists on one site are one coincidence, worth one hold-out, not two)."""
    b = min(range(len(subs)), key=lambda k: (subs[k]["p_luck"], -subs[k]["evidence"]))
    p_b = subs[b]["p_luck"]
    if len(subs) == 1 or p_b >= 1.0:
        return b, p_b
    return b, min(1.0, p_b + sum(sub_reach(s, p_b) for k, s in enumerate(subs) if k != b))


def answer_reach(a, p_star):
    """The chance that luck gives answer a a p_luck at most p_star: the union bound over its sub-answers."""
    return min(1.0, sum(sub_reach(s, p_star) for s in subs_of(a)))


def audio_margin(hyps, lab, best_members=None):
    """PLAN_v3.2 §1.2 step 6, reported only: the audio margin, v3.1's (#1 - #2) / #1 on the audio total, per search
    (K: the seed, C: the search), #2 being the best finalist of another answer. Returns {"by_search", "top" (the
    largest), "best" (at the best answer: its members' best total against the other answers' in its representative's
    search; negative when another answer scores higher), or None without totals."""
    tot = [r.get("total") for r in hyps]
    if not hyps or any(t is None for t in tot):
        return {"by_search": {}, "top": None, "best": None}
    srch = [r.get("seed_index", r.get("search", 0)) for r in hyps]
    by = {}
    for s in sorted(set(srch), key=str):
        ix = sorted((i for i in range(len(hyps)) if srch[i] == s), key=lambda i: -tot[i])
        t1 = tot[ix[0]]
        t2 = max((tot[i] for i in ix if lab[i] != lab[ix[0]]), default=None)
        by[str(s)] = 1.0 if t2 is None or t1 <= 0 else float((t1 - t2) / t1)
    best = None
    if best_members:
        rep_s = srch[best_members[0]]
        tb = max(tot[i] for i in best_members if srch[i] == rep_s)
        to = max((tot[i] for i in range(len(hyps)) if srch[i] == rep_s and i not in best_members), default=None)
        best = 1.0 if to is None or tb <= 0 else float((tb - to) / tb)
    return {"by_search": by, "top": max(by.values()) if by else None, "best": best}


def evaluate(hyps, fly, groups, held, specs, region=None, heard=None, cache=None, path=None, shifts=K_SHIFTS,
             heard_lists=None, keys=None, heard_items=None, unheard_rep=None):
    """The evidence of a K/C run's finalists (the docstring): hyps (finalists: lat, lon, elev, rec_start_utc),
    fly (fly_entry per hold-out fit), groups (lists of fly indices), held[i] (groups finalist i holds out), specs[i]
    (heard_tests' spec of finalist i), keys[i] (the sub-answer key: K its seed group, C None for all; answer_subs).
    heard/cache: load_heard()'s and load_cache()'s, loaded when None; heard_lists: check_spot lists per finalist
    (heard_tests run when None). heard_items (v3.2 PR-5f): per finalist (hold-outs, unheard) in heard_holdouts'
    schema (pass_test's, or empty with KC_PASS_TEST=off), used instead of the heard test when given. unheard_rep
    (default: True with heard_items, False without): an answer's "unheard" is its best sub-answer's representative's
    (the pass test, the PR-5f review), else any member's (the heard test, V3.2.md c9). Returns the evidence dict
    (evidence_k.json)."""
    import step5_holdout as s5
    t0 = time.time()
    nf, ng = len(hyps), len(groups)
    keys = [None] * nf if keys is None else list(keys)
    unheard_rep = heard_items is not None if unheard_rep is None else bool(unheard_rep)
    member = {j: g for g, mem in enumerate(groups) for j in mem}
    oks_g = group_shifts(fly, groups, shifts)
    oks = [oks_g[member[j]] for j in range(len(fly))]
    n_sh = [len(o) for o in oks_g]
    for r, gs in zip(hyps, held):
        r["holdout_ids"] = sorted(j for g in gs for j in groups[g])
    timing, null = [], []
    z = cls = None
    if nf and any(held):
        z, cls = load_cache() if cache is None else cache
        S = day_samples(z, cls, tuple(QUIET_R))
        X = ecef_day(S.pop("lat"), S.pop("lon"), S.pop("h"))
        tree = cKDTree(X)
        timing, null, _ = s5.pass1(hyps, fly, oks, S, X, tree, shifts=shifts)
    conf, null_conf, null_rms = curve_pass(z, cls, timing, null, hyps, fly, shifts,
                                           path or WORK / "tracks_evidence.npz") if timing or null else ({}, set(), {})
    lucky_sets = [{} for _ in range(nf)]
    for i, j, q in null_conf:                  # a shift is lucky for a group when any member confirms there
        lucky_sets[i].setdefault(member[j], set()).add(q)
    lucky = [{g: len(s) for g, s in d.items()} for d in lucky_sets]
    q_used, q_own, q_pool = luck_q(lucky, n_sh, held)
    det_conf = {(i, member[j]) for (i, j), c in conf.items() if any(x[4] for x in c)}
    # logged only (PLAN_v3.2 PR-5): graded p-values and the confirmations that need a pitch step
    graded, step_only = {}, set()
    for i in range(nf):
        for g in held[i]:
            obs = min((x[3] for j in groups[g] for x in conf.get((i, j), [])), default=np.inf)
            nb = [min((null_rms.get((i, j, q), np.inf) for j in groups[g]), default=np.inf) for q in oks_g[g]]
            graded[(i, g)] = float((1 + sum(b <= obs for b in nb)) / (len(nb) + 1)) if np.isfinite(obs) else 1.0
            oks_ = [x for j in groups[g] for x in conf.get((i, j), []) if x[4]]
            if oks_ and all(x[5] for x in oks_):
                step_only.add((i, g))
    if heard_items is not None:                # v3.2 PR-5f: the pass test's (or no) hold-outs and unheard airframes
        heard_h, unheard = tuple(h for h, _ in heard_items), tuple(u for _, u in heard_items)
    else:
        if heard_lists is None:
            heard_lists = heard_tests(specs, heard) if nf else []
        heard_h, unheard = zip(*[heard_holdouts(lst) for lst in heard_lists]) if heard_lists else ((), ())
    times = {g: [fly[j]["t"] for j in groups[g]] for g in range(ng)}

    fins = []
    for i, r in enumerate(hyps):
        det = {g: (q_used[(i, g)], (i, g) in det_conf) for g in held[i]}
        items = combine(det, heard_h[i], times)
        e, p, _, _ = score_items(items)
        fins.append({"index": i, "lat": r["lat"], "lon": r["lon"], "rec_start_utc": r["rec_start_utc"],
                     "window": r.get("window") or r.get("clock_window"), "seed": r.get("seed"), "key": keys[i],
                     "search_events": r.get("search_events"), "total": r.get("total"),
                     "held": [int(g) for g in held[i]], "confirmed": sorted(int(g) for g in held[i] if (i, g) in
                                                                            det_conf),
                     "q_own": {int(g): q_own[(i, g)] for g in held[i]}, "q": {int(g): q_used[(i, g)] for g in held[i]},
                     "graded_p": {int(g): graded[(i, g)] for g in held[i]},
                     "pitch_step_only": sorted(int(g) for g in held[i] if (i, g) in step_only),
                     "heard": list(heard_h[i]), "unheard": list(unheard[i]), "evidence": e, "p_luck": p,
                     "in_region": bool(in_region(r["lat"], r["lon"], region))})

    lab = answer_groups(hyps)
    totals = [float(r.get("total") or 0.0) for r in hyps]
    answers = []
    for a in sorted(set(lab.tolist())):
        mem = [int(i) for i in np.flatnonzero(lab == a)]
        subs = answer_subs(mem, keys, held, lucky_sets, n_sh, q_pool, det_conf, heard_h, times, totals)
        b, p = answer_p(subs)
        sb = subs[b]
        rep, items = sb["rep"], sb["items"]
        conf_g = sorted(g for x in items if x["conf"] and x["group"] is not None for g in x.get("groups", [x["group"]]))
        la = np.array([hyps[i]["lat"] for i in mem])
        lo = np.array([hyps[i]["lon"] for i in mem])
        diam = float(geo.dist_m(la[:, None], lo[:, None], la[None, :], lo[None, :]).max()) if len(mem) > 1 else 0.0
        answers.append({"answer": len(answers), "members": mem, "rep": rep, "lat": hyps[rep]["lat"],
                        "lon": hyps[rep]["lon"], "rec_start_utc": hyps[rep]["rec_start_utc"],
                        "window": fins[rep]["window"], "in_region": fins[rep]["in_region"], "items": items,
                        "evidence": sb["evidence"], "p_luck": p, "p_luck_best_sub": sb["p_luck"],
                        "best_sub": b, "subs": subs, "diameter_m": diam, "confirmed_groups": conf_g,
                        "heard_confirmed": sum(x["conf"] for x in items if x["kind"] == "heard"),
                        "graded_p": {int(g): min(graded[(i, g)] for i in sb["members"] if g in held[i])
                                     for g in sorted({g for i in sb["members"] for g in held[i]})},
                        "pitch_step_only": [g for g in conf_g if all((i, g) in step_only for i in sb["members"]
                                                                     if (i, g) in det_conf)],
                        "unheard": list(unheard[rep]) if unheard_rep else [u for i in mem for u in unheard[i]]})

    out = {"run": describe(RUN) if RUN is not None else None, "pipeline_version": KC_VERSION,
           "shifts": [float(x) for x in shifts], "groups": [[fly[j]["name"] for j in g] for g in groups],
           "group_shifts": n_sh, "q_pool": {int(g): v for g, v in q_pool.items()},
           "finalists": fins, "answers": answers, "region": region}
    out.update(verdict_of(answers, region))
    best = answers[out["best"]] if out["best"] is not None else None
    out["audio_margin"] = audio_margin(hyps, lab, best["members"] if best else None)
    out["pitch_step_order"] = [a["answer"] for a in sorted((a for a in answers if a["evidence"] > 0),
                                                           key=lambda a: (len(a["pitch_step_only"]), a["p_luck"]))]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def verdict_of(answers, region=None):
    """The run's own verdict over its answers (the docstring's table): best answer (in the region, with one), its
    p_luck, E[others] and the best answer outside the region. E[others] sums answer_reach over every other answer
    with something to test, confirming or not (step 5's rule: leaving out the answers that confirmed nothing would
    condition on the competitors' outcomes); the sum over confirming answers only is reported as e_others_confirming
    (PLAN_v3.2 §1.2 step 4's wording)."""
    conf = [a for a in answers if a["evidence"] > 0]
    pool = [a for a in conf if a["in_region"]] if region else conf
    out = {"best": None, "best_p_luck": 1.0, "best_evidence": 0.0, "tied": [], "e_others": 0.0,
           "e_others_confirming": 0.0, "best_outside_region": None}
    if region:
        outside = [a for a in conf if not a["in_region"]]
        if outside:
            b = min(outside, key=lambda a: (a["p_luck"], -a["evidence"]))
            out["best_outside_region"] = {"answer": b["answer"], "lat": b["lat"], "lon": b["lon"],
                                          "p_luck": b["p_luck"], "rec_start_utc": b["rec_start_utc"]}
    if not answers:
        out["verdict"] = "not located: no candidate reproduces the traced curves"
        return out
    if not any(s["items"] for a in answers for s in subs_of(a)):
        out["verdict"] = "not located: no hold-out to test"
        return out
    if not pool:
        out["verdict"] = ("not located: no candidate in the region confirms a hold-out" if region and conf
                          else "not located: no candidate confirms a hold-out")
        return out
    p_star = min(a["p_luck"] for a in pool)
    tied = sorted((a for a in pool if a["p_luck"] <= p_star + 1e-12), key=lambda a: -a["evidence"])
    best = tied[0]
    others = others_conf = 0.0
    for a in answers:
        if a is best or not any(s["items"] for s in subs_of(a)):
            continue
        r = answer_reach(a, p_star)
        others += r
        others_conf += r if a["evidence"] > 0 else 0.0
    out.update(best=best["answer"], best_p_luck=float(p_star), best_evidence=best["evidence"],
               tied=[a["answer"] for a in tied], e_others=float(others), e_others_confirming=float(others_conf))
    if len(tied) > 1:
        out["verdict"] = f"ambiguous: {len(tied)} answers have the same p_luck"
    elif others >= KC_E_OTHERS_MAX:
        out["verdict"] = f"ambiguous: the evidence could be luck ({others:.2f} other answers expected to reach it)"
    elif best["unheard"]:
        out["verdict"] = (f"ambiguous: {len(best['unheard'])} aircraft in range at the best answer not heard (an "
                          "unheard plane only downgrades, PLAN_v3.2 PR-1b)")
    else:
        out["verdict"] = "located"
    return out


# ---- the offset scan -------------------------------------------------------------------------------------------

def heard_scan(hm, t, X, V, mics, rec0, heard_c, quiet, null_ok, st, offsets):
    """The heard test's statistic of one pass with the start moved by each of offsets (s): quiet_heard.judge_track's
    curve, frames and wrong-time null at the given clock (no clock slip: the scan replaces it), its on-time block
    moved by -offset (a later start hears the pass earlier in the recording). Returns (heard, T): per offset, z >=
    st.z and above every wrong-time block (quiet_heard's "heard"), and the statistic itself (-inf where it cannot be
    scored); all False when the test cannot run. The null blocks stay 1.5 blocks clear of every scanned block. A
    strong tone stays "heard" over tens of seconds of offset (the curve's flat ends still match), so a heard plane
    mostly adds a plateau to the scan; its peak T is at the right clock."""
    offsets = np.asarray(offsets, float)
    no = np.zeros(offsets.shape, bool), np.full(offsets.shape, -np.inf)
    reach = st.half_s + 60.0 + float(np.abs(offsets).max(initial=0.0))
    near = np.abs(t - (rec0 + heard_c)) <= reach
    if near.sum() < 3:
        return no
    tq, XV = qh.densify(t[near], np.hstack([X, V])[near], hm.dt)
    t_rx, g, R = qh.doppler_factor(tq, XV[:, :3], XV[:, 3:], mics)
    col_c = hm.col(heard_c)
    shifts, on_track, t_rec, _ = qh.curve_shifts(hm, col_c, rec0, t_rx, g, st)
    if on_track.sum() * hm.dt < st.min_s:
        return no
    r_win = np.interp(rec0 + t_rec, t_rx[0], R[0])
    close = (r_win <= st.near_ratio * R[0].min()) | (np.abs(t_rec - heard_c) <= st.near_min_s)
    use = on_track & close & qh.inside(t_rec, quiet)
    nh = int(round(st.half_s / hm.dt))
    n_win = 2 * nh + 1
    cols = col_c - nh + np.arange(n_win)
    inrec = (cols >= 0) & (cols < len(hm.ok))
    use &= inrec
    use[inrec] &= hm.ok[cols[inrec]]
    if use.sum() * hm.dt < st.min_s:
        return no
    on, starts, L = qh.null_blocks(hm, col_c - nh, n_win, 0, null_ok)
    m = -np.round(offsets / hm.dt).astype(int)
    span = int(np.abs(m).max(initial=0))
    starts = starts[np.abs(starts - on) >= span + int(1.5 * L)]
    scan = on + m
    ok_scan = (scan >= 0) & (scan + L + 1 <= len(hm.cum))
    if len(starts) < st.min_null or not ok_scan.any():
        return no
    nrow = hm.cum.shape[1]
    a_lo, a_hi = int(shifts[:, use].min()), int(shifts[:, use].max())
    lo = max(hm.row(st.f0_band[0]), -a_lo, 0)
    hi = nrow - max(a_hi, 0)
    nf = min(hm.row(st.f0_band[1]) + 1, hi) - lo
    if nf <= 0:
        return no
    harm = [(off, min(nf, hi - lo - off)) for off in (hm.octave, int(round(np.log2(3.0) * hm.octave)))]
    n_pre, n_post = int(use[:nh].sum()), int(use[nh:].sum())
    search = dict(shifts=np.atleast_2d(shifts), use=use, nh=nh, ns=0, step=1, lo=lo, hi=hi, nf=nf, harm=harm,
                  n_pre=n_pre, n_post=n_post, half_ok=min(n_pre, n_post) * hm.dt >= st.min_s / 2)
    sb, sr = hm.cum.strides
    B = as_strided(hm.cum, shape=(len(hm.cum) - L, L + 1, nrow), strides=(sb, sb, sr), writeable=False)

    def scores(idx):
        out = []
        for k in range(0, len(idx), 128):
            out.append(qh._scores(B[idx[k:k + 128]], **search)[0].astype(float))
        return np.concatenate(out) if out else np.zeros(0)
    null = scores(starts)
    med = float(np.median(null))
    sig = max(1.4826 * float(np.median(np.abs(null - med))), 1e-6)
    T = np.full(offsets.shape, -np.inf)
    T[ok_scan] = scores(scan[ok_scan])
    return ((T - med) / sig >= st.z) & (null.max() < T), T


def scan_grid(tau, reach=KC_SCAN_REACH, step=KC_SCAN_STEP, half=KC_SCAN_HALF_POINTS, min_windows=KC_SCAN_MIN_WINDOWS):
    """The offset scan's grid (v3.2.1): (deltas, windows). The given start's window is every grid offset within
    +-(tau + CLOCK_SLACK), the window K's and C's scorer searches, so a finalist the search may return is inside it.
    The step is max(step, (tau + CLOCK_SLACK) / half), so that window has n = 2 m + 1 points (m = its points a side,
    at least half); the other windows are the next n points, then the next n, ..., out to +-reach on both sides, at
    least min_windows of them in all (the reach grows for a wide tau). windows: [(start index, end index)] into
    deltas, the given window first. Every window has exactly n points on one grid: exchangeable."""
    h = tau + CLOCK_SLACK
    st = max(float(step), h / half)
    m = int(np.floor(h / st + 1e-9))
    n = 2 * m + 1
    side = max(int(np.floor((reach / st - m) / n)), -(-min_windows // 2))
    k_max = m + side * n
    deltas = st * np.arange(-k_max, k_max + 1)
    c = k_max                                        # index of delta 0
    wins = [(c - m, c + m)]
    for j in range(side):
        a = c + m + 1 + j * n
        wins.append((a, a + n - 1))
        b = c - m - 1 - j * n
        wins.append((b - n + 1, b))
    return deltas, wins


def rank_windows(score, deltas, wins, p_max=KC_SCAN_P_MAX):
    """The offset scan's test (v3.2.1) on E(delta) = score over scan_grid's (deltas, wins): each window's statistic
    is its largest E; the given window (wins[0]) is ranked against the others, ties against it:
    p = (1 + others at least as good) / (others + 1), flagged when p > p_max. best: the given window's best offset
    (nearest 0), or, when flagged, the best other window's (the one nearest the given start when several tie); 0 when
    nothing scores."""
    score = np.asarray(score, float)
    wmax = np.array([score[a:b + 1].max() for a, b in wins])
    best_in, others = float(wmax[0]), wmax[1:]
    n_at_least = int(np.sum(others >= best_in - 1e-12))
    p = (1.0 + n_at_least) / (others.size + 1.0)
    flagged = bool(p > p_max)
    best_out = float(others.max(initial=0.0))

    def peak(a, b):                                  # the window's best offset, nearest the given start
        sub = np.arange(a, b + 1)
        top = sub[score[sub] >= score[sub].max() - 1e-12]
        return float(deltas[top[np.argmin(np.abs(deltas[top]))]])
    if flagged and others.size and best_out > 0:     # the best other window, nearest the given start
        cand = [1 + int(j) for j in np.flatnonzero(others >= best_out - 1e-12)]
        k = min(cand, key=lambda i: abs(deltas[(wins[i][0] + wins[i][1]) // 2]))
        best = peak(*wins[k])
    else:
        best = peak(*wins[0]) if best_in > 0 else 0.0
    return {"best_in": best_in, "best_out": best_out, "p": p, "flagged": flagged, "best": best,
            "rank_minus_1": n_at_least}


def scan_day(cache=None):
    """The whole day's positions the offset scan matches hold-outs against: (z, cls, S, X, tree), built once per
    kt_evidence run and shared by every scanned answer (v3.2.1: they were rebuilt in each scan, about half its
    time)."""
    z, cls = load_cache() if cache is None else cache
    S = day_samples(z, cls, tuple(QUIET_R))
    X = ecef_day(S.pop("lat"), S.pop("lon"), S.pop("h"))
    return z, cls, S, X, cKDTree(X)


def offset_scan(ans, hyps, fly, groups, held, spec, window, heard=None, cache=None, path=None,
                reach=KC_SCAN_REACH, step=KC_SCAN_STEP, pass_scans=None, day=None, p_max=KC_SCAN_P_MAX):
    """PLAN_v3.2 §1.4 check 2 at answer ans (an evidence answer dict), made fair in v3.2.1: its groups and heard
    passes scored with the representative's start moved to window start + delta over scan_grid's offsets, no time
    gate, E(delta) = the sum of the confirmed items' weights. Each window's statistic is its largest E; the given
    start's window (|delta| <= tau + CLOCK_SLACK) is ranked against the other same-width windows:
    p = (1 + other windows at least as good) / (other windows + 1), ties against the given start, and the given time
    is flagged when p > p_max (it does no better than a typical other start). The old test (the best single offset
    outside against the best inside) gave the outside about 3x the chances to win by luck. pass_scans (v3.2 PR-5f,
    KC_PASS_TEST=pass): the representative's pass_test scans, each pass's found rule read at every offset
    (pass_test.found_at: its statistic is the same curve moved in recording time, so it is read, not recomputed).
    day: scan_day()'s positions (built here when None). Returns {"offsets", "score", "best_offset" (the given
    window's best offset, or the best other window's when flagged), "best_in", "best_out" (the best other window's
    E), "out_minus_in", "p", "rank", "n_windows", "window_points", "step", "flagged", "tau", "inside", "pad" (reach
    - tau)} (and "pass_passes" with pass_scans)."""
    import step5_holdout as s5
    start, tau = window
    rep = hyps[ans["rep"]]
    deltas, wins = scan_grid(tau, reach, step)
    det = [x for x in ans["items"] if x["kind"] == "detection"]
    w = {id(x): float(_w(x["q"])) for x in ans["items"]}
    score = np.zeros(deltas.size)
    hit = {id(x): np.zeros(deltas.size, bool) for x in ans["items"]}
    gs = sorted(g for x in det for g in x.get("groups", [x["group"]]))   # "groups": combine_pass merged them
    if gs:
        ids = sorted(j for g in gs for j in groups[g])
        pseudo = [dict(lat=rep["lat"], lon=rep["lon"], elev=rep["elev"], rec_start_utc=start + d, holdout_ids=ids)
                  for d in deltas]
        z, cls, S, X, tree = scan_day(cache) if day is None else day
        timing, _, _ = s5.pass1(pseudo, fly, [set()] * len(fly), S, X, tree, shifts=())
        conf = curve_pass(z, cls, timing, [], pseudo, fly, (), path or WORK / "tracks_scan.npz")[0] if timing \
            else {}
        member = {j: g for g, mem in enumerate(groups) for j in mem}
        by_group = {g: x for x in det for g in x.get("groups", [x["group"]])}
        for (k, j), c in conf.items():
            if any(x[4] for x in c) and member[j] in by_group:
                hit[id(by_group[member[j]])][k] = True
    passes = [h for h in ans.get("_heard_rep", []) if np.isfinite(h.get("z", np.nan))]
    if passes:
        tr, _tree, hm, st = load_heard() if heard is None else heard
        mic = geo.ecef(rep["lat"], rep["lon"], rep["elev"] + GEOID_N + 2.0)
        east, north, _up = axes = qh.enu_axes(rep["lat"], rep["lon"])
        mics = mic + np.array([[e * east + n * north for e, n in st.offsets]]).reshape(-1, 3)
        quiet = qh.quiet_time(spec["evs"], REC_LEN, GUARD)
        tc = hm.t0 + hm.dt * np.arange(len(hm.ok))
        null_ok = ~qh.inside(tc, qh.event_spans(spec["evs"], GUARD)) & (tc >= 0) & (tc <= REC_LEN)
        for h in passes:
            a, b = int(tr.first[h["piece"]]), int(tr.first[h["piece"] + 1])
            V = qh.velocity(tr.t[a:b], tr.gs[a:b], tr.trk[a:b], tr.h[a:b], axes)
            on, _ = heard_scan(hm, tr.t[a:b], tr.X[a:b], V, mics, start, h["t"] + (spec["rec0"] - start), quiet,
                               null_ok, st, deltas)
            item = next((x for x in ans["items"] if any(r == h["row"] and abs(t - h["t"]) <= HOLD_TOL + 1e-6
                                                         for r, t in x["passes"])), None)
            if item is not None:
                hit[id(item)] |= on
    if pass_scans:                                   # v3.2 PR-5f: the pass test's found rule at each offset
        import pass_test as pt
        # a scan's placements are at the spec's clock (spec["rec0"]: K's window start, C's pair clock), the offsets
        # are from the window's start: the same re-basing heard_scan gets (h["t"] + (spec["rec0"] - start))
        rel = deltas - (float(spec["rec0"]) - start)
        for sc in pass_scans:
            item = next((x for x in ans["items"] if any(r == sc["row"] and abs(t - sc["t"]) <= HOLD_TOL + 1e-6
                                                         for r, t in x["passes"])), None)
            if item is not None:
                hit[id(item)] |= pt.found_at(sc, rel)
    for x in ans["items"]:
        score += w[id(x)] * hit[id(x)]
    r = rank_windows(score, deltas, wins, p_max)
    best_in, best_out, p, flagged, best, n_at_least = (r[k] for k in ("best_in", "best_out", "p", "flagged", "best",
                                                                      "rank_minus_1"))
    rch = float(np.abs(deltas).max(initial=0.0))
    out = {"offsets": [float(d) for d in deltas], "score": [float(s) for s in score], "best_offset": best,
           "best_in": best_in, "best_out": best_out, "out_minus_in": best_out - best_in, "p": p,
           "rank": 1 + n_at_least, "n_windows": int(len(wins)), "window_points": int(wins[0][1] - wins[0][0] + 1),
           "step": float(deltas[1] - deltas[0]) if deltas.size > 1 else 0.0, "flagged": flagged,
           "tau": float(tau), "inside": float(tau + CLOCK_SLACK), "pad": rch - float(tau), "p_max": float(p_max),
           "groups": gs, "heard_passes": len(passes)}
    if pass_scans is not None:
        out["pass_passes"] = len(pass_scans)
    return out


def scan_answers(ev, top=KC_SCAN_TOP):
    """The answers the offset scan runs at (v3.2.1): the best one, then the next by p_luck (and evidence) among the
    answers that confirm something, up to top in all. None without a best answer."""
    if ev.get("best") is None:
        return []
    rest = sorted((i for i, a in enumerate(ev["answers"]) if i != ev["best"] and a["evidence"] > 0),
                  key=lambda i: (ev["answers"][i]["p_luck"], -ev["answers"][i]["evidence"]))
    return [ev["best"], *rest][:top]


# ---- the run's inputs --------------------------------------------------------------------------------------------

def windows_by_label(run):
    """{label: (start, tol)} of the run's searched windows."""
    return {w["label"]: (w["start"], w["tol"]) for w in run["windows"] if w.get("searched", True)}


def c_inputs(run):
    """Mode C's finalists (step 5's holdout.json candidates) and hold-outs: every fit kt_fits admits, grouped; a
    finalist holds out every group with no member that is one of its search's fly-overs (the picker's same_pass, or
    the same fit file). Heard specs: the pair's clock and step 3's slip, quiet time the recording less its search's
    fly-overs."""
    import step5_holdout as s5
    from pick_events import same_pass
    if not (WORK / "holdout.json").exists() and not (WORK / "holdout_diag.json").exists():
        raise SystemExit(f"kt_evidence.py: mode C needs step 5's output in {WORK} (run step5_holdout.py first)")
    # step 5 writes no holdout.json when no finalist reproduces the traced curves (holdout_diag.json only)
    hold = read_json(WORK / "holdout.json") if (WORK / "holdout.json").exists() else {}
    hyps = hold.get("candidates") or []
    fits, _ = load_fits(CFG, REC, PICK_WORK, NAME)
    groups = group_holdouts(fits)
    fly = [fly_entry(f) for f in fits]
    by_name = {f["name"]: f for f in s5.flyovers()}
    held, specs = [], []
    for r in hyps:
        evs = []
        for n in r.get("search_events", []):
            e = read_json(REC / by_name[n]["fit"])
            evs.append(dict(e["constraints"], half_span_s=e.get("half_span_s", 60.0), path=str(REC / by_name[n]["fit"]),
                            fit=e["fit"]))
        own = [{"fit": e["fit"]} for e in evs]
        paths = {str(e["path"]) for e in evs}

        def is_event(f, own=own, paths=paths):
            return str(f["fit_json"]) in paths or same_pass(f["fit"], own)
        held.append([g for g, mem in enumerate(groups) if not any(is_event(fits[j]) for j in mem)])
        specs.append({"lat": r["lat"], "lon": r["lon"], "elev": r["elev"], "rec0": r["rec_start_utc"], "slack_s": None,
                      "evs": [{"t_rec": e["t_rec"], "half_span_s": e["half_span_s"]} for e in evs]})
    return hyps, fly, groups, held, specs, fits


def pass_counts(pres):
    """The pass test's verdict counts over every finalist's passes, and the test-tone level (evidence_k.json)."""
    out = {}
    for r in pres or ():
        for p in r["passes"]:
            out[p["verdict"]] = out.get(p["verdict"], 0) + 1
    level = next((r["level"] for r in pres or () if r["level"] is not None), None)
    return {"verdicts": out, "tone_level": level, "finalists": len(pres or ())}


def pass_summary(pres):
    """One log line of pass_counts."""
    c = pass_counts(pres)
    lv = "none (no kept fly-over: not found is masked)" if c["tone_level"] is None else f"{c['tone_level']:.2f}"
    counts = ", ".join(f"{k} {v}" for k, v in sorted(c["verdicts"].items()))
    return f"pass test at {c['finalists']} finalist(s): {counts or 'no pass'}; test tone level {lv}"


def main():
    if RUN is None:
        raise SystemExit("kt_evidence.py is mode K's and C's: set INPUTS to an inputs.json")
    t0 = time.time()
    region = RUN["inputs"].get("region")
    mode = pass_test_mode()                          # v3.2 PR-5f: "heard" (default), "pass" or "off"
    if RUN["mode"] == "K":                           # v3.3 PR-A: K's inputs (k_inputs) are in parked/mode_k/
        raise SystemExit(f"kt_evidence.py: {PARKED_K}")
    hyps, fly, groups, held, specs, fits = c_inputs(RUN)
    keys = None                                      # (mode K had one sub-answer per seed group)
    print(f"mode {RUN['mode']}: {len(hyps)} finalists, "
          f"{len(fly)} hold-out fit(s) in {len(groups)} group(s): "
          + "; ".join("+".join(fly[j]["name"] for j in g) for g in groups))
    cache = load_cache() if hyps else None
    if mode == "pass":                               # the PR-5f review: every pass of the own search planes is left out
        for sp, r in zip(specs, hyps):
            sp["own_rows"] = own_search_rows(r, cache[0]["icao"])
    heard, heard_lists, heard_items, pres = kc_tests(mode, specs if hyps else [], fits)
    ev = evaluate(hyps, fly, groups, held, specs, region, heard, cache, heard_lists=heard_lists, keys=keys,
                  heard_items=heard_items)
    ev["pass_test"] = mode
    if mode != "heard":
        print(f"KC_PASS_TEST={mode}: " + ("no heard or pass evidence" if mode == "off" else pass_summary(pres)))
        if mode == "pass":
            ev["pass_summary"] = pass_counts(pres)
    for a in sorted(ev["answers"], key=lambda a: a["p_luck"])[:10]:
        if a["evidence"] <= 0:
            break
        print(f"  answer {a['answer']}: {len(a['members'])} finalist(s), {a['lat']:.4f}, {a['lon']:.4f}, window "
              f"{a['window']}: groups confirmed {a['confirmed_groups']}, heard {a['heard_confirmed']}, evidence "
              f"{a['evidence']:.2f}, p_luck {a['p_luck']:.3g}" + (f" ({len(a['subs'])} seed groups)"
                                                                 if len(a["subs"]) > 1 else "")
              + ("" if a["in_region"] else " (outside the region)"))
    am = ev["audio_margin"]
    print(f"best p_luck {ev['best_p_luck']:.4g}, E[others] {ev['e_others']:.3f} (over confirming answers only: "
          f"{ev['e_others_confirming']:.3f}): {ev['verdict']}")
    print("audio margin (reported only): "
          + ("none" if am["top"] is None else f"top {am['top'] * 100:.1f} %"
             + ("" if am["best"] is None else f", at the best answer {am['best'] * 100:.1f} %")))
    ev["scans"] = []
    day = None
    for i in scan_answers(ev):                       # v3.2.1: the offset scan at the best answers, the best first
        ans = ev["answers"][i]
        rep = ans["rep"]
        ans["_heard_rep"] = ev["finalists"][rep]["heard"] if mode == "heard" else []
        wins = windows_by_label(RUN)
        win = wins.get(ev["finalists"][rep]["window"]) or next(iter(wins.values()))
        t1 = time.time()
        day = scan_day(cache) if day is None else day    # the day's positions, built once for every scan
        sc = offset_scan(ans, hyps, fly, groups, held, specs[rep], win, heard, cache, day=day,
                         pass_scans=pres[rep]["scans"] if mode == "pass" else None)
        ans.pop("_heard_rep")
        sc.update(answer=i, lat=ans["lat"], lon=ans["lon"], p_luck=ans["p_luck"], seconds=round(time.time() - t1, 1))
        ev["scans"].append(sc)
        print(f"offset scan at answer {i}{' (the best)' if i == ev['best'] else ''} over +-{sc['tau'] + sc['pad']:g} s "
              f"({sc['n_windows']} windows of {sc['window_points']} offsets, step {sc['step']:.1f} s): the given "
              f"start ranks {sc['rank']} of {sc['n_windows']}, p = {sc['p']:.2f}; inside {sc['best_in']:.2f}, best "
              f"other {sc['best_out']:.2f} at {sc['best_offset']:+.0f} s"
              + ("  FLAGGED: the given time does no better than other times here" if sc["flagged"] else "")
              + f" ({sc['seconds']:.0f} s)")
    ev["scan"] = ev["scans"][0] if ev["scans"] else None   # at the best answer (kt_verdict, the reports)
    ev["seconds"] = round(time.time() - t0, 1)
    write_json(WORK / "evidence_k.json", ev, indent=1, default=float)
    print(f"wrote {WORK / 'evidence_k.json'} ({ev['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
