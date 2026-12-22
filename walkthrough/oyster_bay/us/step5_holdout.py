"""Step 5: the hold-out check and the verdict.

Fly-overs the search never saw (config holdouts) are a fair test of a candidate. At the right spot, on
the clock that candidate found, a real propeller plane or helicopter is heard closest within +-15 s of
each of them, within 10 km, and (v2) the curve its real ADS-B path makes at that spot runs along the
hold-out's traced ridge:
  robust rms(traced pitch - s * f0 * ratio(t + delta)) <= max(4 x fit rms, fit rms + 1 Hz)
with the pitch scale s in 1 +- 8 % and the clock shift delta in +-5 s, over +-60 s of the hold-out, on at
least half of its traced points. That is afg's trace-check rule. A plane that is merely nearby at the
right moment does not trace the same curve, so luck rarely passes. A hold-out without a trace (older
configs) falls back to timing only.

Chance of a lucky confirmation (v2): measured. Every hold-out is checked again at 20 deliberately wrong
times (shifted 2-15 min) at every finalist, with the same trace; any confirmation there is luck. The rate
is (confirmations + 1) / (tries + 1). The timing-only chance (slow planes within 10 km within an hour of
the recording x 30 s) is still reported, and used for hold-outs that have no trace.

Verdict (fixed on the dev recordings before blind test 2):
  Each hold-out j gets a luck rate q_j: how often a random plane confirms it when it is moved to 20 wrong
  times, at every finalist ((confirmations + 1) / (tries + 1)). A confirmation is worth ln(1/q_j): a flat,
  boat-like trace that any distant plane can match is worth little, a real sweep or turn is worth a lot.
  A finalist's evidence is the sum over its confirmed hold-outs.
  located      exactly one finalist (of the top N_CHECK distinct pairs by audio that reproduce the traced
               curves) has the most evidence, and fewer than E_OTHERS_MAX of the other finalists are expected to
               reach it by luck (every subset of hold-outs, exactly)
  ambiguous    several finalists tie, or luck could reach the best evidence
  not located  no finalist confirms a hold-out (or, with no hold-outs, the audio's #1 leads #2 by less
               than 10 %)

v3 (after TS01, so tuned on a recording whose answer is known):
- Engine power can change during a pass (TS01's H1: the plane began a descent at closest approach and its pitch
  fell ~15 % on top of the Doppler drop). When the plane's ADS-B climb rate changes by >= STEP_GATE_VZ across
  the pass, or the fly-over's fitted speed is >= STEP_GATE_V x the plane's real speed (a pitch drop too big
  for its speed), the curve check may use a separate pitch before and after a step near closest approach
  (+-SPLIT_DT), the step at most STEP_MAX. The luck check uses the same rule, so the extra freedom is paid for.
- Several searches (config "searches": pairs of fly-overs, each holding out the rest). Every search gives its
  top N_CHECK distinct pairs; each is checked on the fly-overs its own search did not use. A fly-over's luck
  rate is counted over every finalist that held it out. Finalists from different searches that agree (spots
  within MERGE_KM, clocks within MERGE_S) are one answer (v3.1 replaced v3's best-member evidence with the
  union rule below).

v3.1 (after reviewing v3 on TS01; still dev):
- Evidence on one scale: each answer's p_luck = the chance that luck alone gives it at least its evidence over its
  own hold-outs. Answers are ranked by p_luck (raw ln(1/q) sums from different hold-out sets are not comparable),
  and E[others] = sum over every other answer of P(luck gives it a p_luck <= the best one's).
- Agreement counts: an answer found by several searches takes the union of its members' confirmed hold-outs
  (each fly-over once) over the union of their hold-out sets, not the best member's evidence.
- A fly-over that the primary search's finalists confirm only with a pitch step (a power change) is suspect;
  finalists of any search built on it are left out (they cannot contain a plane flying at the fly-over's speed).
- The pitch step no longer widens a constant pitch: the mean pitch scale stays within 1 +- F_REL, only the step
  between the two halves may reach STEP_MAX (v3 accepted a constant pitch up to 20.5 % off).
- Luck shifts that would land a hold-out within HOLD_TOL + 5 s of another measured fly-over are skipped (one TS01
  shift put H1 on E1's own plane at every primary finalist).
- With a given clock (config "clock"), finalists whose start is off by more than tol + CLOCK_SLACK are left out.

v3.2 PR-2 (diagnostics only; holdout.json and every printed line are unchanged): WORK/holdout_diag.json holds
- every curve check of a timed plane ("checks"): its rms, whether it confirms, its pitch step, which criterion of the
  power gate opened (climb-rate change "vz", fitted speed too high for the plane "speed", both, "closed", or "short"
  when ADS-B has too few samples around closest approach), and, over all the plane's pieces, the best rms with one
  pitch and the best rms without the speed criterion (one pitch where only it opens the gate), so a count shows how
  many confirmations only the gate's speed criterion gives (PLAN_v3.2 4e);
- every luck trial with a timed plane ("null"): the best rms over its planes, with and without the speed
  criterion, and whether it confirmed each way (so 4e sees the luck q move too);
- per finalist, its n_hour and the local range minima of each ADS-B piece within HOLD_R whose heard time falls in the
  n_hour window [-3600, length + 3600] s ("minima"): v3.1's pass 1 kept only each piece's closest sample (PLAN_v3.2
  4a, fixed in v3.1.1 below).
Every diagnostics call goes through diagnostics.guarded: an error there prints one line on stderr and the verdict,
holdout.json and the grade lines come out as in v3.1.

v3.1.1 (PLAN_v3.2 4a: the matcher tests every pass; found by reading the code against this docstring's "a real plane
is heard closest within +-15 s of each of them", seen on one dev clip):
- Pass 1 tests every local range minimum of each ADS-B piece within HOLD_R of the spot, not only the piece's closest
  sample: planes fly circuits and come back, so the day's closest approach is often not the pass that was heard. The
  minima are afg's cpa_events (the minima code of afg's own search and of the heard check) on a read-only view of
  the 4 s samples, matched on the sample's own time and range (no parabola), so every v3.1 timing tuple is still
  made. The same candidates feed the timing test and the luck null, each with its own HOLD_V check and heard time,
  so a traced hold-out's extra chances are paid for in its q (the null's). No new number: the n_hour window
  [-3600, length + 3600] s already bounds them. On 4 s interpolated ADS-B a near-tangent pass or a holding pattern
  can show neighbouring minima a few samples apart: each is tested, as afg's own search does, and the null sees them
  the same way (it counts a trial (i, j, q) once).
- A minimum at a track end is kept for a hold-out with a trace (the curve check's 50 % coverage rule rejects a pass
  that fell in an ADS-B gap). A hold-out without a trace keeps v3.1's one test per piece, its closest sample:
  nothing could reject a track end at an airport. n_hour, which prices only these timing-only hold-outs (their q,
  holdout_chance_each), counts what they are tested on, as in v3.1: each piece's closest sample. So a timing-only
  hold-out's tests, q and weight are v3.1's.
- The curve check is centred on each minimum's own time (its window always was), and so is the pitch split: its
  closest approach is the 1 s range minimum nearest the matched sample, not the slice's closest sample, which on an
  out-and-back within +-(CURVE_HALF + 90) s can be the other pass.

v3.1.1 (PLAN_v3.2 4b: step 5's speed window; found by reading the code, the picker against step 5):
- A pass is matched when the plane's ADS-B ground speed is within HOLD_V = 15 to V_MAX x V_WINDOW = 186 m/s (v3.1:
  15 to 120). The picker keeps fits up to V_MAX = 150 m/s (afg's plausibility cut), so a hold-out fitted above
  120 m/s could never confirm. 1.24 is the narrowest relative top of afg's own search window (search_constraints:
  20 % + 4 %), so step 5 matches whatever afg's narrowest search window for a fit at V_MAX would match (its window
  is wider when 3 sigma_v > 20 % of v). HOLD_V compares ADS-B ground speed, while V_MAX bounds afg's fitted speed,
  which is relative to the air: a 150 m/s fit with a tailwind of more than 36 m/s would still be refused. The bottom
  stays 15 m/s, for helicopters. The luck null and n_hour (and holdout_diag's minima) use the same window, so each
  hold-out's q counts the faster planes too.

v3.2 PR-5c (K/C only): pass1 takes the luck null's shifts as an argument (kt_evidence.py's 52-shift grid); mode A passes
none and uses SHIFTS as before. The K/C verdict is kt_evidence.py's and kt_verdict.py's, after this step.

v3.2 mode C (PLAN_v3.2 §1.3, PR-5a; only with an inputs.json, common.RUN): the finalists are the consistent
hypotheses whose start lies in one of the run's clock windows (tol + CLOCK_SLACK each, v3.1's given-clock rule per
window); each records the window it used ("clock_window": "given" or the alternative's offset and why), and
holdout.json gains "run" (mode, version v3.2.1, windows). The hold-out set is v3.1.1's kept set (it also drives step
3's quiet windows) and the verdict is v3.1.1's rule, but reported UNCHECKED (modes.kc_verdict): the extra hold-outs,
the offset scan and the comparison with mode A when it ran (kt_evidence.py, kt_verdict.py) come after this step, so a
"located..." becomes "unchecked (...): ... says located...", holdout.json says "verdict_checked": false and keeps
v3.1.1's text as "verdict_v311_rule", and each finalist line names its window. modes.pr5c_hook marks where they
follow. Mode C serves exact start times too (v3.2.1, PLAN_v3.2-exact). Mode A has no RUN and runs as before.
"""


from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from common import (
    CFG,
    CLOCK,
    CLOCK_SLACK,
    E_OTHERS_MAX,
    F_REL,
    GEOID_N,
    HOLD_R,
    HOLD_TOL,
    HOLD_V,
    HOLDOUTS,
    N_CHECK,
    QUIET_R,
    REC,
    REC_LEN,
    RUN,
    STEP_GATE_V,
    STEP_GATE_VZ,
    STEP_MAX,
    WORK,
    C,
    afg_tracks,
    day_samples,
    dist_m,
    ecef_day,
    grade,
    load_cache,
    read_json,
    read_trace,
    truth,
    write_json,
)

from afg.geo import geodetic_to_ecef
from afg.physics import doppler_from_track
from afg.search import cpa_events
from afg.tracks import Flights, Resampled
from flyloc import geo

from diagnostics import clean, gate_label, gate_summary, guarded, minima_per_piece, range_minima
from modes import describe, kc_verdict, not_in_k, pr5c_hook, window_of

CURVE_HALF = 60.0                       # s of trace either side of the hold-out compared with the model
SHIFTS = np.random.default_rng(7).uniform(120, 900, 20) * np.random.default_rng(8).choice([-1, 1], 20)
SPLIT_DT = (-10.0, 0.0, 10.0)           # v3: s, where the pitch step may sit relative to closest approach
MERGE_KM, MERGE_S = 2.0, 10.0           # v3: finalists of different searches that are the same answer
GATE_S = 60.0                           # v3: s of ADS-B before and after closest approach for the power gate


def flyovers():
    """Every measured fly-over of the recording, by name: its time, fitted speed, and the traced ridge within
    +-CURVE_HALF of it (v3; v2 configs list only events and hold-outs, which is the same set)."""
    items = CFG.get("flyovers")
    if not items:
        items = [{"name": p.rsplit(".", 1)[0], "fit": p} for p in CFG["events"]]
        items += [{"name": (h.get("fit") or f"H{k + 1}").rsplit(".", 1)[0], "fit": h.get("fit"), "t": h["t"]}
                  for k, h in enumerate(HOLDOUTS)]
    out = []
    for it in items:
        d = {"name": it["name"], "fit": it.get("fit"), "t": it.get("t"), "trace": None, "v": None}
        if it.get("fit"):
            e = read_json(REC / it["fit"])
            d["t"] = float(e["fit"]["t_cpa_rx"]) if d["t"] is None else float(d["t"])
            t, f = read_trace((REC / it["fit"]).parent / e["trace_csv"]).T
            sel = np.abs(t - d["t"]) <= CURVE_HALF
            d.update(trace=(t[sel], f[sel]), f0=float(e["fit"]["f0"]), rms=float(e["fit"]["rms_hz"]),
                     v=float(e["fit"]["v"]))
        out.append(d)
    return out


def _robust(res):
    return 1.4826 * np.median(np.abs(res), axis=-1)


def curve_fits(t_rx, ratio, rec0, h, rng=None, split=False, k_cpa=None):
    """Best (robust rms, coverage, step) of the model pitch along the hold-out's traced points. One pitch for the
    whole pass; with split (v3), also a separate pitch before and after a step near closest approach: sample k_cpa
    of t_rx (v3.1.1: cpa_index, the pass being tested), or with k_cpa None the closest sample of rng (v3.1)."""
    tt, ff = h["trace"]
    best = (np.inf, 0.0, 0.0)
    scales = 1 + np.linspace(-F_REL, F_REL, 33)
    for delta in np.arange(-5.0, 5.01, 0.5):
        r = np.interp(tt + rec0 + delta, t_rx, ratio, left=np.nan, right=np.nan)
        ok = np.isfinite(r)
        cov = ok.mean() if ok.size else 0.0
        if cov < 0.5:
            continue
        res = ff[ok][None, :] - scales[:, None] * h["f0"] * r[ok][None, :]
        rob = _robust(res)
        j = int(np.argmin(rob))
        if rob[j] < best[0]:
            best = (float(rob[j]), float(cov), 0.0)
    if not split or rng is None:
        return best
    wide = 1 + np.arange(-0.25, 0.2501, 0.005)
    mean = np.sqrt(wide[:, None] * wide[None, :])                             # [approach scale, recede scale]
    ratio_ok = (np.abs(wide[None, :] / wide[:, None] - 1) <= STEP_MAX) & (np.abs(mean - 1) <= F_REL)   # v3.1
    k = int(np.argmin(rng)) if k_cpa is None else int(k_cpa)
    t_cpa = t_rx[k] - rec0                                                   # closest approach, recording time
    for delta in np.arange(-5.0, 5.01, 1.0):
        r = np.interp(tt + rec0 + delta, t_rx, ratio, left=np.nan, right=np.nan)
        ok = np.isfinite(r)
        cov = ok.mean() if ok.size else 0.0
        if cov < 0.5:
            continue
        for dts in SPLIT_DT:
            a = ok & (tt < t_cpa - delta + dts)
            b = ok & (tt >= t_cpa - delta + dts)
            na, nb = int(a.sum()), int(b.sum())
            if na < 10 or nb < 10:
                continue
            ra = _robust(ff[a][None, :] - wide[:, None] * h["f0"] * r[a][None, :])
            rb = _robust(ff[b][None, :] - wide[:, None] * h["f0"] * r[b][None, :])
            comb = np.sqrt((na * ra[:, None] ** 2 + nb * rb[None, :] ** 2) / (na + nb))
            comb = np.where(ratio_ok, comb, np.inf)
            i, k = np.unravel_index(int(np.argmin(comb)), comb.shape)
            if comb[i, k] < best[0]:
                best = (float(comb[i, k]), float(cov), float(wide[k] / wide[i] - 1))
    return best


def cpa_index(t, rng, te):
    """v3.1.1 (PLAN_v3.2 4a): where a pitch split's closest approach is, as an index into one piece's 1 s samples (t
    UTC, rng their ranges): the local range minimum nearest te (the 4 s sample pass 1 matched), counted as afg's
    cpa_events counts them: no farther than the sample before and nearer than the one after, a slice end counting
    when its one neighbour is farther. Equal distances to te go to the nearer minimum. v3.1 took the slice's closest
    sample, which on a plane flying out and back within the slice can be the other pass."""
    t, rng = np.asarray(t, float), np.asarray(rng, float)
    k = np.flatnonzero((rng <= np.r_[np.inf, rng[:-1]]) & (rng < np.r_[rng[1:], np.inf]))
    if not k.size:                                     # only a flat run ending in a tie: the closest sample, as v3.1
        return int(np.argmin(rng))
    return int(k[np.lexsort((rng[k], np.abs(t[k] - te)))[0]])


def power_gate(R, a, b, obs, te, h):
    """v3: may this plane's engine pitch have changed during the pass? Its ADS-B climb rate changes by
    >= STEP_GATE_VZ across closest approach, or the fly-over's fitted speed is >= STEP_GATE_V x its speed."""
    up = obs / np.linalg.norm(obs)
    t = R.t[a:b]
    vz = R.vel[a:b] @ up
    before, after = (t >= te - GATE_S) & (t < te), (t > te) & (t <= te + GATE_S)
    if before.sum() < 5 or after.sum() < 5:
        return False
    if abs(float(np.median(vz[after]) - np.median(vz[before]))) >= STEP_GATE_VZ:
        return True
    gs = float(np.median(np.linalg.norm(R.vel[a:b][before | after], axis=1)))
    return h.get("v") is not None and h["v"] >= STEP_GATE_V * gs


def power_gate_why(R, a, b, obs, te, h):
    """v3.2 PR-2 (diagnostics): power_gate's two criteria, each on its own (power_gate stops at the first that opens).
    The gate is open when samples_ok and (vz_open or speed_open)."""
    up = obs / np.linalg.norm(obs)
    t = R.t[a:b]
    vz = R.vel[a:b] @ up
    before, after = (t >= te - GATE_S) & (t < te), (t > te) & (t <= te + GATE_S)
    out = {"samples_ok": bool(before.sum() >= 5 and after.sum() >= 5), "dvz": None, "vz_open": False,
           "v_ratio": None, "speed_open": False}
    if not out["samples_ok"]:
        return out
    dvz = float(np.median(vz[after]) - np.median(vz[before]))
    gs = float(np.median(np.linalg.norm(R.vel[a:b][before | after], axis=1)))
    out.update(dvz=dvz, vz_open=bool(abs(dvz) >= STEP_GATE_VZ))
    if h.get("v") is not None:
        out.update(v_ratio=h["v"] / gs if gs > 0 else None, speed_open=bool(h["v"] >= STEP_GATE_V * gs))
    return out


def _gate_diag(diag, fit, better, gate, R, a, b, obs, te, h, t_rx, ratio, rec0):
    """v3.2 PR-2: curve_check's diagnostics for one piece (see there); fit, gate: what curve_check found for it."""
    why = power_gate_why(R, a, b, obs, te, h)
    one = curve_fits(t_rx, ratio, rec0, h)[0] if gate else fit[0]
    no_speed = one if gate and not why["vz_open"] else fit[0]     # without the speed criterion the gate shuts
    diag["rms_one_pitch_min"] = min(diag.get("rms_one_pitch_min", np.inf), one)
    diag["rms_without_speed_min"] = min(diag.get("rms_without_speed_min", np.inf), no_speed)
    if better:
        diag.update(why, coverage=fit[1], rms_one_pitch=one)
    return True


def curve_check(R, owner, row, te, r, h, diag=None):
    """Best fit of this plane's real curve at candidate r to hold-out h's ridge: (robust rms, step, gated); rms is
    np.inf when no piece of the plane is long enough near te (PLAN_v3.2's "curve_check returns its rms": it is the
    tuple's first item, which every caller reads).
    diag (v3.2 PR-2): an empty dict, filled with the best piece's power_gate_why, coverage and rms with one pitch,
    and over all the plane's pieces the best rms with one pitch ("rms_one_pitch_min") and without the gate's speed
    criterion ("rms_without_speed_min": one pitch where only the speed criterion opens the gate)."""
    obs = geodetic_to_ecef(r["lat"], r["lon"], r["elev"] + 2.0)
    best = (np.inf, 0.0, False)
    for f in [f for f, (rw, a, b) in owner.items() if rw == row and a - 30 <= te <= b + 30]:
        a, b = R.flight_slice(f, te - CURVE_HALF - 90, te + CURVE_HALF + 90)
        if b - a < 10:
            continue
        t_rx, ratio, rng = doppler_from_track(R.t[a:b], R.ecef[a:b], R.vel[a:b], obs, 1.0, C)
        gate = power_gate(R, a, b, obs, te, h)
        fit = curve_fits(t_rx, ratio, r["rec_start_utc"], h, rng, gate, cpa_index(R.t[a:b], rng, te))
        if diag is not None:                           # diagnostics only: nothing here or above reads it
            guarded("holdout_diag", _gate_diag, diag, fit, fit[0] < best[0], gate, R, a, b, obs, te, h, t_rx, ratio,
                    r["rec_start_utc"])
        if fit[0] < best[0]:
            best = (fit[0], fit[2], gate)
    return best


def samples_view(S, X, dt=4.0):
    """v3.1.1 (PLAN_v3.2 4a): common.resample's samples S (X: their ECEF positions, dt: resample's step) as afg's
    cpa_events reads a Resampled: ecef, t, dt, gs, fid, has_prev, has_next. A piece's samples are consecutive in S, so
    a sample has a previous (next) one when its neighbour belongs to the same piece. Read-only: the arrays are views
    that cannot be written, and only the two flags are new."""
    def ro(x):
        v = np.asarray(x).view()
        v.flags.writeable = False
        return v
    fid = ro(S["fid"])
    same = fid[1:] == fid[:-1]
    return SimpleNamespace(ecef=ro(X), t=ro(S["t"]), dt=float(dt), gs=ro(S["gs"]), fid=fid,
                           has_prev=ro(np.r_[False, same]), has_next=ro(np.r_[same, False]))


def pass_samples(V, o, idx, rng, tree):
    """v3.1.1 (PLAN_v3.2 4a): the samples pass 1 tests at spot o (ECEF), as (samples, closest), sorted by piece and
    time. idx: the samples within HOLD_R of o, rng their ranges; V: samples_view; tree: step 5's cKDTree on V.ecef.
      samples  every local range minimum of each piece in reach (afg's cpa_events, its neighbours' ranges from the
               full arrays, so a minimum is the same however the ball cuts the piece; track ends included), at the
               4 s sample itself, plus each piece's closest sample (v3.1's one test). The closest sample is a
               minimum except when it ties exactly with the next one; it is kept then too, so every v3.1 tuple stays.
      closest  bool per sample: it is its piece's closest (v3.1's sample, chosen as v3.1 chose it)
    """
    fid = V.fid[idx]
    order = np.lexsort((rng, fid))
    near = idx[order[np.concatenate([[True], np.diff(fid[order]) != 0])]]   # v3.1: closest sample per piece
    ev = cpa_events(o[None, :], V, np.arange(len(V.t)), HOLD_R, c=C, tree=tree)
    out = np.union1d(near, ev["j"]).astype(np.int64)
    out = out[np.lexsort((V.t[out], V.fid[out]))]
    return out, np.isin(out, near)


def pass1(hyps, fly, oks, S, X, tree, shifts=None):
    """Pass 1: timing matches, and traffic near each spot around the recording (v3.2 PR-3: a function of its own,
    as it was in main()). For each finalist r of hyps, every ADS-B piece (S: common.resample's samples, X their
    ECEF positions, tree a cKDTree on X) with a sample within HOLD_R of the spot gives its passes (v3.1.1,
    pass_samples: every local range minimum and its closest sample; v3.1: the closest sample only). A pass at a
    speed inside HOLD_V is a timing match of fly-over j (fly[j], one of r's hold-outs) when it is heard within
    HOLD_TOL of it, and a luck trial when it is heard within HOLD_TOL of the fly-over moved by SHIFTS[q] (q in
    oks[j], fly-overs with a trace only). A fly-over without a trace is matched only by each piece's closest sample,
    as in v3.1 (no curve can reject a track end at an airport). Sets r["holdout_chance_each"] from the pieces whose
    closest sample is heard within an hour of the recording (n_hour, as v3.1): it is the q of a fly-over without a
    trace only (a traced one's q is its luck null), so it counts the passes that fly-over is tested on.
    Returns (timing, null, minima):
      timing  (candidate i, fly-over j, cache row, utc of the sample, range m)
      null    (i, j, shift q, row, utc, range), at deliberately wrong times
      minima  v3.2 PR-2 diagnostics: range minima per finalist and piece (holdout_diag.json)
    shifts (v3.2 PR-5c, K/C only): the luck null's wrong times instead of SHIFTS (kt_evidence's 52-shift grid); q
    indexes them. Mode A passes none."""
    shifts = SHIFTS if shifts is None else shifts
    V = samples_view(S, X)
    timing, null, minima = [], [], []
    for i, r in enumerate(hyps):
        o = geo.ecef(r["lat"], r["lon"], r["elev"] + GEOID_N + 2.0)    # as step 3: the microphone
        idx = np.asarray(tree.query_ball_point(o, HOLD_R), np.int64)
        n_hour = 0
        mrow = {"finalist": i, "pieces_in_reach": 0, "pieces": []}
        if idx.size:
            rng = np.linalg.norm(X[idx] - o, axis=1)
            guarded("holdout_diag", minima_row, mrow, X, S, idx, rng, o, r["rec_start_utc"])
            cand, closest = pass_samples(V, o, idx, rng, tree)
            d_cand = np.linalg.norm(X[cand] - o, axis=1)
            for s_, d_, near in zip(cand, d_cand, closest):
                if not HOLD_V[0] <= S["gs"][s_] <= HOLD_V[1]:
                    continue
                heard = S["t"][s_] + d_ / C - r["rec_start_utc"]
                if near and -3600 <= heard <= REC_LEN + 3600:   # what a timing-only hold-out is tested on
                    n_hour += 1
                row = int(S["src"][S["fid"][s_]])
                for j in r["holdout_ids"]:
                    h = fly[j]
                    if h["trace"] is None:                     # timing only: v3.1's one test per piece
                        if near and abs(heard - h["t"]) <= HOLD_TOL:
                            timing.append((i, j, row, float(S["t"][s_]), float(d_)))
                        continue
                    if abs(heard - h["t"]) <= HOLD_TOL:
                        timing.append((i, j, row, float(S["t"][s_]), float(d_)))
                    for q, sh in enumerate(shifts):            # luck check: the same hold-out at wrong times
                        if q in oks[j] and abs(heard - h["t"] - sh) <= HOLD_TOL:
                            null.append((i, j, q, row, float(S["t"][s_]), float(d_)))
        r["holdout_chance_each"] = min(1.0, n_hour / (REC_LEN + 7200.0) * 2 * HOLD_TOL)
        mrow["n_hour"] = n_hour
        minima.append(mrow)
    return timing, null, minima


def p_luck(js, e_min, q, w):
    """Chance that luck alone confirms a subset of hold-outs js worth at least e_min: each hold-out j confirms by
    luck with chance q[j], independently, and is worth w[j] (v3.2 PR-3: module level, q and w passed in)."""
    if e_min <= 0:
        return 1.0
    qq, ww = q[js], w[js]
    p = 0.0
    for mask in range(1, 2 ** len(js)):
        sel = np.array([(mask >> k) & 1 for k in range(len(js))], bool)
        if ww[sel].sum() >= e_min - 1e-9:
            p += float(np.prod(np.where(sel, qq, 1 - qq)))
    return p


def p_reach(js, p_star, q, w):
    """Chance that luck alone gives an answer with hold-outs js a p_luck <= p_star."""
    out = 0.0
    for mask in range(1, 2 ** len(js)):
        sel = np.array([(mask >> k) & 1 for k in range(len(js))], bool)
        if p_luck(js, float(w[js][sel].sum()), q, w) <= p_star + 1e-12:
            out += float(np.prod(np.where(sel, q[js], 1 - q[js])))
    return out


def ok_rule(rms, h):
    return rms <= max(4 * h["rms"], h["rms"] + 1.0)


def finalists():
    """Each search's top N_CHECK distinct pairs that reproduce the traced curves (v3: every search)."""
    names = [f["name"] for f in FLY]
    searches = CFG.get("searches") or [{"dir": "", "events": [p.rsplit(".", 1)[0] for p in CFG["events"]]}]
    hyps = []
    for si, s in enumerate(searches):
        path = WORK / s["dir"] / "ranked.json" if s["dir"] else WORK / "ranked.json"
        if not path.exists():
            out = s["dir"] and (WORK / s["dir"] / "skipped.json").exists()
            print(f"  search {si + 1} ({' + '.join(s['events'])}): "
                  + ("not made (the run limit)" if out else "no ranked.json, skipped"))
            continue
        ranked = [r for r in read_json(path) if r["trace_check"]["consistent"] is not False]
        if CLOCK:                                      # v3.1: the start time is given
            n_all = len(ranked)
            ranked = [r for r in ranked if abs(r["rec_start_utc"] - CLOCK["rec_start_utc"])
                      <= CLOCK["tol_s"] + CLOCK_SLACK]
            print(f"  search {si + 1}: {len(ranked)} of {n_all} consistent hypotheses start within "
                  f"{CLOCK['tol_s'] + CLOCK_SLACK:g} s of the given clock")
        elif RUN is not None:                          # v3.2 mode C: within one of its windows (tol + CLOCK_SLACK)
            n_all = len(ranked)
            for r in ranked:
                k = window_of(r["rec_start_utc"], RUN)
                r["clock_window"] = None if k is None else RUN["windows"][k]["label"]   # which alternative it used
            ranked = [r for r in ranked if r["clock_window"] is not None]
            print(f"  search {si + 1}: {len(ranked)} of {n_all} consistent hypotheses start within one of the "
                  f"{len(RUN['windows'])} clock window(s) (tol + {CLOCK_SLACK:g} s)")
        seen, n0 = set(), len(hyps)
        for r in ranked:                               # best hypothesis per distinct pair
            key = (r["hex1"], r["hex2"])
            if key in seen:
                continue
            seen.add(key)
            r.update(search=si, search_dir=s["dir"], search_events=list(s["events"]),
                     holdout_ids=[j for j, n in enumerate(names) if n not in s["events"]], audio_rank=len(seen))
            hyps.append(r)
            if len(seen) >= N_CHECK:
                break
        print(f"  search {si + 1} ({' + '.join(s['events'])}): {len(hyps) - n0} finalists")
    return hyps


def main():
    global FLY
    not_in_k(RUN, "step5_holdout.py")                # v3.2: mode K's step 5 comes in PR-5c
    FLY = flyovers()
    hyps = finalists()
    if RUN is not None:
        hyps = pr5c_hook(RUN, hyps)                    # v3.2: K/C's evidence and verdict follow (kt_evidence.py)
    if not hyps:
        print("VERDICT: not located: no candidate reproduces the traced curves")
        guarded("holdout_diag", write_json, WORK / "holdout_diag.json",
                {"finalists": 0, "checks": [], "null": [], "minima": []}, indent=1)
        return
    # v3.1: luck shifts that would land a hold-out on another measured fly-over are not used
    OKS = [{q for q, sh in enumerate(SHIFTS)
            if all(abs(f["t"] + sh - g["t"]) > HOLD_TOL + 5.0 for g in FLY if g is not f)} for f in FLY]
    for f, ok in zip(FLY, OKS):
        if len(ok) < len(SHIFTS):
            print(f"  luck shifts for {f['name']}: {len(SHIFTS) - len(ok)} of {len(SHIFTS)} skipped (land on another "
                  f"fly-over)")
    z, cls = load_cache()
    S = day_samples(z, cls, tuple(QUIET_R))
    X = ecef_day(S.pop("lat"), S.pop("lon"), S.pop("h"))
    tree = cKDTree(X)

    timing, null, minima = pass1(hyps, FLY, OKS, S, X, tree)

    # pass 2: does the timed plane's real curve run along the hold-out's ridge?
    win = {}
    for row, te in [(x[2], x[3]) for x in timing] + [(x[3], x[4]) for x in null]:
        a, b = win.get(row, (np.inf, -np.inf))
        win[row] = (min(a, te - 400), max(b, te + 400))
    conf, null_conf = {}, set()
    checks, null_best = [], {}                         # v3.2 PR-2 diagnostics: every curve check, every luck trial
    if win:
        owner = afg_tracks(z, cls, win, WORK / "tracks_holdout.npz")
        fl = Flights(WORK / "tracks_holdout.npz")
        R = Resampled(fl, dt=1.0)
        for i, j, row, te, rng in timing:
            r, h = hyps[i], FLY[j]
            label = f"{z['reg'][row] or z['icao'][row]} {z['type'][row]}"
            if h["trace"] is None:
                conf.setdefault((i, j), []).append((label, rng, None, True, row, te, 0.0, False))
                guarded("holdout_diag", add_check, checks, i, h, row, te, rng, r, None, None, None)
                continue
            gd = {}
            rms, step, gate = curve_check(R, owner, row, te, r, h, gd)
            conf.setdefault((i, j), []).append((label, rng, rms, ok_rule(rms, h), row, te, step, gate))
            guarded("holdout_diag", add_check, checks, i, h, row, te, rng, r, rms, step, gd)
        for i, j, q, row, te, _rng in null:
            r, h = hyps[i], FLY[j]
            hs = dict(h, trace=(h["trace"][0] + SHIFTS[q], h["trace"][1]), t=h["t"] + SHIFTS[q])
            nd = {}
            rms = curve_check(R, owner, row, te, r, hs, nd)[0]
            guarded("holdout_diag", null_add, null_best, (i, j, q), rms, nd)
            if ok_rule(rms, h):
                null_conf.add((i, j, q))

    nf = len(FLY)
    fly_txt = ", ".join(f"{f['name']} {f['t']:.1f} s" for f in FLY)
    print(f"fly-overs {fly_txt}; a match needs a plane heard within "
          f"+-{HOLD_TOL:.0f} s, within {HOLD_R / 1000:.0f} km, whose curve fits (v3: a pitch step up to "
          f"{STEP_MAX * 100:.0f} % at closest approach when ADS-B shows a power change):")
    cmat = np.zeros((len(hyps), nf), bool)             # confirmed fly-overs per finalist (only its hold-outs)
    notes_all = []
    for i, r in enumerate(hyps):
        notes, r["holdout_hits"] = [], []
        for j in r["holdout_ids"]:
            c = conf.get((i, j), [])
            good = [x for x in c if x[3]]
            name = FLY[j]["name"]
            if good:
                cmat[i, j] = True
                x = min(good, key=lambda x: x[2] if x[2] is not None else 0)
                prim = [k for k, hh in enumerate(HOLDOUTS) if hh.get("fit") == FLY[j]["fit"]]
                r["holdout_hits"].append({"holdout": prim[0] if prim else -1, "flyover": j, "name": name,
                                          "fit": FLY[j]["fit"], "plane": x[0], "icao": str(z["icao"][x[4]]),
                                          "utc": x[5], "dist_m": x[1], "rms_hz": x[2], "pitch_step": x[6]})
                fit_note = f" {x[2]:.2f} Hz" if x[2] is not None else " timing"
                step_note = f", pitch step {x[6] * 100:+.0f} %" if x[6] else ""
                notes.append(f"{name} {x[0]} {x[1] / 1000:.1f} km{fit_note}{step_note}")
            elif c:
                x = min(c, key=lambda x: x[2] if x[2] is not None else 0)
                notes.append(f"{name} {x[0]} curve off {x[2]:.1f} Hz{' (power gate open)' if x[7] else ''}"
                             if x[2] is not None and np.isfinite(x[2]) else f"{name} {x[0]} no track")
        notes_all.append(notes)

    # luck per hold-out, measured at wrong times at every finalist that held it out
    tries = np.array([sum(1 for r in hyps if j in r["holdout_ids"]) * len(OKS[j]) for j in range(nf)])
    held = tries > 0
    timing_q = float(np.mean([r["holdout_chance_each"] for r in hyps]))
    q = np.array([(sum(1 for (i, jj, k) in null_conf if jj == j) + 1) / (tries[j] + 1)
                  if FLY[j]["trace"] is not None else timing_q for j in range(nf)])
    q = np.where(held, q, 1.0)
    w = np.log(1.0 / np.clip(q, 1e-9, 1.0))            # evidence of one confirmation: how rare it is by luck
    ev = cmat.astype(float) @ w
    print(f"luck check: each hold-out repeated at up to {len(SHIFTS)} wrong times at every finalist that held it out; "
          f"chance a random plane confirms it: "
          + ", ".join(f"{FLY[j]['name']} {q[j]:.4f} ({tries[j]} tries)" for j in range(nf) if held[j]))
    for i, r in enumerate(hyps):
        r["holdout_confirmed"], r["holdout_evidence"] = int(cmat[i].sum()), float(ev[i])
        r["holdout_names"] = [FLY[j]["name"] for j in r["holdout_ids"]]
        note_txt = f" ({'; '.join(notes_all[i])})" if notes_all[i] else ""
        print(f"  {i + 1:3d}. [{'+'.join(r['search_events'])} #{r['audio_rank']}] {r['flight1']} + {r['flight2']}  "
              f"score {r['total']:.2f}: {int(cmat[i].sum())}/{len(r['holdout_ids'])} confirmed, evidence "
              f"{ev[i]:.1f}{note_txt}")

    # v3.1: a fly-over the primary finalists confirm only with a pitch step is suspect (power change: its fitted
    # speed is wrong), so a search built on it cannot hold the right plane; its finalists are left out
    suspect = set()
    for j in range(nf):
        hits = [h for i, r in enumerate(hyps) if r["search"] == 0 for h in r["holdout_hits"] if h["flyover"] == j]
        if hits and all(h["pitch_step"] for h in hits):
            suspect.add(FLY[j]["name"])
    live = [i for i, r in enumerate(hyps) if not (set(r["search_events"]) & suspect)]
    for i, r in enumerate(hyps):
        bad = ", ".join(sorted(set(r["search_events"]) & suspect))
        r["left_out"] = "" if i in live else f"search built on suspect fly-over {bad}"
    if suspect:
        print(f"suspect fly-overs (confirmed only with a pitch step): {', '.join(sorted(suspect))}; "
              f"{len(hyps) - len(live)} finalists of searches built on them left out")

    # finalists of different searches that agree are one answer; v3.1: its evidence is the union of the fly-overs
    # its members confirmed (each once), over the union of their hold-out sets
    group = {i: i for i in live}
    for x in live:
        for y in live:
            if y >= x:
                break
            a_, b_ = hyps[x], hyps[y]
            if a_["search"] != b_["search"] and abs(a_["rec_start_utc"] - b_["rec_start_utc"]) <= MERGE_S and \
                    dist_m(a_["lat"], a_["lon"], b_["lat"], b_["lon"]) <= MERGE_KM * 1000:
                old_g, new_g = group[x], group[y]
                group = {k: (new_g if g == old_g else g) for k, g in group.items()}
    groups = sorted(set(group.values()))
    G = {}
    for g in groups:
        mem = [i for i in live if group[i] == g]
        js = sorted({j for i in mem for j in hyps[i]["holdout_ids"]})
        conf_js = sorted({j for i in mem for j in np.flatnonzero(cmat[i])})
        e_g = float(w[conf_js].sum()) if conf_js else 0.0
        G[g] = {"members": mem, "holdouts": js, "confirmed": conf_js, "evidence": e_g,
                "p": p_luck(js, e_g, q, w) if e_g > 0 else 1.0,
                "rep": min(mem, key=lambda i: hyps[i]["audio_rank"] + 1000 * hyps[i]["search"])}
    for g, d in G.items():
        for i in d["members"]:
            r = hyps[i]
            r["answer_group"], r["answer_p_luck"], r["answer_evidence"] = int(groups.index(g)), d["p"], d["evidence"]
            r["answer_holdouts"] = [FLY[j]["name"] for j in d["holdouts"]]
            r["explains"] = sorted({n for k in d["members"] for n in hyps[k]["search_events"]}
                                   | {FLY[j]["name"] for j in d["confirmed"]})
            r["answer_searches"] = sorted({hyps[k]["search"] for k in d["members"]})

    prim = [i for i, r in enumerate(hyps) if r["search"] == 0]
    margin = (hyps[prim[0]]["total"] - hyps[prim[1]]["total"]) / hyps[prim[0]]["total"] if len(prim) > 1 else 1.0
    confirmed_g = [g for g in groups if G[g]["evidence"] > 0]
    p_star = min((G[g]["p"] for g in confirmed_g), default=1.0)
    fin_g = [g for g in confirmed_g if G[g]["p"] <= p_star + 1e-12]
    others = sum(p_reach(G[g]["holdouts"], p_star, q, w) for g in groups if g not in fin_g[:1]) if confirmed_g else 0.0
    fin = [G[g]["rep"] for g in fin_g]
    if not any(held):
        verdict = "located (audio only)" if margin >= 0.10 else "not located: no hold-out and audio margin < 10 %"
        fin = [prim[0]] if margin >= 0.10 and prim else []
    elif not confirmed_g:
        verdict = "not located: no candidate confirms a hold-out"
    elif len(fin) == 1 and others < E_OTHERS_MAX:
        verdict = "located"
    elif len(fin) == 1:
        verdict = f"ambiguous: the evidence could be luck ({others:.2f} other finalists expected to reach it)"
    else:
        verdict = f"ambiguous: {len(fin)} candidates have the same hold-out evidence"
    kc = {}
    if RUN is not None:                                 # v3.2 K/C: never "located" before PR-5c's checks (§1.4)
        kc = {"run": describe(RUN), "verdict_checked": False, "verdict_v311_rule": verdict}
        verdict = kc_verdict(RUN, verdict)
    best_e = max((G[g]["evidence"] for g in fin_g), default=0.0)
    print(f"\n{len(hyps)} finalists from {len({r['search'] for r in hyps})} searches ({len(live)} kept) form "
          f"{len(groups)} distinct answers; {len(confirmed_g)} confirm at least one hold-out")
    print(f"audio margin #1 over #2 (primary search): {margin * 100:.1f} %; best answer: evidence {best_e:.1f}, "
          f"chance of luck p {p_star:.4f}; other answers expected to do as well by luck: {others:.3f}")
    print(f"VERDICT: {verdict}")
    for i in fin:
        r = hyps[i]
        print(f"  finalist (#{i + 1}, search {'+'.join(r['search_events'])}, audio #{r['audio_rank']}): "
              f"{r['lat']:.5f}, {r['lon']:.5f}, recording start "
              f"{np.datetime64(int(round(r['rec_start_utc'])), 's')} UTC, {r['flight1']} + {r['flight2']}; "
              f"explains {', '.join(r['explains'])}; p_luck {r['answer_p_luck']:.4f}"
              + ("" if RUN is None else f"; window {r.get('clock_window')}"))   # v3.2 K/C: the alternative used
    names = [f["name"] for f in FLY]
    prim_hold = [names.index((h.get("fit") or "").rsplit(".", 1)[0]) if (h.get("fit") or "").rsplit(".", 1)[0]
                 in names else -1 for h in HOLDOUTS]
    write_json(WORK / "holdout.json",
               {**kc, "verdict": verdict, "searches_planned": len(CFG.get("searches") or [0]),
                "margin": margin, "expected_chance_others": others, "finalists": fin,
                "best_p_luck": p_star, "suspect_flyovers": sorted(suspect),
                "flyovers": [{"name": f["name"], "t": f["t"], "fit": f["fit"]} for f in FLY],
                "luck": {"shifts": len(SHIFTS), "per_holdout": [float(q[j]) for j in prim_hold if j >= 0],
                         "evidence_weight": [float(w[j]) for j in prim_hold if j >= 0],
                         "per_flyover": {FLY[j]["name"]: float(q[j]) for j in range(nf) if held[j]},
                         "tries_per_flyover": {FLY[j]["name"]: int(tries[j]) for j in range(nf) if held[j]},
                         "weight_per_flyover": {FLY[j]["name"]: float(w[j]) for j in range(nf) if held[j]}},
                "candidates": hyps}, indent=1, default=float)
    guarded("holdout_diag", write_holdout_diag, hyps, checks, null_best, minima, tries, held, q)
    key = truth()
    if key is None:
        print("\nno answer key (blind): not graded")
        return
    print("\nanswer key (grading only):")
    for i, r in enumerate(hyps):
        tag = "TRUE PAIR" if [r["hex1"], r["hex2"]] == list(key.get("pair", [])) else ""
        print(f"  {i + 1:3d}. {grade(r['lat'], r['lon']) / 1000:8.2f} km from the answer  {tag}")


def minima_row(mrow, X, S, idx, rng, o, rec0):
    """v3.2 PR-2: fill mrow with the range minima of each piece in reach (idx: its samples, rng: their ranges)."""
    fid = S["fid"][idx]
    is_min, edge = range_minima(X, S["fid"], idx, rng, o)
    heard_all = S["t"][idx] + rng / C - rec0
    mrow["pieces_in_reach"] = int(np.unique(fid).size)
    mrow["pieces"] = [[p, int(S["src"][p]), *rest] for p, *rest in minima_per_piece(
        fid, is_min, edge, (heard_all >= -3600) & (heard_all <= REC_LEN + 3600),
        (S["gs"][idx] >= HOLD_V[0]) & (S["gs"][idx] <= HOLD_V[1]))]


def add_check(checks, i, h, row, te, rng, r, rms, step, gd):
    """v3.2 PR-2: one row of holdout_diag's "checks" (gd: curve_check's diag; rms None: a timing-only check)."""
    c = {"finalist": i, "flyover": h["name"], "row": int(row), "t_heard_s": te + rng / C - r["rec_start_utc"],
         "dist_m": rng}
    if rms is None:
        c.update(rms_hz=None, ok=True, timing_only=True)
    else:
        ok_of = lambda k: bool(ok_rule(gd[k], h)) if k in gd else None
        c.update(rms_hz=rms, ok=bool(ok_rule(rms, h)), pitch_step=step, gate=gate_label(gd),
                 ok_one_pitch=ok_of("rms_one_pitch_min"), ok_without_speed=ok_of("rms_without_speed_min"), **gd)
    checks.append(c)
    return True


def null_add(null_best, key, rms, nd):
    """v3.2 PR-2: one plane's luck check into its trial's [best rms, planes, best rms without the speed criterion]."""
    nb = null_best.setdefault(key, [np.inf, 0, np.inf])
    nb[0], nb[1], nb[2] = min(nb[0], rms), nb[1] + 1, min(nb[2], nd.get("rms_without_speed_min", rms))
    return True


def write_holdout_diag(hyps, checks, null_best, minima, tries, held, q):
    """v3.2 PR-2: WORK/holdout_diag.json (see the docstring). Finalists are indices into holdout.json's candidates;
    planes are cache rows, never names, and times are recording seconds (heard closest), never UTC. Nothing reads it
    back."""
    thr = {f["name"]: max(4 * f["rms"], f["rms"] + 1.0) for f in FLY if f["trace"] is not None}
    null = [[i, FLY[j]["name"], q_, float(SHIFTS[q_]), nb[0], nb[1], bool(ok_rule(nb[0], FLY[j])), nb[2],
             bool(ok_rule(nb[2], FLY[j]))] for (i, j, q_), nb in sorted(null_best.items())]
    per_fly = {}
    for j, f in enumerate(FLY):
        if not held[j]:
            continue
        rows = [x for x in null if x[1] == f["name"]]
        rms = np.array([x[4] for x in rows], float)
        rms = rms[np.isfinite(rms)]
        n_ns = sum(x[8] for x in rows)
        per_fly[f["name"]] = {"tries": int(tries[j]), "with_plane": len(rows), "confirmed": sum(x[6] for x in rows),
                              "confirmed_without_speed": n_ns,
                              "null_only_by_speed_gate": sum(x[6] and not x[8] for x in rows),
                              "q": float(q[j]), "q_without_speed": (n_ns + 1) / (int(tries[j]) + 1),
                              "rms_threshold_hz": thr.get(f["name"]),
                              "best_rms_hz_min": float(rms.min()) if rms.size else None,
                              "best_rms_hz_median": float(np.median(rms)) if rms.size else None}
    n_multi = [sum(1 for p in m["pieces"] if p[2] > 1) for m in minima]
    write_json(WORK / "holdout_diag.json", clean({
        "finalists": len(hyps),
        "columns": {"null": ["finalist", "flyover", "shift", "shift_s", "best_rms_hz", "planes", "confirmed",
                             "best_rms_without_speed_hz", "confirmed_without_speed"],
                    "minima.pieces": ["piece", "cache_row", "minima", "at_track_end", "at_matched_speed"]},
        "power_gate": gate_summary(checks),
        "minima_summary": {"pieces_with_minima": sum(len(m["pieces"]) for m in minima),
                           "pieces_with_several_minima": sum(n_multi),
                           "finalists_with_such_a_piece": sum(1 for n in n_multi if n)},
        "null_per_flyover": per_fly, "checks": checks, "null": null, "minima": minima}), indent=1)


FLY = []

if __name__ == "__main__":
    main()
