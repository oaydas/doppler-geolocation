"""Step 4: score every surviving pair against the real spectrogram, with afg's own scorer.

For each pair, a 9 x 9 grid of microphone spots (400 m apart) is laid around its crossing point,
on the real ground. At each spot afg models, from the two planes' real ADS-B paths, the exact
curves the microphone would hear (emission-time Doppler, every turn and climb included) and
measures how bright the spectrogram is under them, with one shared clock for both events
(afg.scoring.score_point). The pitch of each tone may move by +-8 % (straight-line fits miss it
by up to ~6 %) and the clock by afg's few seconds.

1. Coarse pass on every spot of every pair.
2. The best TOP_PAIRS pairs go through afg's score_candidates: fine pass and hill-climb to 25 m.
3. afg's trace_check: does the winner's model curve actually follow the traced ridge points?

Output: $WALK_DATA/us/<name>/ranked.json (fine hypotheses) and coarse.npz (every pair's best coarse score).

v3.2 mode C (PLAN_v3.2 §1.3, only with an inputs.json): the given clock is passed into afg's scorer, cfg["clock"] =
(start, tau + CLOCK_SLACK) for the coarse pass and score_candidates(clock=...) for the fine pass. With several
alternatives each pair gets the clock of the window step 2 found both its planes fit (pairs.npz "win", from
modes.pair_window; overlapping windows merged into one clock: modes.scorer_clocks, modes.window_spans). Mode A
passes no clock, as before.

Speed (PR #16, dev/step4-speedup): the scorer runs through scorer.py, compiled (fastscore.py, afg's arithmetic) on
STEP4_WORKERS threads (default 4) in this one process, instead of 4 worker processes: no copy of the spectrogram
and the tracks per worker, and it runs on Windows (whose pool workers start empty: the old Pool(4) code failed there
with KeyError). BLAS/OpenMP are held to one thread so they do not fight the scoring threads. STEP4_MODE=reference
is afg's own scorer on one core, bit for bit v3.1.1 (scorer.py); the compiled one sums in float64 where afg sums in
float32, so its scores differ in about the 7th digit, with the same ranking on Oyster Bay (PR #16).
STEP4_PRUNE=N (default 0 = off) scores only the middle spots of each pair first (the 3 x 3 around the crossing;
every other spot of a strip's centre line) and the full grid for the N best pairs only. That is far less work, but
a pair whose best spot is off-centre can miss the fine pass, so it changes results: a blind run (FROZEN=1) refuses
it, and it is a setting to fix before a test, not during one.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")         # before numpy loads: one BLAS thread, the scoring threads do the work

import copy
import time

import numpy as np

import scorer
from common import (
    CFG,
    F_REL,
    NODE_HALF,
    NODE_STEP,
    RUN,
    SPEC,
    TOP_PAIRS,
    WINDOWS,
    WORK,
    C,
    Terrain,
    afg_tracks,
    events,
    grade,
    load_cache,
    truth,
    write_json,
)

from afg import audio
from afg.geo import offset_latlon
from afg.scoring import (
    CurveModel,
    effective_delta_max,
    make_cfg,
    rank_consistent,
    score_candidates,
    trace_check,
)
from afg.search import CAND_DTYPE
from afg.tracks import Flights, Resampled

import limit
from modes import not_in_k, scorer_clocks, window_spans

RAW = ("fid", "t", "lat", "lon", "h", "gs", "trk", "vr")     # Flights' columns, one value per position
PRUNE = int(os.environ.get("STEP4_PRUNE", "0") or 0)    # 0: every spot of every pair (the default); see above


def fine_groups(top, clocks=None, pair_clock=None):
    """The fine pass's groups, as v3.1: the top pairs in scorer.FINE_GROUPS groups (mode A); in mode C each window's
    pairs in that many groups, with the window's clock. Items (group, clock or None)."""
    if clocks is None:
        return [(g, None) for g in scorer.groups(top)]
    return [(g, ck) for k, ck in enumerate(clocks) for g in scorer.groups(top[pair_clock[top] == k])]


def spot_count(strip):
    """How many spots prepare() lays for these pairs: the full grid for a crossing, five rows along a strip. Known
    before any work (v3.3, limit.py); an upper bound, as a pair without afg tracks around both passes gets none."""
    along = np.floor((2 * (strip + NODE_STEP) + 1e-6) / NODE_STEP) + 1
    return int(np.where(strip > 0, 5 * along, (2 * NODE_HALF + 1) ** 2).sum())


def resampled(fl, fids, block=2000):
    """afg's Resampled at 1 s, of the track pieces `fids` only and with only the columns the scorer reads, put together
    a block of pieces at a time (v3.3). The values are Resampled's own, piece by piece. All pieces and columns of a
    loose pair of fly-overs took 9.4 GB: its aircraft fly past all day, in 150,000 pieces."""
    if not np.all(np.diff(fl.fid) >= 0):
        return Resampled(fl, dt=1.0)
    fids = np.unique(fids)
    parts = {k: [] for k in ("t", "ecef", "vel", "ve", "vn")}
    R = Resampled.__new__(Resampled)
    R.dt, R.n, R._first, R._last = 1.0, 0, {}, {}
    for i in range(0, len(fids), block):
        some = fids[i:i + block]
        a, b = np.searchsorted(fl.fid, some[0]), np.searchsorted(fl.fid, some[-1], "right")
        part = copy.copy(fl)
        for k in RAW:
            setattr(part, k, getattr(fl, k)[a:b])
        try:
            r = Resampled(part, dt=1.0, fids=some)
        except RuntimeError:                         # none of these pieces has three positions
            continue
        for k, v in parts.items():
            v.append(getattr(r, k))
        R._first.update({f: j + R.n for f, j in r._first.items()})
        R._last.update({f: j + R.n for f, j in r._last.items()})
        R.n += r.n
    if not R.n:
        raise RuntimeError("no flight samples after resampling")
    for k in list(parts):
        setattr(R, k, np.concatenate(parts.pop(k)))
    return R


def prepare():
    """Everything step 4 scores: the pairs' afg tracks, every spot on the ground, the spectrogram, the score cfg and
    (mode C) each spot's clock. check_fastscore.py reuses it."""
    not_in_k(RUN, "step4_score.py")                  # v3.2: mode K runs kt_score.py instead
    evs, traces, fits = events()
    P = dict(np.load(WORK / "pairs_quiet.npz"))
    n = len(P["lat"])
    print(f"{n} pairs to score against {SPEC.name}")
    t0 = time.time()
    z, cls = load_cache()
    win = {}
    for ra, rb, ta, tb in zip(P["row_a"], P["row_b"], P["t_a"], P["t_b"]):
        for r, t in ((int(ra), ta), (int(rb), tb)):
            a, b = win.get(r, (np.inf, -np.inf))
            win[r] = (min(a, t - 400.0), max(b, t + 400.0))
    owner = afg_tracks(z, cls, win, WORK / "tracks_pairs.npz")
    icao = z["icao"]
    del z, cls                    # the whole day's positions (GBs) are not needed again
    by_row = {}
    for f, (r, a, b) in owner.items():
        by_row.setdefault(r, []).append((f, a, b))
    fid_a = np.array([next((f for f, a, b in by_row.get(int(r), []) if a - 5 <= t <= b + 5), -1)
                      for r, t in zip(P["row_a"], P["t_a"])])
    fid_b = np.array([next((f for f, a, b in by_row.get(int(r), []) if a - 5 <= t <= b + 5), -1)
                      for r, t in zip(P["row_b"], P["t_b"])])
    ok = (fid_a >= 0) & (fid_b >= 0)
    if not ok.any():
        return None
    fl = Flights(WORK / "tracks_pairs.npz")
    R = resampled(fl, np.concatenate([fid_a[ok], fid_b[ok]]))
    for k in RAW:                                    # only the labels are read from here on
        delattr(fl, k)
    print(f"{len(win)} aircraft, {len(owner)} afg track pieces, {R.n} samples at 1 s around the passes "
          f"({time.time() - t0:.0f} s)")
    print(f"{ok.sum()} of {n} pairs have afg tracks around both passes")

    # spots on the ground: a 9 x 9 grid around every crossing point; for a near-parallel pair (v2), a band
    # along its whole strip (the abeam line) and +-800 m across it
    ter = Terrain()
    k = np.arange(-NODE_HALF, NODE_HALF + 1) * NODE_STEP
    de0, dn0 = [a.ravel() for a in np.meshgrid(k, k)]
    strip = P.get("strip", np.zeros(n))
    pis, des, dns, mids = [], [], [], []
    for i in np.flatnonzero(ok):
        if strip[i] > 0:
            ne, nn = P["strip_e"][i], P["strip_n"][i]            # unit vector along the strip (east, north)
            along = np.arange(-strip[i] - NODE_STEP, strip[i] + NODE_STEP + 1e-6, NODE_STEP)
            a2, c2 = [x.ravel() for x in np.meshgrid(along, np.arange(-2, 3) * NODE_STEP)]
            de_, dn_ = a2 * ne + c2 * nn, a2 * nn - c2 * ne
            mid = (c2 == 0) & (np.round((a2 - along[0]) / NODE_STEP) % 2 == 0)   # STEP4_PRUNE's first look
        else:
            de_, dn_ = de0, dn0
            mid = (np.abs(de_) <= NODE_STEP + 1) & (np.abs(dn_) <= NODE_STEP + 1)
        mids.append(mid)
        pis.append(np.full(de_.size, i))
        des.append(de_)
        dns.append(dn_)
    pi, de, dn = np.concatenate(pis), np.concatenate(des), np.concatenate(dns)
    lat, lon = offset_latlon(P["lat"][pi], P["lon"][pi], de, dn)
    print(f"{pi.size} spots ({int((strip[ok] > 0).sum())} pairs are strips)")
    ter.prefetch(lat, lon)
    cand = np.zeros(pi.size, CAND_DTYPE)
    cand["node_id"] = np.arange(pi.size)
    cand["lat"], cand["lon"], cand["elev"] = lat, lon, ter.sample(lat, lon)
    cand["fid1"], cand["t1_cpa"], cand["fid2"], cand["t2_cpa"] = fid_a[pi], P["t_a"][pi], fid_b[pi], P["t_b"][pi]
    cand["d1"], cand["d2"] = P["d_a"][pi], P["d_b"][pi]
    score_steady = float(os.environ.get("SCORE_STEADY", CFG.get("score_steady", 0.0)))
    spec = audio.steady_view(audio.load_spec(SPEC), score_steady)   # optional steady-tone view for scoring
    print(f"scoring on {SPEC.name}" + (f" with steady tones over {score_steady:g} s removed" if score_steady else ""))
    dmax = effective_delta_max(evs, 4.0)
    cfg = make_cfg(False, 60.0, dmax, F_REL, (1, 2))
    cfgs, cwin, clocks, pair_clock = [cfg], None, None, None
    if RUN is not None:                  # v3.2 mode C (PLAN_v3.2 §1.3): the given clock into afg's scorer
        clocks = scorer_clocks(WINDOWS)  # (start, tau + CLOCK_SLACK) per window; overlapping windows merged
        if "win" not in P:
            raise SystemExit(f"{WORK / 'pairs_quiet.npz'} has no window per pair ('win'): re-run step 2 in this mode")
        pair_clock = window_spans(WINDOWS)[P["win"]]     # the window both planes fit (step 2), as its scorer clock
        cfgs, cwin = [dict(cfg, clock=ck) for ck in clocks], pair_clock[pi]
        print(f"mode C: {len(clocks)} scorer clock(s), half-widths "
              f"{', '.join(f'{ck[1]:g}' for ck in clocks)} s (tau + CLOCK_SLACK)")
    return dict(evs=evs, traces=traces, fits=fits, P=P, n=n, icao=icao, fl=fl, R=R, ter=ter, pi=pi, cand=cand,
                mid=np.concatenate(mids) if mids else np.zeros(0, bool), spec=spec, cfg=cfg, cfgs=cfgs, cwin=cwin,
                clocks=clocks, pair_clock=pair_clock)


def nothing():
    """The files of a search with nothing to score."""
    e = np.zeros(0)
    np.savez(WORK / "coarse.npz", pair_score=e, order=np.zeros(0, np.int64), lat=e, lon=e, score=e,
             pair=np.zeros(0, np.int64))
    write_json(WORK / "ranked.json", [], indent=1)
    print("\n0 of 0 hypotheses reproduce the traced curves; best 10:")


def main():
    not_in_k(RUN, "step4_score.py")                  # v3.2: mode K runs kt_score.py instead
    with np.load(WORK / "pairs_quiet.npz") as Q:
        n0 = len(Q["lat"])
        spots = spot_count(Q["strip"] if "strip" in Q else np.zeros(n0))
    if n0 == 0:                                      # v3.2.1: no pair left (common in a clock-filtered search S<k>):
        print(f"0 pairs to score against {SPEC.name}: nothing to score")   # an empty ranking, not a crash in
        nothing()                                                           # afg_tracks (no window to read)
        return
    if not limit.fits("score", spots):               # v3.3: this search would take the run past its limit
        return
    S = prepare()
    if S is None:                                    # v3.3: no pair's flights have enough positions around both passes
        nothing()
        return
    evs, traces, fits, n, icao, fl, R, ter, pi, cand, spec, cfgs, cwin, clocks, pair_clock = (
        S[k] for k in ("evs", "traces", "fits", "n", "icao", "fl", "R", "ter", "pi", "cand", "spec", "cfgs",
                       "cwin", "clocks", "pair_clock"))
    model = CurveModel(R, C)
    scorer.start()
    if PRUNE:
        print(f"prune: full grid for the best {PRUNE} pairs only (STEP4_PRUNE; changes results)")
    t0 = time.time()
    if PRUNE:
        mid = S["mid"]
        cs = np.full(len(cand), -np.inf)
        cs[mid] = scorer.coarse(model, spec, evs, cand, cfgs, cwin, np.flatnonzero(mid))
        first = np.full(n, -np.inf)
        np.maximum.at(first, pi, cs)
        full = np.argsort(-first)[:PRUNE]
        rest = np.flatnonzero(~mid & np.isin(pi, full))
        cs[rest] = scorer.coarse(model, spec, evs, cand, cfgs, cwin, rest)
        print(f"prune: {int(mid.sum())} middle spots, then {rest.size} more for the best {full.size} pairs")
    else:
        cs = scorer.coarse(model, spec, evs, cand, cfgs, cwin)
    print(f"coarse pass: {len(cand)} spots in {time.time() - t0:.0f} s")
    pbest = np.full(n, -np.inf)
    np.maximum.at(pbest, pi, cs)
    order = np.argsort(-pbest)
    np.savez(WORK / "coarse.npz", pair_score=pbest, order=order, lat=cand["lat"], lon=cand["lon"], score=cs, pair=pi)

    # fine pass on the best pairs (afg's own score_candidates: re-scores their spots, refines to 25 m)
    top = order[:TOP_PAIRS]

    def run(item):                 # afg's score_candidates on one group (mode C: that window's clock, as v3.1.1)
        group, clock = item
        sub = cand[np.isin(pi, group)]
        kw = {} if clock is None else {"clock": clock}
        return score_candidates(sub, R, spec, evs, ter, C, 2.0, len(group), 4, 100.0, 1, None,
                                (1, 2), "joint", 60.0, 4.0, F_REL, **kw)[0]
    t0 = time.time()
    ranked = sorted(scorer.fine(fine_groups(top, clocks, pair_clock), run), key=lambda r: -r["total"])
    trace_check(R, ranked, evs, traces, fits, C, 2.0, 60.0, F_REL)
    ranked = rank_consistent(ranked, 2)
    print(f"fine pass: {len(ranked)} hypotheses from {len(top)} pairs in {time.time() - t0:.0f} s")
    for r in ranked:
        r["flight1"], r["flight2"] = fl.label(r["fid1"]), fl.label(r["fid2"])
        r["hex1"], r["hex2"] = str(fl.hex[r["fid1"]]), str(fl.hex[r["fid2"]])
    write_json(WORK / "ranked.json", ranked, indent=1, default=float)

    cons = [r for r in ranked if r["trace_check"]["consistent"] is not False]
    print(f"\n{len(cons)} of {len(ranked)} hypotheses reproduce the traced curves; best 10:")
    for i, r in enumerate(cons[:10]):
        print(f"  {i + 1:2d}. score {r['total']:6.2f}  {r['lat']:.4f}, {r['lon']:.4f}  "
              f"{r['flight1']} + {r['flight2']}  "
              f"start {time.strftime('%H:%M:%S', time.gmtime(r['rec_start_utc']))} UTC  pitch x{r['scales']}")
    if len(cons) > 1:
        leader = (cons[0]["fid1"], cons[0]["fid2"])
        runner_up = next(r["total"] for r in cons if (r["fid1"], r["fid2"]) != leader)
        print(f"margin over the next distinct pair: "
              f"{(cons[0]['total'] - runner_up) / cons[0]['total'] * 100:.0f} %")

    # ---- answer key: grading only ----
    key = truth()
    if key is None:
        print("\nno answer key (blind): not graded")
        return
    print("\nanswer key (grading only):")
    pair = tuple(key.get("pair", ()))
    if pair:                                             # where did the true pair get lost? (v2)
        def has(path):
            Q = np.load(path)
            return np.flatnonzero((icao[Q["row_a"]] == pair[0]) & (icao[Q["row_b"]] == pair[1]))
        in2, in3 = has(WORK / "pairs.npz"), has(WORK / "pairs_quiet.npz")
        print(f"  true pair {key.get('names', pair)}: step 2 {'kept' if in2.size else 'DROPPED (pairing)'}, "
              f"step 3 {'kept' if in3.size else ('DROPPED (quiet check)' if in2.size else '-')}")
        if in2.size and not in3.size:
            C3 = np.load(WORK / "pairs_checked.npz")
            j = has(WORK / "pairs_checked.npz")[0]
            print(f"    quiet violations {int(C3['quiet_violations'][j])}, first {C3['first_violator'][j]}")
        if in3.size:
            rank = int(np.flatnonzero(order == in3[0])[0]) + 1
            print(f"  coarse rank {rank} of {n}, best coarse score {pbest[in3[0]]:.2f} (leader {pbest[order[0]]:.2f})")
            fin = [i for i, r in enumerate(cons) if (r["hex1"], r["hex2"]) == pair]
            where = f"rank {fin[0] + 1} of the consistent hypotheses" if fin else "not in the fine pass"
            print(f"  fine pass: {where}")
    for i, r in enumerate(cons[:3]):
        clock = f"clock {r['rec_start_utc'] - key['rec_start_utc']:+.1f} s, " if key.get("rec_start_utc") else ""
        print(f"  #{i + 1}: {grade(r['lat'], r['lon']) / 1000:.2f} km from the answer, "
              f"{clock}pair {r['hex1']}+{r['hex2']}")


if __name__ == "__main__":
    main()
