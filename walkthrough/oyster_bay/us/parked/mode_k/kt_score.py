"""PARKED (v3.3 PR-A, PARKED_MODE_K.md): mode K is documentation, not practice, until the user says otherwise; nothing
runs this file (modes.py never selects K, and run.sh has no K branch: parked/mode_k/run_k.sh.txt).

v3.2 mode K, scoring (PLAN_v3.2 §1.2 step 3, PR-5b): afg's own scorer on every patch kt_seed.py laid, one event.

Each seed (one fly-over fit) is its own search, scored with that one event and the given clock:
  1. afg's coarse pass (score_point, the spectrogram brightness under the curve the spot would hear from the plane's
     real ADS-B path) on every spot of every patch, with cfg["clock"] = (window start, tau + CLOCK_SLACK): a time
     shift that puts the start outside it is not allowed (scorer.py, as step 4: compiled on STEP4_WORKERS threads,
     or afg's own with STEP4_MODE=reference);
  2. each window's planes, ranked by their best coarse score, go through afg's score_candidates with that one event
     (nev = 1) and clock= in batches of K_TOP_PLANES (step 4's TOP_PAIRS): the fine pass and the hill-climb to 25 m,
     both sides of a track kept. The next batch runs while the last one gave a finalist, so the trace-consistent
     planes below the first 100 are checked too (PLAN_v3.2 §1.2 step 3, "every trace-consistent hypothesis"; PR-5b
     review): a window stops at the first batch without a finalist, or when every plane is scored. PR-5c's nulls must
     run this same rule, so E[others] and p_luck stay exchangeable;
  3. afg's trace_check: does the hypothesis' model curve reproduce the seed's traced points?
Every hypothesis whose curve reproduces the trace (trace_check consistent) is a finalist: no top-25 cut. Its start
lies inside its window (tol + CLOCK_SLACK, step 5's rule per window) by construction: score_point's clock forbids
every other shift. Each finalist records its plane's coarse rank and batch, its seed's hold-out group (PR-5c: the
seed's whole group is not evidence for it, and two seeds of one group are not independent searches) and in_region
(inputs.json's region is applied at the verdict, PR-5c). The hold-out evidence and the verdict are
PR-5c's; one curve alone is reproduced by many wrong planes (afg's trace_check docstring), so a K finalist is a
proposal, not a location (PR-5c: kt_evidence.py rates it on the rest of the recording, kt_verdict.py decides).

Output: WORK (the K folder)/ranked_k.json: the run, per seed and window the counts and seconds, and every finalist
with its seed, group, window, plane, site, score, start, coarse rank and trace check. Mode K only.
"""
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))   # v3.3 PR-A, parked: the walkthrough's modules (us/)

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")         # before numpy loads, as step 4: the scoring threads do the work

import time
from pathlib import Path

import numpy as np

import scorer
from common import (
    CFG,
    CLOCK_SLACK,
    F_REL,
    K_TOP_PLANES,
    K_TRACK_PAD,
    KC_VERSION,
    REC,
    RUN,
    SPEC,
    WINDOWS,
    WORK,
    C,
    Terrain,
    afg_tracks,
    load_cache,
    read_json,
    read_trace,
    write_json,
)

from afg import audio
from afg.scoring import CurveModel, effective_delta_max, make_cfg, score_candidates, trace_check
from afg.search import CAND_DTYPE
from afg.tracks import Flights, Resampled

from kt_fits import in_region
from modes import describe

G = {}                                            # read-only state of the scoring threads (scorer.py)


def _fine(item):
    """afg's score_candidates on the spots of some planes of one window, one event, that window's clock."""
    fids, w = item
    sub = G["cand"][G["seed_mask"] & (G["cwin"] == w) & np.isin(G["cand"]["fid1"], fids)]
    ranked, _, _ = score_candidates(sub, G["R"], G["spec"], G["evs"], G["ter"], C, 2.0, len(fids), 4, 100.0, 1, None,
                                    (1, 2), "joint", 60.0, 4.0, F_REL, clock=G["clocks"][w])
    for r in ranked:
        r["win"] = int(w)
    return ranked


def afg_fids(owner, rows, t):
    """The afg track piece of each (cache row, time), as step 4 maps its pairs (-1 when no piece covers it)."""
    by_row = {}
    for f, (r, a, b) in owner.items():
        by_row.setdefault(r, []).append((f, a, b))
    return np.array([next((f for f, a, b in by_row.get(int(r), []) if a - 5 <= x <= b + 5), -1)
                     for r, x in zip(rows, t)], np.int64)


def top_planes(cs, fid, win, n=None):
    """The n best (window, plane) keys by their best coarse score (finite only), best first (all with n None)."""
    ok = np.isfinite(cs)
    best = {}
    for c, f, w in zip(cs[ok], fid[ok], win[ok]):
        k = (int(w), int(f))
        if c > best.get(k, -np.inf):
            best[k] = float(c)
    return sorted(best, key=lambda k: -best[k])[:n]


def is_finalist(r):
    """A finalist: its model curve reproduces the seed's traced points (afg trace_check consistent)."""
    return (r.get("trace_check") or {}).get("consistent") is True


def fine_in_batches(order, batch, run):
    """The fine pass in batches, per window: order {window: [plane, ...] best coarse score first}; run({window:
    [plane, ...]}) scores one batch of each active window and returns its hypotheses (dicts with "win", "fid1" and
    afg's trace_check). A window runs its next `batch` planes while its last batch gave a finalist (is_finalist), and
    stops at the first batch without one, or when every plane is scored. Returns (finalists, each with coarse_rank
    (1 = best) and fine_batch; per-window stats [{"planes", "fine_planes", "batches", "finalists", "stop"}]; the
    number of hypotheses; how many were not trace-consistent)."""
    wst = [{"planes": len(order[w]), "fine_planes": 0, "batches": 0, "finalists": 0,
            "stop": None if order[w] else "no plane scored inside the clock"} for w in sorted(order)]
    fin, n_hyp, n_not = [], 0, 0
    active, b = [w for w in sorted(order) if order[w]], 0
    while active:
        planes = {w: order[w][b * batch:(b + 1) * batch] for w in active}
        rank = {(w, int(f)): b * batch + i + 1 for w, fw in planes.items() for i, f in enumerate(fw)}
        ranked = run(planes)
        n_hyp += len(ranked)
        new = dict.fromkeys(active, 0)
        for r in ranked:
            if not is_finalist(r):
                n_not += 1
                continue
            r.update(coarse_rank=rank[(r["win"], int(r["fid1"]))], fine_batch=b + 1)
            new[r["win"]] += 1
            fin.append(r)
        nxt = []
        for w in active:
            x = wst[w]
            x["fine_planes"] += len(planes[w])
            x["batches"] += 1
            x["finalists"] += new[w]
            if not new[w]:
                x["stop"] = "a batch without a finalist"
            elif (b + 1) * batch >= len(order[w]):
                x["stop"] = "every plane scored"
            else:
                nxt.append(w)
        active, b = nxt, b + 1
    return fin, wst, n_hyp, n_not


def score_seed(s, fit, spots, wins, label, batch=K_TOP_PLANES):
    """One seed's search: returns (finalists, stats). s, fit: the seed (its index and kt_fits entry); spots: indices
    into G["cand"] of its spots; wins: the clock windows ((start, tau), ...: common.WINDOWS), label: their labels;
    batch: planes per fine-pass batch."""
    t0 = time.time()
    e = fit["constraints"]
    evs = [e]
    trace = tuple(read_trace(fit["trace_csv"]).T)
    dmax = effective_delta_max(evs, 4.0)
    clocks = [(start, tau + CLOCK_SLACK) for start, tau in wins]
    G.update(evs=evs, clocks=clocks,
             cfgs=[dict(make_cfg(False, 60.0, dmax, F_REL, (1, 2)), clock=ck) for ck in clocks])
    stats = {"seed": fit["name"], "group": fit.get("group"), "spots": int(spots.size)}
    cs = np.full(spots.size, -np.inf)
    if spots.size:                               # afg's coarse score of each spot, one event, its window's clock
        cs = scorer.coarse(G["model"], G["spec"], evs, G["cand"], G["cfgs"], G["cwin"], spots, nev=1)
    cand = G["cand"]
    order = {}
    for w in range(len(clocks)):                 # each window's planes, best coarse score first
        m = G["cwin"][spots] == w
        order[w] = [f for _, f in top_planes(cs[m], cand["fid1"][spots][m], G["cwin"][spots][m])]
    sel = np.zeros(len(cand), bool)
    sel[spots] = True
    G["seed_mask"] = sel                         # this seed's spots only: each seed is its own search

    def run(planes):                             # one batch: afg's fine pass (scorer.py), then the trace check
        groups = [(g, w) for w, fw in planes.items() for g in scorer.groups(np.asarray(fw, np.int64))]
        ranked = scorer.fine(groups, _fine)
        trace_check(G["R"], ranked, evs, [trace], [fit["fit"]], C, 2.0, 60.0, F_REL)
        return ranked

    fin, wst, n_hyp, n_trace = fine_in_batches(order, batch, run)
    for x, lab in zip(wst, label, strict=True):
        x["window"] = lab
    for r in fin:
        w = r["win"]
        r.update(seed=fit["name"], seed_index=int(s), group=fit.get("group"), window=label[w],
                 clock_offset_s=r["rec_start_utc"] - wins[w][0])
    fin.sort(key=lambda r: -r["total"])
    stats.update(coarse_scored=int(np.isfinite(cs).sum()), fine_planes=sum(x["fine_planes"] for x in wst),
                 windows=wst, hypotheses=n_hyp, not_trace_consistent=n_trace, finalists=len(fin),
                 seconds=round(time.time() - t0, 1))
    return fin, stats


def main():
    if RUN is None or RUN["mode"] != "K":
        raise SystemExit("kt_score.py is mode K's (v3.2.1: the fallback when the picker stops): set INPUTS to an "
                         "inputs.json with tol_s <= 15 s, and INPUTS_MODE=K when the recording has a config.json")
    seeds = read_json(WORK / "seeds_k.json")
    base = "config.json" if (Path(REC) / "config.json").exists() else "k_base.json"
    if seeds.get("base") != base:
        raise SystemExit(f"kt_score.py: {WORK / 'seeds_k.json'} was seeded from {seeds.get('base')}, but the "
                         f"recording now runs from {base}: delete {WORK} to run mode K again")
    region = RUN["inputs"].get("region")
    P = dict(np.load(WORK / "patches_k.npz"))
    fits = seeds["fits"]
    label = [w["label"] for w in RUN["windows"] if w.get("searched", True)]
    n = len(P["lat"])
    print(f"mode K: {len(fits)} seed(s), {n} spots to score against {SPEC.name}")
    out = {"run": describe(RUN), "pipeline_version": KC_VERSION, "region": region,
           "rule": "finalist: afg trace_check consistent with the seed's trace; one event per search (the seed), afg "
                   "score_point / score_candidates with the window's clock (start, tol + CLOCK_SLACK), so every start "
                   f"lies inside its window; fine pass in batches of {K_TOP_PLANES} planes by coarse rank, per "
                   "window, until a batch gives no finalist or every plane is scored; the region only flags "
                   "(in_region)",
           "seeds": [], "finalists": []}
    if n:
        t0 = time.time()
        z, cls = load_cache()
        win = {}
        for r, t in zip(P["row"], P["t_cpa"]):
            a, b = win.get(int(r), (np.inf, -np.inf))
            win[int(r)] = (min(a, t - K_TRACK_PAD), max(b, t + K_TRACK_PAD))
        owner = afg_tracks(z, cls, win, WORK / "tracks_k.npz")
        del z, cls
        fl = Flights(WORK / "tracks_k.npz")
        R = Resampled(fl, dt=1.0)
        print(f"{len(win)} aircraft, {len(owner)} afg track pieces, {R.n} samples at 1 s ({time.time() - t0:.0f} s)")
        fid = afg_fids(owner, P["row"], P["t_cpa"])
        ok = fid >= 0
        print(f"{ok.sum()} of {n} spots have an afg track around their pass")
        ter = Terrain()
        ter.prefetch(P["lat"], P["lon"])
        cand = np.zeros(n, CAND_DTYPE)
        cand["node_id"] = np.arange(n)
        cand["lat"], cand["lon"], cand["elev"] = P["lat"], P["lon"], ter.sample(P["lat"], P["lon"])
        cand["fid1"], cand["t1_cpa"], cand["d1"] = fid, P["t_cpa"], P["d"]
        cand["fid2"], cand["t2_cpa"] = -1, np.nan
        score_steady = float(os.environ.get("SCORE_STEADY", CFG.get("score_steady", 0.0)))
        spec = audio.steady_view(audio.load_spec(SPEC), score_steady)
        print(f"scoring on {SPEC.name}"
              + (f" with steady tones over {score_steady:g} s removed" if score_steady else ""))
        G.update(model=CurveModel(R, C), spec=spec, cand=cand, cwin=P["win"], R=R, ter=ter)
        scorer.start()
        for s, f in enumerate(fits):
            if not f.get("seed", True):          # v3.2 PR-5d: a hold-out only (kt_fits.seed_reasons), no search
                out["seeds"].append({"seed": f["name"], "group": f.get("group"), "seed_refused": f.get("seed_why"),
                                     "spots": 0, "finalists": 0})
                print(f"seed {f['name']}: not a seed ({', '.join(f.get('seed_why') or [])}): hold-out only")
                continue
            spots = np.flatnonzero((P["seed"] == s) & ok)
            fin, st = score_seed(s, f, spots, WINDOWS, label)
            for r in fin:
                r["flight"], r["hex"], r["row"] = fl.label(r["fid1"]), str(fl.hex[r["fid1"]]), int(owner[r["fid1"]][0])
                r["in_region"] = bool(in_region(r["lat"], r["lon"], region))
            out["seeds"].append(st)
            out["finalists"] += fin
            print(f"seed {f['name']}: {st['spots']} spots, {st['coarse_scored']} scored inside the clock, fine pass on "
                  f"{st['fine_planes']} planes, {st['hypotheses']} hypotheses, {st['finalists']} finalists "
                  f"({st['not_trace_consistent']} fail the trace check; {st['seconds']:.0f} s)")
            for x in st["windows"]:
                print(f"    window {x['window']}: {x['planes']} planes, {x['fine_planes']} in {x['batches']} fine "
                      f"batch(es), {x['finalists']} finalists, stopped: {x['stop']}")
            for i, r in enumerate(sorted(fin, key=lambda r: -r["total"])[:5]):
                print(f"    {i + 1}. score {r['total']:6.2f}  {r['lat']:.4f}, {r['lon']:.4f}  {r['flight']}  "
                      f"start {r['clock_offset_s']:+.1f} s from window {r['window']}  pitch x{r['scales'][0]:.3f}  "
                      f"coarse rank {r['coarse_rank']}" + ("" if r["in_region"] else "  (outside the region)"))
    out["finalists"].sort(key=lambda r: (r["seed_index"], -r["total"]))
    write_json(WORK / "ranked_k.json", out, indent=1, default=float)
    print(f"{len(out['finalists'])} finalists over {len(fits)} seed(s) (their evidence: kt_evidence.py, the verdict: "
          f"kt_verdict.py); wrote {WORK / 'ranked_k.json'}")


if __name__ == "__main__":
    main()
