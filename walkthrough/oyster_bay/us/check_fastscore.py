"""Check fastscore.py against afg's own score_point on step 4's real spots, and time both.

    python check_fastscore.py [N_SPOTS] [--profile]

Uses the same inputs as step4_score.py (run steps 1-3 first). Picks N_SPOTS spots (default 300) at random,
scores each with afg.scoring.score_point and fastscore.score_point, with the coarse settings and the fine
settings, and prints the largest differences and the time per spot. --profile also prints where afg's own
coarse scoring spends its time (cProfile, top 15 by own time).
"""
import step4_score as s4  # noqa: I001  (first: it caps BLAS threads before numpy loads)

import cProfile
import io
import pstats
import sys
import time

import numba
import numpy as np
from common import F_REL

import fastscore
import scorer
from afg.geo import geodetic_to_ecef
from afg.scoring import CurveModel, effective_delta_max, make_cfg, score_point


def main():
    n_spots = int(next((a for a in sys.argv[1:] if a.isdigit()), 300))
    numba.set_num_threads(scorer.WORKERS)
    S = s4.prepare()
    model, spec, evs, cand = CurveModel(S["R"], s4.C), S["spec"], S["evs"], S["cand"]
    pick = np.sort(np.random.default_rng(0).choice(len(cand), min(n_spots, len(cand)), replace=False))
    dmax = effective_delta_max(evs, 4.0)
    cfgs = {"coarse": S["cfg"], "fine": make_cfg(True, 60.0, dmax, F_REL, (1, 2))}

    def run(fn, cfg, idx):
        out = []
        for i in idx:
            c = cand[i]
            obs = geodetic_to_ecef(c["lat"], c["lon"], c["elev"] + 2.0)
            out.append(fn(model, spec, evs, obs, [c["fid1"], c["fid2"]], [c["t1_cpa"], c["t2_cpa"]], cfg))
        return out

    run(fastscore.score_point, cfgs["coarse"], pick[:2])          # compile once, not timed
    fastscore.score_spots(model, spec, evs, np.zeros((1, 3)), [[cand[0]["fid1"], cand[0]["fid2"]]],
                          [[cand[0]["t1_cpa"], cand[0]["t2_cpa"]]], cfgs["coarse"])
    for name, cfg in cfgs.items():
        idx = pick if name == "coarse" else pick[: max(20, len(pick) // 10)]     # fine is ~40x dearer
        t0 = time.perf_counter()
        ref = run(score_point, cfg, idx)
        t_ref = time.perf_counter() - t0
        t0 = time.perf_counter()
        new = run(fastscore.score_point, cfg, idx)
        t_new = time.perf_counter() - t0
        both = [(a, b) for a, b in zip(ref, new) if a is not None or b is not None]
        assert all((a is None) == (b is None) for a, b in both), "a spot scored by one and not the other"
        both = [(a, b) for a, b in both if a is not None]
        d_tot = max(abs(a["total"] - b["total"]) for a, b in both)
        rel = max(abs(a["total"] - b["total"]) / max(abs(a["total"]), 1e-9) for a, b in both)
        same = sum(a["delta"] == b["delta"] and a["scales"] == b["scales"] for a, b in both)
        print(f"{name}: {len(idx)} spots ({len(both)} scored)  afg {t_ref / len(idx) * 1e3:.2f} ms/spot, "
              f"compiled 1 thread {t_new / len(idx) * 1e3:.3f} ms/spot ({t_ref / t_new:.0f}x)")
        print(f"  largest total difference {d_tot:.2e} ({rel:.1e} relative); same shift and pitch picks: "
              f"{same}/{len(both)}")
    obs = geodetic_to_ecef(cand["lat"][pick], cand["lon"][pick], cand["elev"][pick] + 2.0)
    t0 = time.perf_counter()
    batch = fastscore.score_spots(model, spec, evs, obs, np.c_[cand["fid1"][pick], cand["fid2"][pick]],
                                  np.c_[cand["t1_cpa"][pick], cand["t2_cpa"][pick]], cfgs["coarse"])
    t_b = time.perf_counter() - t0
    ref = np.array([-np.inf if r is None else r["total"] for r in run(score_point, cfgs["coarse"], pick)])
    fin = np.isfinite(ref)
    assert (np.isfinite(batch) == fin).all()
    print(f"batched coarse ({scorer.WORKERS} threads): {t_b / len(pick) * 1e3:.3f} ms/spot; "
          f"largest difference to afg {np.max(np.abs(batch[fin] - ref[fin])):.2e}")
    if "--profile" in sys.argv:
        pr = cProfile.Profile()
        pr.enable()
        run(score_point, cfgs["coarse"], pick)
        pr.disable()
        buf = io.StringIO()
        pstats.Stats(pr, stream=buf).sort_stats("tottime").print_stats(15)
        print(buf.getvalue())


if __name__ == "__main__":
    main()
