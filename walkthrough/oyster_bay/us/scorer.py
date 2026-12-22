"""The spectrogram scorer of step 4 and mode K: afg's score_point / score_candidates, compiled or afg's own.

PR #16 (dev/step4-speedup) made step 4 score with fastscore.py, afg's brightness scorer as Numba loops, on
STEP4_WORKERS threads in one process, instead of multiprocessing.Pool(4): Windows starts pool workers empty, so the
old step 4 failed there with KeyError, and each worker copied the spectrogram. This module is that driver, shared by
step4_score.py (modes A and C) and kt_score.py (mode K, which had the same Pool(4) pattern), so every pass that
scores the spectrogram runs the same way in every mode.

STEP4_MODE (environment):
  fast       (the default) fastscore: the same formulas in the same order as afg; afg averages float32 samples in
             float32, fastscore sums them in float64, so totals differ in about the 7th digit (PR #16: identical pair
             order over 2,801 Oyster Bay pairs, coarse scores within 4e-6, the same 212 fine hypotheses, totals
             within 2e-6). Without numba installed, reference is used instead (said once).
  reference  afg's own score_point, one core, serial: every number is v3.1.1's, bit for bit (the same calls on the
             same spots in the same order as the old Pool(4) code; the fine pass keeps v3.1's groups). Use it for
             dev/golden.py hash gates against records made before PR #16.
STEP4_WORKERS: threads (default 4: v3.1's Pool(4)); changes the speed only. The fine pass keeps v3.1's FINE_GROUPS
groups whatever the thread count, so the order of hypotheses with equal totals is v3.1's too.

The per-window clock of modes C and K (cfg["clock"] = (start, tau + CLOCK_SLACK)) goes into the compiled coarse pass
as one clock per spot (fastscore.score_spots(clocks=)); score_candidates passes its clock= to score_point, which
fastscore.score_point honours as afg does.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np

import common  # noqa: F401  (first: it puts afg on sys.path)

from afg import scoring as afg_scoring
from afg.geo import geodetic_to_ecef

AFG_SCORE_POINT = afg_scoring.score_point    # afg's own, captured before any swap (reference and fallbacks)
FINE_GROUPS = 4                              # v3.1's fine-pass groups per window (its Pool(4)): kept, not a setting
MODES = ("fast", "reference")


def mode_of(environ=None):
    """STEP4_MODE (fast | reference), fast falling back to reference when numba is missing. Returns (mode, note)."""
    env = os.environ if environ is None else environ
    m = env.get("STEP4_MODE", "fast") or "fast"
    if m not in MODES:
        raise SystemExit(f"STEP4_MODE={m!r}: use one of {', '.join(MODES)}")
    if m == "fast":
        try:
            import numba  # noqa: F401
        except ImportError:
            return "reference", "numba is not installed (pip install numba): using afg's own scorer on one core"
    return m, None


MODE, NOTE = mode_of()
WORKERS = max(1, int(os.environ.get("STEP4_WORKERS", "4") or 4))


def describe():
    """One line for the step's log."""
    return (f"scorer: {MODE}" + ("" if MODE == "reference" else f", {WORKERS} threads")
            + (f" ({NOTE})" if NOTE else ""))


def start():
    """Print the scorer line and set numba's thread count (fast)."""
    print(describe())
    if MODE == "fast":
        import numba
        numba.set_num_threads(min(WORKERS, numba.config.NUMBA_NUM_THREADS))


def _without_clock(cfg):
    return {k: v for k, v in cfg.items() if k != "clock"}


def _same_cfg(a, b):
    """True when two score cfgs are the same apart from "clock" (arrays compared by value)."""
    a, b = _without_clock(a), _without_clock(b)
    if a.keys() != b.keys():
        return False
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


def coarse(model, spec, evs, cand, cfgs, cfg_index=None, idx=None, nev=2):
    """The joint coarse score of cand[idx] (every spot when idx is None); -inf where score_point gives None (too
    little track, or no shift inside the clock). cfgs: score cfgs (make_cfg, each with or without a "clock");
    cfg_index: per spot of cand, which cfg (None: cfgs[0] for every spot). nev: 2 events (fid1, fid2; step 4) or 1
    (fid1; mode K). Reference: afg's score_point spot by spot, as the old worker loop did."""
    sel = np.arange(len(cand)) if idx is None else np.asarray(idx, np.int64)
    ci = np.zeros(len(cand), np.int64) if cfg_index is None else np.asarray(cfg_index, np.int64)
    cd = cand[sel]
    if MODE == "reference":
        out = np.full(len(sel), -np.inf)
        for j, (c, k) in enumerate(zip(cd, ci[sel])):
            obs = geodetic_to_ecef(c["lat"], c["lon"], c["elev"] + 2.0)
            fids = [c["fid1"], c["fid2"]][:nev]
            tcs = [c["t1_cpa"], c["t2_cpa"]][:nev]
            r = AFG_SCORE_POINT(model, spec, evs, obs, fids, tcs, cfgs[k])
            if r is not None:
                out[j] = r["total"]
        return out
    import fastscore
    base = _without_clock(cfgs[0])
    if not all(_same_cfg(cfgs[0], c) for c in cfgs[1:]):
        raise ValueError("scorer.coarse: the cfgs must differ only in their clock")
    clk = np.array([c["clock"] if c.get("clock") is not None else (np.nan, np.nan) for c in cfgs], np.float64)
    if not len(sel):
        return np.full(0, -np.inf)
    obs = np.atleast_2d(geodetic_to_ecef(cd["lat"], cd["lon"], cd["elev"] + 2.0))        # (n, 3)
    fids = np.c_[cd["fid1"], cd["fid2"]][:, :nev]
    tcs = np.c_[cd["t1_cpa"], cd["t2_cpa"]][:, :nev]
    return fastscore.score_spots(model, spec, evs, obs, fids, tcs, base, clocks=clk[ci[sel]])


@contextmanager
def compiled_score_point():
    """afg's score_candidates looks score_point up at call time: swap in fastscore's for the fine pass (fast mode;
    traces and wind still go to afg's own), and put afg's back afterwards."""
    if MODE == "reference":
        yield
        return
    import fastscore
    afg_scoring.score_point = fastscore.score_point
    try:
        yield
    finally:
        afg_scoring.score_point = AFG_SCORE_POINT


def fine(items, run):
    """run(item) -> list of hypotheses, for each item (a fine-pass group); the lists joined in item order, as the old
    Pool.map did. Fast: WORKERS threads (fastscore releases the GIL). Reference: serially, afg's own scorer."""
    items = list(items)
    if not items:
        return []
    with compiled_score_point():
        if MODE == "reference" or WORKERS == 1 or len(items) == 1:
            parts = [run(it) for it in items]
        else:
            with ThreadPoolExecutor(min(WORKERS, len(items))) as ex:
                parts = list(ex.map(run, items))
    return [r for part in parts for r in part]


def groups(idx):
    """v3.1's fine-pass groups of a set of pairs or planes (np.array_split into FINE_GROUPS, empty ones dropped)."""
    return [g for g in np.array_split(np.asarray(idx), FINE_GROUPS) if g.size]
