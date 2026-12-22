"""Compiled (Numba) copy of afg's brightness scorer, for step 4.

afg.scoring.score_point models one microphone spot at a time: two emission-time curves from the ADS-B
tracks, then a bilinear read of the whitened spectrogram under every (time shift, pitch scale, harmonic)
placement. In NumPy that is ~20 array calls and ~10 MB of float64 temporaries per spot. Here the same
arithmetic runs as plain loops:

- score_point(...)        drop-in for afg.scoring.score_point (brightness scores, no traces); releases the
                          GIL, so several Python threads can run it at once (afg's fine pass).
- score_spots(...)        every spot of many flight pairs in one parallel call (the coarse pass), one Numba
                          thread per spot. No worker processes, so the spectrogram and tracks are not copied.

Same formulas, same order of operations as afg (physics.doppler_from_track, scoring._event_scores,
audio.sample_spec with scipy map_coordinates order=1, mode="constant"). The only difference: afg averages
float32 samples in float32, this sums them in float64, so totals differ in about the 7th digit.
check_fastscore.py compares the two on real data.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from afg import scoring as _afg


@nb.njit(cache=True, nogil=True)
def _curve(Rt, Rpos, Rvel, a, b, ox, oy, oz, c, t_rx, ratio, rng):
    """physics.doppler_from_track with f0 = 1, no wind, into t_rx/ratio/rng[:b - a]; then CurveModel.curve's
    closest-approach time. Returns (t_cpa_rx, d_cpa)."""
    n = b - a
    kmin, rmin = 0, np.inf
    for j in range(n):
        dx, dy, dz = Rpos[a + j, 0] - ox, Rpos[a + j, 1] - oy, Rpos[a + j, 2] - oz
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        rdot = (dx * Rvel[a + j, 0] + dy * Rvel[a + j, 1] + dz * Rvel[a + j, 2]) / max(r, 1e-9)
        t_rx[j] = Rt[a + j] + r / c
        ratio[j] = 1.0 / (1.0 + rdot / c)
        rng[j] = r
        if r < rmin:
            kmin, rmin = j, r
    k = kmin
    if k == 0 or k == n - 1:
        return t_rx[k], rmin
    y0, y1, y2 = rng[k - 1] ** 2, rng[k] ** 2, rng[k + 1] ** 2
    den = y0 - 2 * y1 + y2
    dl = 0.5 * (y0 - y2) / den if den > 0 else 0.0
    x = k + dl                                    # np.interp(x, arange(n), t_rx)
    j = int(math.floor(x))
    if j >= n - 1:
        return t_rx[n - 1], rmin
    return (t_rx[j + 1] - t_rx[j]) * (x - j) + t_rx[j], rmin


@nb.njit(cache=True, nogil=True)
def _search(key, arr, n, guess):
    """NumPy's binary_search_with_guess (numpy/_core/src/multiarray/compiled_base.c), line for line. Copied
    exactly, not just 'a binary search', because a glitch in the ADS-B can make a curve's reception times run
    backwards for a moment; np.interp is then undefined but deterministic, and this gives the same answer."""
    imin, imax = 0, n
    if key > arr[n - 1]:
        return n
    if key < arr[0]:
        return -1
    if n <= 4:
        i = 1
        while i < n and key >= arr[i]:
            i += 1
        return i - 1
    guess = max(1, min(guess, n - 3))
    if key < arr[guess]:
        if key < arr[guess - 1]:
            imax = guess - 1
            if guess > 8 and key >= arr[guess - 8]:
                imin = guess - 8
        else:
            return guess - 1
    else:
        if key < arr[guess + 1]:
            return guess
        if key < arr[guess + 2]:
            return guess + 1
        imin = guess + 2
        if guess < n - 8 - 1 and key < arr[guess + 8]:
            imax = guess + 8
    while imin < imax:
        imid = imin + ((imax - imin) >> 1)
        if key >= arr[imid]:
            imin = imid + 1
        else:
            imax = imid
    return imin - 1


@nb.njit(cache=True, nogil=True)
def _interp(u, xp, fp, n, j):
    """One element of np.interp(..., xp[:n], fp[:n], left=nan, right=nan); j is the previous element's index
    (NumPy's guess, 0 for the first). Returns (value, index)."""
    j = _search(u, xp, n, j)
    if j == -1 or j == n:
        return np.nan, j
    if j == n - 1 or xp[j] == u:
        return fp[j], j
    slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
    v = slope * (u - xp[j]) + fp[j]
    if np.isnan(v):
        v = slope * (u - xp[j + 1]) + fp[j + 1]
        if np.isnan(v) and fp[j] == fp[j + 1]:
            v = fp[j]
    return v, j


@nb.njit(cache=True, nogil=True)
def _sample(W, ti, fi):
    """scipy map_coordinates(W, [[fi], [ti]], order=1, mode='constant', cval=0) for one point."""
    nf, nt = W.shape
    if not (fi >= 0.0 and fi <= nf - 1 and ti >= 0.0 and ti <= nt - 1):
        return 0.0
    i0, j0 = int(fi), int(ti)
    wf, wt = fi - i0, ti - j0
    i1, j1 = min(i0 + 1, nf - 1), min(j0 + 1, nt - 1)
    return ((1 - wf) * ((1 - wt) * W[i0, j0] + wt * W[i0, j1])
            + wf * ((1 - wt) * W[i1, j0] + wt * W[i1, j1]))


@nb.njit(cache=True, nogil=True)
def _event(W, tt0, dtt, ff0, dff, t_rx, ratio, n, off, rec_center, f0, half_w, step, deltas, scales, harm,
           clip_lo, clip_hi, S):
    """scoring._event_scores into S[n_scales, n_deltas]."""
    rec = rec_center + np.arange(-half_w, half_w + step / 2, step)
    nr, nd, ns, nh = rec.size, deltas.size, scales.size, harm.size
    S[:, :] = 0.0
    j = 0                                         # np.interp walks the (delta, time) grid in this order
    for d in range(nd):
        for i in range(nr):
            r, j = _interp(rec[i] + off + deltas[d], t_rx, ratio, n, j)   # j: next guess, as in NumPy
            if np.isnan(r):
                continue                          # afg: outside the modelled curve counts as 0
            ti = (rec[i] - tt0) / dtt
            for s in range(ns):
                for h in range(nh):
                    fi = (f0 * scales[s] * harm[h] * r - ff0) / dff
                    v = np.float32(_sample(W, ti, fi))      # map_coordinates returns W's dtype
                    S[s, d] += min(max(v, clip_lo), clip_hi)
    S /= nr * nh


@nb.njit(cache=True, nogil=True)
def _point(Rt, Rpos, Rvel, A, B, obs, t_rec, f0, W, tt0, dtt, ff0, dff, half_w, step, deltas, scales, harm, c,
           S, tcpa, dcpa):
    """Per-event score matrices S[k] for one spot (event 1 anchors the clock, the rest are locked to it)."""
    nev = A.size
    nmax = int(np.max(B - A))
    t_rx, ratio, rng = np.empty(nmax), np.empty(nmax), np.empty(nmax)
    off0 = 0.0
    for k in range(nev):
        n = B[k] - A[k]
        tcpa[k], dcpa[k] = _curve(Rt, Rpos, Rvel, A[k], B[k], obs[0], obs[1], obs[2], c, t_rx, ratio, rng)
        if k == 0:
            off0 = tcpa[0] - t_rec[0]
            rc = t_rec[0]
        else:
            rc = tcpa[k] - off0
        _event(W, tt0, dtt, ff0, dff, t_rx, ratio, n, off0, rc, f0[k], half_w, step, deltas, scales, harm,
               0.0, 30.0, S[k])
    return off0


@nb.njit(cache=True, parallel=True)
def _spots(Rt, Rpos, Rvel, A, B, obs, t_rec, f0, W, tt0, dtt, ff0, dff, half_w, step, deltas, scales, harm, c,
           clk_start, clk_tol, out):
    """Total joint score of every spot (rows of A/B/obs); -inf where a track is too short (score_point None).
    clk_start/clk_tol (per spot, NaN: no clock): score_point's cfg["clock"], a shift whose start off0 + delta lies
    more than clk_tol from clk_start is not allowed; -inf when no shift is (score_point None, "clock")."""
    nev, nd, ns = A.shape[1], deltas.size, scales.size
    for s in nb.prange(A.shape[0]):
        if np.min(B[s] - A[s]) < 5:
            out[s] = -np.inf
            continue
        S = np.empty((nev, ns, nd))
        tcpa, dcpa = np.empty(nev), np.empty(nev)
        off0 = _point(Rt, Rpos, Rvel, A[s], B[s], obs[s], t_rec, f0, W, tt0, dtt, ff0, dff, half_w, step, deltas,
                      scales, harm, c, S, tcpa, dcpa)
        clocked = not np.isnan(clk_start[s])
        best = -np.inf
        for d in range(nd):                      # lock_mode "joint": the shift that maximises the event sum
            if clocked and abs(off0 + deltas[d] - clk_start[s]) > clk_tol[s]:
                continue                         # afg: np.where(bad, -inf, best_s) before the sum
            tot = 0.0
            for k in range(nev):
                m = -np.inf
                for i in range(ns):
                    m = max(m, S[k, i, d])
                tot += m
            best = max(best, tot)
        out[s] = best


def _arrays(model, spec):
    """Contiguous views the kernels read (cached on the model)."""
    R = model.R
    if getattr(model, "_fast", None) is None:
        W = spec["W"]
        model._fast = (np.ascontiguousarray(R.t, np.float64), np.ascontiguousarray(R.ecef, np.float64),
                       np.ascontiguousarray(R.vel, np.float64), id(W),
                       (W if W.flags.c_contiguous else np.ascontiguousarray(W), float(spec["t"][0]),
                        float(spec["t"][1] - spec["t"][0]), float(spec["f"][0]), float(spec["f"][1] - spec["f"][0])))
    Rt, Rpos, Rvel, wid, sp = model._fast
    if wid != id(spec["W"]):
        model._fast = None
        return _arrays(model, spec)
    return Rt, Rpos, Rvel, sp


def _slices(R, fids, t_cpas, half_s):
    """CurveModel.curve's track window around each pass: (a, b) per event."""
    ab = [R.flight_slice(int(f), float(t) - half_s - 40, float(t) + half_s + 40) for f, t in zip(fids, t_cpas)]
    return np.array([x[0] for x in ab], np.int64), np.array([x[1] for x in ab], np.int64)


def score_point(model, spec, events, obs, fids, t_cpas, cfg, traces=None, why=None):
    """afg.scoring.score_point, compiled. Trace scoring and wind fall back to afg's own code."""
    if (traces is not None and any(t is not None for t in traces)) or model.wind is not None:
        return _afg_score_point(model, spec, events, obs, fids, t_cpas, cfg, traces, why)
    Rt, Rpos, Rvel, (W, tt0, dtt, ff0, dff) = _arrays(model, spec)
    A, B = _slices(model.R, fids, t_cpas, cfg["half_w"] + 20)
    if np.any(B - A < 5):
        if why is not None:
            why["no_track"] = why.get("no_track", 0) + 1
        return None
    deltas, scales = cfg["deltas"], cfg["scales"]
    nev = len(fids)
    S = np.empty((nev, scales.size, deltas.size))
    tcpa, dcpa = np.empty(nev), np.empty(nev)
    off0 = _point(Rt, Rpos, Rvel, A, B, np.asarray(obs, np.float64),
                  np.array([e["t_rec"] for e in events[:nev]], np.float64),
                  np.array([e["f0"] for e in events[:nev]], np.float64), W, tt0, dtt, ff0, dff,
                  float(cfg["half_w"]), float(cfg["step"]), deltas, scales, np.asarray(cfg["harmonics"], np.float64),
                  float(model.c), S, tcpa, dcpa)
    per = list(S)
    best_s = [s.max(axis=0) for s in per]       # from here on: afg's own code
    if cfg.get("clock") is not None:
        rs, tol = cfg["clock"]
        bad = np.abs(off0 + deltas - rs) > tol
        if bad.all():
            if why is not None:
                why["clock"] = why.get("clock", 0) + 1
            return None
        best_s = [np.where(bad, -np.inf, b) for b in best_s]
    if cfg.get("lock_mode", "joint") == "e1":
        di = int(np.argmax(best_s[0]))
    else:
        di = int(np.argmax(np.sum(best_s, axis=0)))
    ev_scores = [float(b[di]) for b in best_s]
    sc = [float(scales[int(np.argmax(s[:, di]))]) for s in per]
    return {"total": float(np.sum(ev_scores)), "events": ev_scores, "delta": float(deltas[di]), "scales": sc,
            "rec_start_utc": float(off0 + deltas[di]), "d_cpa": [float(x) for x in dcpa],
            "t_cpa_rx": [float(x) for x in tcpa]}


_afg_score_point = _afg.score_point


def score_spots(model, spec, events, obs, fids, t_cpas, cfg, clocks=None):
    """Joint total of many spots at once. obs (n, 3) ECEF; fids, t_cpas (n, n_events). -inf = no track, or no time
    shift inside the spot's clock. Brightness scoring with lock_mode 'joint' only (step 4's and mode K's coarse
    pass). clocks (v3.2, modes C and K): None, or (n, 2) rows (rec_start, tol), one per spot, NaN for a spot without
    one: score_point's cfg["clock"] per spot (cfg itself must hold none, so one cfg serves every window)."""
    assert cfg.get("clock") is None and cfg.get("lock_mode", "joint") == "joint" and model.wind is None
    if clocks is None:
        clocks = np.full((len(fids), 2), np.nan)
    clocks = np.asarray(clocks, np.float64).reshape(len(fids), 2)
    Rt, Rpos, Rvel, (W, tt0, dtt, ff0, dff) = _arrays(model, spec)
    fids, t_cpas = np.asarray(fids), np.asarray(t_cpas, np.float64)
    nev = fids.shape[1]
    A, B = np.zeros(fids.shape, np.int64), np.zeros(fids.shape, np.int64)
    key = {}
    for i in range(len(fids)):                  # spots of one pair share their windows: look each up once
        for k in range(nev):
            kk = (int(fids[i, k]), float(t_cpas[i, k]))
            if kk not in key:
                key[kk] = model.R.flight_slice(kk[0], kk[1] - cfg["half_w"] - 60, kk[1] + cfg["half_w"] + 60)
            A[i, k], B[i, k] = key[kk]
    out = np.empty(len(fids))
    _spots(Rt, Rpos, Rvel, A, B, np.ascontiguousarray(obs, np.float64),
           np.array([e["t_rec"] for e in events[:nev]], np.float64),
           np.array([e["f0"] for e in events[:nev]], np.float64), W, tt0, dtt, ff0, dff,
           float(cfg["half_w"]), float(cfg["step"]), cfg["deltas"], cfg["scales"],
           np.asarray(cfg["harmonics"], np.float64), float(model.c), np.ascontiguousarray(clocks[:, 0]),
           np.ascontiguousarray(clocks[:, 1]), out)
    return out
