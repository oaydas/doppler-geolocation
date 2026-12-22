"""Search for observer points consistent with a Doppler-measured event pair.

Stage A (coarse, whole box, geometry only):
  For every observer cell and every flight, find the flight's closest approach (3-D slant distance,
  speed, heard time). Keep flight A whose CPA speed/distance match event A and flight B that matches
  event B, with heard(B) - heard(A) = gap (+- tol). Reject pairs where an audible plane (slant distance
  <= audible) is heard in the gap between them, excluding A and B themselves.

Stage B (fine, survivors only):
  Re-evaluate each pair on a sub-grid, model the Doppler curve each observer would hear from each real
  track (emission-time radial velocity), and score it against the spectrogram. The score is the
  brightness along the modeled curve weighted by the recording's own ridge strength at each instant, so
  a model only earns credit where the recording has a tone and in proportion to how much of that tone it
  explains. Each event's placement (a few seconds, the uncertainty of its measured th) and fundamental
  are swept; the pair's timing is held by the stage-A gap tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from flyloc import audio, doppler, geo
from flyloc.dem import DEM

C = doppler.sound_speed()
CURVE_HALF = 100.0          # seconds of curve either side of closest approach (a 2 km pass at 80 m/s
                            # takes ~90 s to swing between its asymptotes)
CURVE_STEP = 0.25           # matches the spectrogram hop


@dataclass
class Event:
    """One measured fly-past. th = recording time of the closest-approach sound (s)."""
    name: str
    th: float
    f0: float
    v: tuple                # (lo, hi) speed at closest approach, m/s
    d: tuple                # (lo, hi) slant distance at closest approach, m

    @classmethod
    def from_dict(cls, name, d):
        return cls(name, float(d["th"]), float(d["f0"]),
                   (float(d["v"][0]), float(d["v"][1])), (float(d["d"][0]), float(d["d"][1])))


def _in(x, lohi):
    return (x >= lohi[0]) & (x <= lohi[1])


# ---------------------------------------------------------------- stage A

def cpa_table(flights, obs, radius):
    """Entries (cell, flight index, heard time, slant distance, speed) for every observer cell within
    `radius` of each flight's track. Uses the nearest 1 s track sample as the closest approach."""
    cells, fids, heard, dist, speed = [], [], [], [], []
    for k, fl in enumerate(flights):
        tr = fl.track
        tree = cKDTree(tr.P)
        d, idx = tree.query(obs, k=1, distance_upper_bound=radius)
        ok = np.isfinite(d)
        if not ok.any():
            continue
        i = idx[ok]
        cells.append(np.nonzero(ok)[0].astype(np.int64))
        fids.append(np.full(len(i), k, np.int32))
        heard.append(tr.t[i] + d[ok] / C)
        dist.append(d[ok].astype(np.float32))
        speed.append(np.linalg.norm(tr.V[i], axis=1).astype(np.float32))
    if not cells:
        raise RuntimeError("no flight passes within the search radius of any cell")
    return (np.concatenate(cells), np.concatenate(fids), np.concatenate(heard),
            np.concatenate(dist), np.concatenate(speed))


def _pair_keys(cells, heard, h0):
    return cells.astype(np.float64) * 1e6 + (heard - h0)


def stage_a(tab, ev_a, ev_b, gap, gap_tol, audible, abs_a=None, abs_b=None, only_a=None, only_b=None):
    """Candidate (cell, flight A, flight B, heard A, heard B) tuples.
    abs_a / abs_b: optional (lo, hi) absolute heard-time windows when the recording's clock is known.
    only_a / only_b: optional flight-index collections to which that event is anchored."""
    cells, fids, heard, dist, speed = tab
    h0 = float(heard.min()) - 1.0
    key = _pair_keys(cells, heard, h0)

    ma = _in(speed, ev_a.v) & _in(dist, ev_a.d)
    mb = _in(speed, ev_b.v) & _in(dist, ev_b.d)
    if abs_a is not None:
        ma &= _in(heard, abs_a)
    if abs_b is not None:
        mb &= _in(heard, abs_b)
    if only_a is not None:
        ma &= np.isin(fids, np.asarray(list(only_a)))
    if only_b is not None:
        mb &= np.isin(fids, np.asarray(list(only_b)))
    ia = np.nonzero(ma)[0]
    ib = np.nonzero(mb)[0]
    if len(ia) == 0 or len(ib) == 0:
        return np.zeros((0, 5))
    ib = ib[np.argsort(key[ib])]
    kb = key[ib]
    lo = np.searchsorted(kb, key[ia] + gap - gap_tol, side="left")
    hi = np.searchsorted(kb, key[ia] + gap + gap_tol, side="right")
    n = hi - lo
    if n.sum() == 0:
        return np.zeros((0, 5))
    ia_rep = np.repeat(ia, n)
    starts = np.repeat(lo, n)
    offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    ib_rep = ib[starts + offs]
    pairs = np.column_stack([cells[ia_rep], fids[ia_rep], fids[ib_rep],
                             heard[ia_rep], heard[ib_rep]]).astype(np.float64)
    pairs = pairs[fids[ia_rep] != fids[ib_rep]]

    # silence: no audible plane (other than A and B) heard between the two events at the same cell
    aud = np.nonzero(dist <= audible)[0]
    ka = key[aud]
    order = np.argsort(ka)
    ka, aud = ka[order], aud[order]
    keep = np.ones(len(pairs), bool)
    m_margin = 5.0
    p_lo = np.searchsorted(ka, _pair_keys(pairs[:, 0].astype(np.int64), pairs[:, 3], h0) + m_margin)
    p_hi = np.searchsorted(ka, _pair_keys(pairs[:, 0].astype(np.int64), pairs[:, 3], h0) + gap - m_margin)
    cnt = p_hi - p_lo
    for j in np.nonzero(cnt > 0)[0]:
        seg = aud[p_lo[j]:p_hi[j]]
        seg = seg[(cells[seg] == pairs[j, 0]) & (fids[seg] != pairs[j, 1]) & (fids[seg] != pairs[j, 2])]
        if len(seg):
            keep[j] = False
    return pairs[keep]


# ---------------------------------------------------------------- stage B

HARMONICS = ((1, 1.0), (2, 0.5), (3, 0.3))   # (multiple, weight); harmonics only ever add
Z_CLIP = (-2.0, 8.0)
SHIFT_MAX = 6.0                               # s: uncertainty of each event's measured th
SHIFTS_COARSE = np.arange(-SHIFT_MAX, SHIFT_MAX + 1e-9, 1.0)
SHIFTS_FINE = np.arange(-SHIFT_MAX, SHIFT_MAX + 1e-9, 0.5)
K_RANGE = (0.85, 1.18)                        # fundamental-frequency error: a ridge fit on real audio is
KS_COARSE = np.arange(K_RANGE[0], K_RANGE[1] + 1e-9, 0.03)   # easily 10-20 % off
K_FINE_STEP, K_FINE_HALF = 0.015, 3           # refinement: +-3 steps of 1.5 % around the coarse best
RIDGE_BAND = (0.6, 1.65)                      # x f0: where the fundamental can sit for v < 140 m/s
RIDGE_CAP = 6.0


def ridge_weights(spec, f0, band=RIDGE_BAND, cap=RIDGE_CAP):
    """Per-column weight: brightness of the strongest bin in the band the event's fundamental can occupy.
    Weighting the curve samples by this means a model earns credit only where the recording has a tone,
    in proportion to its strength: a curve crossing the real sweep for a few seconds, or lying on
    background, scores near zero; one lying along the sweep scores the sweep's mean brightness."""
    fi = (spec.f >= band[0] * f0) & (spec.f <= band[1] * f0)
    return np.clip(spec.z[fi].max(axis=0), 0.0, cap)


def event_weights(spec, ev):
    """Cached ridge weights for an event (keyed on the spectrogram object)."""
    cache = getattr(ev, "_rw", None)
    if cache is None or cache[0] is not spec:
        ev._rw = (spec, ridge_weights(spec, ev.f0))
    return ev._rw[1]


def curve_score(spec, tr, obs, h_ref, f0, lock, rw, shifts, ks):
    """Score of the curve a real track would produce at `obs`, for every (shift, f0 scale).

    Samples the normalised spectrogram along the fundamental and its harmonics; each instant is weighted
    by the recording's ridge strength there (`rw`, see ridge_weights). `lock` maps model time to
    recording time: recording t = model t - lock + shift."""
    offs = np.arange(-CURVE_HALF, CURVE_HALF + 1e-9, CURVE_STEP)
    Tg = h_ref + offs
    ratio = tr.ratio(Tg, obs, C)                                              # (n,)
    fin = np.isfinite(ratio)
    if not fin.any():
        return None
    n = len(offs)
    S, K = len(shifts), len(ks)
    a2 = (Tg - lock)[None, :] + shifts[:, None]                               # (S,n) recording times
    w_all = np.interp(a2, spec.t, rw, left=0.0, right=0.0)                   # (S,n) ridge weight, whole window
    w = w_all * fin[None, :]                                                  # (S,n) ... where the track exists
    wsum = w_all.sum(axis=1)                                                  # (S,) normalise by the WHOLE window:
    # a track that covers only a slice of the window gets credit only for that slice and fails the
    # coverage test below, instead of scoring on a lucky 30 s fragment.
    a = np.broadcast_to(a2[:, None, :], (S, K, n))
    acc = np.zeros((S, K, n))
    for m, wm in HARMONICS:
        f = np.broadcast_to(f0 * ks[None, :, None] * ratio[None, None, :] * m, (S, K, n))
        z = spec.sample(a, f)
        z = np.clip(np.nan_to_num(z, nan=0.0), *Z_CLIP)
        acc += wm * (z if m == 1 else np.maximum(z, 0.0))
    valid = np.isfinite(spec.sample(a, np.broadcast_to(f0 * ratio[None, None, :], (S, K, n))))
    with np.errstate(invalid="ignore", divide="ignore"):
        cover = (valid * w[:, None, :]).sum(axis=2) / wsum[:, None]
        score = (acc * w[:, None, :]).sum(axis=2) / wsum[:, None]
    ok = (cover >= 0.6) & (wsum[:, None] > 0)
    return np.where(ok, score, -np.inf)                                       # (S,K)


def _ks_around(k):
    return k + K_FINE_STEP * np.arange(-K_FINE_HALF, K_FINE_HALF + 1)


def _score_pair(spec, tr_a, tr_b, obs, h_a, h_b, ev_a, ev_b, fine=None):
    """Best combined score for one observer and one flight pair. Each event's placement (shift) and
    fundamental are swept independently; coarse grids by default, or fine grids around `fine` =
    (k_a, k_b) from a coarse pass. Returns (score, shift_a, shift_b, k_a, k_b, score_a, score_b)
    or None if a curve falls off the spectrogram."""
    if fine is None:
        shifts, ks_a, ks_b = SHIFTS_COARSE, KS_COARSE, KS_COARSE
    else:
        shifts, ks_a, ks_b = SHIFTS_FINE, _ks_around(fine[0]), _ks_around(fine[1])
    out = []
    for tr, h, ev, ks in ((tr_a, h_a, ev_a, ks_a), (tr_b, h_b, ev_b, ks_b)):
        z = curve_score(spec, tr, obs, h, ev.f0, h - ev.th, event_weights(spec, ev), shifts, ks)
        if z is None or not np.isfinite(z).any():
            return None
        s, k = np.unravel_index(int(np.argmax(z)), z.shape)
        out.append((float(z[s, k]), float(shifts[s]), float(ks[k])))
    (sa, sha, ka), (sb, shb, kb) = out
    return (sa + sb, sha, shb, ka, kb, sa, sb)


def _score_at(spec, flights, row, ev_a, ev_b, lat, lon, dem, geoid, fine=None):
    """Score a pair at observer points (lat, lon arrays); returns (best result tuple, index) or None."""
    fa, fb = int(row[1]), int(row[2])
    ta, tb = flights[fa].track, flights[fb].track
    obs = geo.ecef(lat, lon, dem(lat, lon) + geoid)
    best = None
    for j in range(len(obs)):
        o = obs[j]
        _, _, ha, _, ok_a = ta.cpa(o, np.array([row[3]]), C, half=120)
        _, _, hb, _, ok_b = tb.cpa(o, np.array([row[4]]), C, half=120)
        if not (ok_a[0] and ok_b[0]):
            continue
        r = _score_pair(spec, ta, tb, o, float(ha[0]), float(hb[0]), ev_a, ev_b, fine)
        if r is not None and (best is None or r[0] > best[0][0]):
            best = (r, j)
    return best


def stage_b(flights, spec, pairs, ev_a, ev_b, dem, geoid, coarse_step, fine_step, refine=300, log=print):
    """Pass 1 scores every pair at its coarse cell centre; pass 2 re-scores the best `refine` pairs on a
    fine sub-grid covering the cell. Returns result dicts, best first."""
    coarse = []
    for i, row in enumerate(pairs):
        b = _score_at(spec, flights, row, ev_a, ev_b, np.array([row[5]]), np.array([row[6]]), dem, geoid)
        if b is not None:
            coarse.append((b[0][0], i, b[0][3], b[0][4]))
        if (i + 1) % 500 == 0:
            log(f"  stage B pass 1: {i + 1}/{len(pairs)}")
    # Rank flight pairs by their best coarse score, then refine EVERY cell of each top pair: a close pass
    # scores badly at a cell centre a few hundred metres off, so the pair's best cell is not reliable.
    by_pair = {}
    cells_of = {}
    for s, i, ka, kb in coarse:
        k = (int(pairs[i][1]), int(pairs[i][2]))
        by_pair[k] = max(by_pair.get(k, -np.inf), s)
        cells_of.setdefault(k, []).append((i, ka, kb))
    top_pairs = sorted(by_pair, key=lambda k: -by_pair[k])[:refine]
    n_cells = sum(len(cells_of[k]) for k in top_pairs)
    log(f"  stage B pass 1 done: {len(coarse)} scorable entries, {len(by_pair)} pairs; "
        f"refining top {len(top_pairs)} pairs over {n_cells} cells")
    half = int(np.ceil(coarse_step / fine_step / 2))
    sub = np.arange(-half, half + 1) * fine_step
    de, dn = np.meshgrid(sub, sub)
    de, dn = de.ravel(), dn.ravel()
    results = []
    for i, ka0, kb0 in (c for k in top_pairs for c in cells_of[k]):
        row = pairs[i]
        lat, lon = geo.offset(row[5], row[6], de, dn)
        b = _score_at(spec, flights, row, ev_a, ev_b, lat, lon, dem, geoid, fine=(ka0, kb0))
        if b is None:
            continue
        (score, sha, shb, ka, kb, za, zb), j = b
        results.append({
            "lat": float(lat[j]), "lon": float(lon[j]),
            "flight_a": int(row[1]), "flight_b": int(row[2]),
            "score": score, "shift_s": sha, "shift_b_s": shb, "k_a": ka, "k_b": kb,
            "score_a": za, "score_b": zb,
            "heard_a": float(row[3]), "heard_b": float(row[4]),
        })
    results.sort(key=lambda r: -r["score"])
    best_by_pair = {}
    for r in results:                      # one entry per flight pair: its best-scoring point
        best_by_pair.setdefault((r["flight_a"], r["flight_b"]), r)
    return list(best_by_pair.values())


def plot_result(spec, flights, r, ev_a, ev_b, dem, out, geoid=-30.0):
    """Overlay the modeled curves (and harmonics) of one result on the spectrogram and save a PNG."""
    ta, tb = flights[r["flight_a"]].track, flights[r["flight_b"]].track
    o = geo.ecef(r["lat"], r["lon"], dem(r["lat"], r["lon"]) + geoid)
    _, _, ha, _, _ = ta.cpa(o, np.array([r["heard_a"]]), C, half=120)
    _, _, hb, _, _ = tb.cpa(o, np.array([r["heard_b"]]), C, half=120)
    ha, hb = float(ha[0]), float(hb[0])
    offs = np.arange(-CURVE_HALF, CURVE_HALF + 1e-9, CURVE_STEP)
    curves = []
    for tr, h, k, ev, sh, col in ((ta, ha, r["k_a"], ev_a, r["shift_s"], "cyan"),
                                  (tb, hb, r["k_b"], ev_b, r.get("shift_b_s", r["shift_s"]), "lime")):
        ratio = tr.ratio(h + offs, o, C)
        tt = (h + offs) - h + ev.th + sh
        for m, _ in HARMONICS:
            curves.append((tt, ev.f0 * k * ratio * m, f"{ev.name} h{m}", col, "-" if m == 1 else ":"))
    title = (f"{flights[r['flight_a']].label} -> {flights[r['flight_b']].label} at "
             f"{r['lat']:.4f},{r['lon']:.4f}  score {r['score']:.2f} (A {r['score_a']:.2f}, B {r['score_b']:.2f})")
    audio.plot(spec, out, overlays=curves, title=title)


# ---------------------------------------------------------------- driver

def run(flights, spec, ev_a, ev_b, box, *, gap, gap_tol=15.0, radius=8000.0, audible=3000.0,
        coarse_step=500.0, fine_step=100.0, geoid=-30.0, max_pairs=20000, refine=300, t0=None, t_tol=20.0,
        only_a=None, only_b=None, log=print):
    """Full search over `box` = (lat_min, lon_min, lat_max, lon_max).
    t0: optional UTC epoch of recording time 0; then each event must be heard within t_tol s of t0 + th.
    only_a / only_b: optional flight indices to anchor an event to (when one aircraft is already known)."""
    grid = geo.Grid(box, coarse_step)
    log(f"grid: {grid.nx} x {grid.ny} = {grid.size} cells at {coarse_step:.0f} m")
    dem = DEM(box)
    clat, clon = grid.center(np.arange(grid.size))
    obs = geo.ecef(clat, clon, dem(clat, clon) + geoid)
    tab = cpa_table(flights, obs, radius)
    log(f"stage A: {len(tab[0])} flight/cell entries from {len(flights)} flights")
    abs_a = abs_b = None
    if t0 is not None:
        abs_a = (t0 + ev_a.th - t_tol, t0 + ev_a.th + t_tol)
        abs_b = (t0 + ev_b.th - t_tol, t0 + ev_b.th + t_tol)
        log(f"clock constraint: A heard in [{abs_a[0]:.0f}, {abs_a[1]:.0f}], B in [{abs_b[0]:.0f}, {abs_b[1]:.0f}]")
    pairs = stage_a(tab, ev_a, ev_b, gap, gap_tol, audible, abs_a, abs_b, only_a, only_b)
    log(f"stage A: {len(pairs)} candidate pairs after gap and silence filters")
    if len(pairs) == 0:
        return []
    if len(pairs) > max_pairs:
        log(f"  keeping the {max_pairs} pairs whose gap is closest to nominal")
        resid = np.abs((pairs[:, 4] - pairs[:, 3]) - gap)
        pairs = pairs[np.argsort(resid)[:max_pairs]]
    cell_lat, cell_lon = clat[pairs[:, 0].astype(np.int64)], clon[pairs[:, 0].astype(np.int64)]
    rows = np.column_stack([pairs, cell_lat, cell_lon])
    return stage_b(flights, spec, rows, ev_a, ev_b, dem, geoid, coarse_step, fine_step, refine=refine, log=log)
