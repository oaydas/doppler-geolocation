"""Step 2: which pairs of real flights could have made fly-overs 1 and 2?

Start from the planes, not from a grid of microphone spots. At closest approach a plane is
abeam the microphone, so the microphone lies on the ground line through the plane perpendicular
to its heading. For every propeller-plane sample whose speed fits fly-over 1, and every one that
fits fly-over 2 and would be heard the measured gap later, the two perpendicular lines cross at
the one spot that hears both planes at closest approach. Keep it if the distances there give
each curve's steepness k = v^2 / d (the well-measured number) within afg's windows.

v2: tracks within MIN_CROSS_DEG of parallel have no crossing point; for them the microphone lies on a strip
along the (nearly common) abeam line, bounded by both curves' steepness and distance windows. The strip's
middle and half-length are kept, and step 4 lays its spots along the whole strip. (v1 dropped these pairs,
which lost the true pair of blind test 1: its tracks were 6 degrees from parallel.)

Output: $WALK_DATA/us/<name>/pairs.npz, one row per flight pair (its best crossing point or strip).
v3.2 PR-2 (diagnostics only; pairs.npz and the printed lines are unchanged): $WALK_DATA/us/<name>/pairs_diag.json
counts the piece pairs with valid crossings outside the part of the map step 4 scores around the one kept (its
+-NODE_HALF x NODE_STEP = 1.6 km square grid; for a strip, its band +-(half-length + NODE_STEP) along and
+-2 NODE_STEP across): another meeting of the same two planes (a circuit flown twice) that step 4 never scores.

v3.1.1 (PLAN_v3.2 4c): a plane's height is its height above the ground under it (common.Terrain, in step 3's datum),
not above sea level (v3.1: h + 30), which at a site above about 1 km wrongly rejected or misplaced passes. The
terrain is sampled only for samples that pass pick()'s other tests (prefilter) and could clear its 30 m floor; at
sea-level ground it gives v3.1's number exactly (heights_above_ground).

v3.2 mode C (PLAN_v3.2 §1.3, only with an inputs.json: common.WINDOWS): v3.1's clock filter (the config "clock",
one window, unchanged) is applied over the union of the given start's and its alternatives' windows
(modes.heard_in_windows, modes.pair_window: v3.1's test per window, OR'ed; a pair must fit one window with both
planes). pairs.npz then also holds "win", the index (into common.WINDOWS) of the window the pair's kept spot fits,
so step 4 scores it on that window's clock. Mode A has no windows, no "win", and runs as before.
"""
import os
import time

import numpy as np

from common import (
    ALIGN_TOL,
    CLOCK,
    CLOCK_SLACK,
    GAP_TOL,
    GEOID_N,
    MIN_CROSS_DEG,
    NODE_HALF,
    NODE_STEP,
    PAIR_CLASSES,
    R_MAX,
    RUN,
    WINDOWS,
    WORK,
    C,
    Terrain,
    day_samples,
    ecef_day,
    events,
    load_cache,
    write_json,
)

from flyloc import geo

import fastpairs
import limit
from diagnostics import CrossingCells, clean, far_crossings, guarded
from modes import heard_in_windows, not_in_k, pair_window

ANOTHER_S = 120.0                    # s, v3.2 PR-2 diagnostics only: far crossings this far apart in time are
                                     # another meeting of the two planes (see write_pairs_diag)


def prefilter(S, e):
    """pick()'s tests that need no height (v3.1.1, PLAN_v3.2 4c: split out so the terrain is sampled only where they
    pass): ground speed in fly-over e's window, the nominal slant distance gs^2 / k_mid within 0.8 x d_min .. 1.2 x
    d_max, and, with a given clock (v3.1), heard at a known UTC moment (any slant in the window). Returns (mask,
    d_nom)."""
    m = (S["gs"] >= e["v_min"]) & (S["gs"] <= e["v_max"])
    k_mid = 0.5 * (e["k_min"] + e["k_max"])
    d_nom = S["gs"] ** 2 / k_mid
    m &= (d_nom > e["d_min"] * 0.8) & (d_nom < e["d_max"] * 1.2)
    if CLOCK:
        t_heard = CLOCK["rec_start_utc"] + e["t_rec"]
        pad = CLOCK["tol_s"] + e.get("t_tol", 5.0) + CLOCK_SLACK
        m &= (S["t"] >= t_heard - pad - e["d_max"] / C) & (S["t"] <= t_heard + pad - e["d_min"] / C)
    elif WINDOWS:                                # v3.2 mode C: the same test over the union of its clock windows
        m &= heard_in_windows(S["t"], e, WINDOWS)
    return m, d_nom


def pick(S, e, hagl, pre):
    """The samples that could be fly-over e: prefilter's (pre = its result), more than 30 m above the ground and less
    than d_max (no slant in the window from higher up). Returns their indices and when each would be heard. The 30 m
    is v1-v3.1's number (choice), where it was 30 m above sea level (h + 30 > 30); it now means 30 m above the
    ground, so a plane on the ground or taxiing is not a fly-over. (v1-v3.1 made the same tests, in another order,
    inside main().)"""
    m, d_nom = pre
    idx = np.flatnonzero(m & (hagl > 30) & (hagl < e["d_max"]))
    return idx, S["t"][idx] + d_nom[idx] / C


def needs_terrain(S, *pres):
    """v3.1.1 (PLAN_v3.2 4c): the samples whose height above the ground pick() can use: in some fly-over's prefilter
    (pres: prefilter's results) and able to clear pick()'s 30 m floor. Terrain is never below sea level (0 m), so
    hagl = h - (elevation + GEOID_N) <= h - GEOID_N, also in floating point (both steps are monotone); a sample with
    h - GEOID_N <= 30 (v3.1's own hagl > 30 test) fails the floor whatever the ground under it, and is not looked up.
    The picks are the same as with every prefiltered sample looked up."""
    m = np.zeros(S["h"].shape, bool)
    for p in pres:
        m |= p[0]
    return m & (S["h"] - GEOID_N > 30)


def heights_above_ground(S, need, ter=None):
    """v3.1.1 (PLAN_v3.2 4c): each sample's height above the ground under it, for the samples in `need` (NaN for the
    rest, which no test reads). The datum is step 3's: S["h"] is ellipsoidal (common.heights), the terrain is above
    sea level, and sea level (the geoid) lies GEOID_N = -30 m above the ellipsoid, so the ground under the plane is
    at ellipsoidal height elevation + GEOID_N = elevation - 30 (step 3's microphone is that + 2 m) and
        hagl = h - (elevation + GEOID_N) = h + 30 - elevation.
    At sea-level ground (elevation 0, which Terrain also gives over water) this is v3.1's h + 30, bit for bit
    (h - (-30.0) is h + 30.0 in floating point). Tiles are downloaded in parallel into the shared cache and read one
    at a time, not kept (Terrain keep=False). Returns (hagl, number of samples, number of tiles, seconds)."""
    t0 = time.time()
    hagl = np.full(S["h"].shape, np.nan)
    i = np.flatnonzero(need)
    n_tiles = 0
    if i.size:
        ter = ter or Terrain()
        lat, lon = S["lat"][i], S["lon"][i]
        n_tiles = ter.prefetch(lat, lon, keep=False)
        hagl[i] = S["h"][i] - (ter.sample(lat, lon, keep=False) + GEOID_N)
    return hagl, i.size, n_tiles, time.time() - t0


def abeam_spots(S, X, hagl, a, b, e1, e2, gap):
    """Where a microphone hears plane A's sample a at closest approach for fly-over e1 and plane B's sample b for e2,
    gap s later (v3.2 PR-3: moved out of main() unchanged, so it can be tested). S: common.resample's samples, X
    their ground points (ECEF), hagl their heights above the ground (v3.1.1; v3.1: above sea level); a, b: index
    arrays of sample pairs. Both abeam lines, A's perpendicular to its heading through it and B's through it, must
    hold the microphone (taken at the height of the ground under each plane):
      (1) tracks that cross at MIN_CROSS_DEG or more: the one spot on both lines;
      (2) near-parallel tracks: a strip along A's line, bounded by both curves' steepness and distance windows
          (each of the four sides of A and B), with B within ALIGN_TOL of abeam on it.
    Returns None when no pair gives a spot, else (a, b, na_, xm, half, ok, dA, dB, dgap) for every spot found
    (a pair may give several): its pair's samples, A's unit abeam vector (east, north), the microphone east/north
    of A, the strip half-length (0 for a crossing), whether the spot is inside both fly-overs' reach, steepness,
    distance and gap windows, both slant distances and the heard gap's miss."""
    e_, n_, _ = geo.enu_basis(S["lat"][a], S["lon"][a])
    dXb = X[b] - X[a]
    gb = np.column_stack([np.einsum("ij,ij->i", dXb, e_), np.einsum("ij,ij->i", dXb, n_)])
    ua = np.column_stack([np.sin(S["trk"][a]), np.cos(S["trk"][a])])
    ub = np.column_stack([np.sin(S["trk"][b]), np.cos(S["trk"][b])])
    na = np.column_stack([-ua[:, 1], ua[:, 0]])
    cross = np.abs(ua[:, 0] * ub[:, 1] - ua[:, 1] * ub[:, 0]) > np.sin(np.radians(MIN_CROSS_DEG))
    ga, gp, nab = np.einsum("ij,ij->i", gb, ub), np.einsum("ij,ij->i", gb, na), np.einsum("ij,ij->i", na, ub)
    found = []                                   # (index into a/b, s along na, strip half-length)
    # (1) tracks that cross: the one spot where both planes are abeam
    with np.errstate(divide="ignore", invalid="ignore"):
        sc = ga / nab
    found.append((np.flatnonzero(cross), sc[cross], np.zeros(cross.sum())))
    # (2) near-parallel tracks (v2): the abeam lines nearly coincide, so the spot is a strip along them,
    # bounded by each curve's steepness and distance windows (|s| for A, |s - gp| for B)
    par = np.flatnonzero(~cross)
    if par.size:
        def r_range(e, gs, h):
            dlo = np.maximum(gs ** 2 / e["k_max"], e["d_min"])
            dhi = np.minimum(gs ** 2 / e["k_min"], e["d_max"])
            lo = np.sqrt(np.maximum(dlo ** 2 - h ** 2, 0.0))
            hi = np.where(dhi > h, np.sqrt(np.maximum(dhi ** 2 - h ** 2, 0.0)), -1.0)
            return lo, np.minimum(hi, R_MAX)
        alo, ahi = r_range(e1, S["gs"][a[par]], hagl[a[par]])
        blo, bhi = r_range(e2, S["gs"][b[par]], hagl[b[par]])
        g = gp[par]
        for sa in (1.0, -1.0):
            for sb in (1.0, -1.0):
                A0, A1 = (alo, ahi) if sa > 0 else (-ahi, -alo)
                B0, B1 = (g + blo, g + bhi) if sb > 0 else (g - bhi, g - blo)
                lo, hi = np.maximum(A0, B0), np.minimum(A1, B1)
                m = (ahi >= alo) & (bhi >= blo) & (hi >= lo)
                found.append((par[m], 0.5 * (lo[m] + hi[m]), 0.5 * (hi[m] - lo[m])))
    idx = np.concatenate([f[0] for f in found])
    sv = np.concatenate([f[1] for f in found])
    half = np.concatenate([f[2] for f in found])
    if idx.size == 0:
        return None
    a, b, na_, gb_ = a[idx], b[idx], na[idx], gb[idx]
    xm = sv[:, None] * na_                                    # microphone, east/north of plane A
    rA, rB = np.abs(sv), np.hypot(*(xm - gb_).T)
    ok = (rA < R_MAX) & (rB < R_MAX)
    ok &= np.abs(sv * nab[idx] - ga[idx]) <= np.where(half > 0, ALIGN_TOL, np.inf)   # B abeam on the strip
    dA, dB = np.hypot(rA, hagl[a]), np.hypot(rB, hagl[b])
    kA, kB = S["gs"][a] ** 2 / dA, S["gs"][b] ** 2 / dB
    ok &= (kA >= e1["k_min"]) & (kA <= e1["k_max"]) & (dA >= e1["d_min"]) & (dA <= e1["d_max"])
    ok &= (kB >= e2["k_min"]) & (kB <= e2["k_max"]) & (dB >= e2["d_min"]) & (dB <= e2["d_max"])
    dgap = (S["t"][b] + dB / C) - (S["t"][a] + dA / C) - gap
    ok &= np.abs(dgap) < GAP_TOL + 2 * half / C               # a strip spans a range of heard times
    return a, b, na_, xm, half, ok, dA, dB, dgap


class GroundPoints:
    """The point on the ground under each sample (ECEF, m), worked out when it is asked for."""

    def __init__(self, S):
        self.lat, self.lon = S["lat"], S["lon"]

    def __getitem__(self, i):
        lat = self.lat[i]
        return ecef_day(lat, self.lon[i], np.zeros_like(lat))


def neighbours(S, X, hagl, ia, ib, ta, tb, e1, e2, gap):
    """The pairs of samples close enough in place and heard time to be the two fly-overs (fastpairs.py): the
    compiled search, or the KD-tree with STEP2_MODE=reference or without numba. Both lead to the same pairs.npz.
    ta, tb: when samples ia and ib would be heard, plane A's moved by the gap."""
    tscale = 2 * R_MAX / (GAP_TOL + (e1["d_max"] + e2["d_max"]) / C)
    radius = np.hypot(2 * R_MAX, 2 * R_MAX)
    lim = {"R_MAX": R_MAX, "ALIGN_TOL": ALIGN_TOL, "GAP_TOL": GAP_TOL, "MIN_CROSS_DEG": MIN_CROSS_DEG, "C": C}

    def points(a, b):
        return np.column_stack([X[ia[a]], ta[a] * tscale]), np.column_stack([X[ib[b]], tb[b] * tscale])

    def sides(a, b):
        return [dict({k: S[k][i] for k in ("lat", "lon", "gs", "t", "trk")}, X=X[i], h=hagl[i]) for i in (ia[a], ib[b])]

    if fastpairs.mode_of() == "reference":
        return fastpairs.KdNear(*points(slice(None), slice(None)), radius)
    return fastpairs.ByHour(ta, tb, radius / tscale, lambda a, b: fastpairs.Near(
        *points(a, b), radius, lambda: sides(a, b), e1, e2, gap, lim, int(os.environ.get("STEP4_WORKERS", "4") or 4)))


def main():
    not_in_k(RUN, "step2_pairs.py")                 # v3.2: mode K runs kt_seed.py instead
    (e1, e2), _, _ = events()
    gap = e2["t_rec"] - e1["t_rec"]
    for e in (e1, e2):
        print(f"{e['name']}: heard closest at {e['t_rec']:.1f} s, speed {e['v_min']:.0f}-{e['v_max']:.0f} m/s, "
              f"k {e['k_min']:.2f}-{e['k_max']:.2f}, slant {e['d_min']:.0f}-{e['d_max']:.0f} m")
    print(f"gap {gap:.1f} s (+-{GAP_TOL:.0f})")
    if CLOCK:
        given = CLOCK.get("given", CLOCK["rec_start_utc"])
        print(f"clock given: recording t = 0 at UTC {given} +- {CLOCK['tol_s']:g} s")
    elif WINDOWS:
        print(f"mode C: {len(WINDOWS)} clock window(s), the union searched; tolerances "
              f"{', '.join(f'{tol:g}' for _, tol in WINDOWS)} s")
    t0 = time.time()
    z, cls = load_cache()
    S = day_samples(z, cls, PAIR_CLASSES)
    del z
    print(f"{len(S['src'])} propeller/unknown flight pieces over the US, {len(S['t'])} samples at 4 s "
          f"({time.time() - t0:.0f} s)")
    S = dict(S)
    hagl = S.pop("hagl", None)
    if hagl is None:                                 # not from the day's files: v3.1.1 (4c), above ground
        hagl, n_ter, n_tiles, dt = heights_above_ground(S, needs_terrain(S, prefilter(S, e1), prefilter(S, e2)))
        print(f"terrain under {n_ter} samples ({n_tiles} tiles, {dt:.0f} s)")
    ia, ha = pick(S, e1, hagl, prefilter(S, e1))
    ib, hb = pick(S, e2, hagl, prefilter(S, e2))
    used = np.zeros(hagl.size, np.int8)              # v3.3: only these samples are looked at again. The rest of the
    used[ia] |= 1                                    # day (over 1.5 GB) is let go here, a column at a time
    used[ib] |= 2
    keep = np.flatnonzero(used)
    used = used[keep]
    for k in set(S) - {"src"}:
        S[k] = S[k][keep]
    hagl, ia, ib = hagl[keep], np.flatnonzero(used & 1), np.flatnonzero(used & 2)
    del keep, used
    X = GroundPoints(S)
    n_a, n_b = (np.count_nonzero(np.bincount(S["fid"][i])) for i in (ia, ib))
    print(f"fast enough: {len(ia)} samples ({n_a} pieces) for E1, {len(ib)} ({n_b}) for E2")
    t0 = time.time()
    near = neighbours(S, X, hagl, ia, ib, ha + gap, hb, e1, e2, gap)
    n_near = near.count(limit.most("pairs"))         # what the run limit is set on, known before the slow part
    print(f"{n_near} nearby sample pairs to check (counted in {time.time() - t0:.1f} s)")
    if not limit.fits("pairs", n_near):              # v3.3: this search would take the run past its limit
        return
    best, t0 = {}, time.time()
    bwin = {}                                        # v3.2 mode C: the window of each pair's kept spot
    cells = guarded("pairs_diag", CrossingCells)     # v3.2 PR-2 diagnostics: the valid crossings, binned per pair
    for a_loc, b_loc in near.chunks(20000):
        a, b = ia[a_loc], ib[b_loc]
        spots = abeam_spots(S, X, hagl, a, b, e1, e2, gap)
        if spots is None:
            continue
        a, b, na_, xm, half, ok, dA, dB, dgap = spots
        pwin = None
        if CLOCK:                                                 # v3.1: the pair's implied clock = the given one
            for pl, d_, e in ((a, dA, e1), (b, dB, e2)):
                off = S["t"][pl] + d_ / C - e["t_rec"] - CLOCK["rec_start_utc"]
                ok &= np.abs(off) <= CLOCK["tol_s"] + e.get("t_tol", 5.0) + CLOCK_SLACK + 2 * half / C
        elif WINDOWS:                                             # v3.2 mode C: one of the windows' clocks
            pwin = pair_window(S["t"][a], dA, e1, S["t"][b], dB, e2, half, WINDOWS)
            ok &= pwin >= 0
        if not ok.any():
            continue
        mlat, mlon = geo.offset(S["lat"][a][ok], S["lon"][a][ok], xm[ok, 0], xm[ok, 1])
        cost = (dgap[ok] / GAP_TOL) ** 2
        wk = None if pwin is None else pwin[ok]
        # the kept spots' columns, selected once per chunk: the loop below used to re-select each whole column
        # (S["t"][a][ok][j], ...) for every improvement, which made step 2 grow with spots x kept pairs (same values)
        fa_k, fb_k, ta_k, tb_k = S["fid"][a][ok], S["fid"][b][ok], S["t"][a][ok], S["t"][b][ok]
        dA_k, dB_k, dgap_k, half_k, na_k = dA[ok], dB[ok], dgap[ok], half[ok], na_[ok]
        if cells is not None and guarded("pairs_diag", cells.add, fa_k, fb_k, mlat, mlon, ta_k) is None:
            cells = None                                 # a diagnostics error: no pairs_diag.json, the rest as v3.1
        for j, (fa, fb) in enumerate(zip(fa_k, fb_k)):
            key = (int(fa), int(fb))
            if key not in best or cost[j] < best[key][0]:
                best[key] = (cost[j], mlat[j], mlon[j], ta_k[j], tb_k[j], dA_k[j], dB_k[j], dgap_k[j], half_k[j],
                             na_k[j, 0], na_k[j, 1])
                if wk is not None:
                    bwin[key] = int(wk[j])
    print(f"{n_near} nearby sample pairs checked, {len(best)} flight pairs survive ({time.time() - t0:.0f} s)")
    keys = np.array(list(best.keys()), np.int64).reshape(-1, 2)
    v = np.array(list(best.values())).reshape(-1, 11)
    print(f"  of which {int((v[:, 8] > 0).sum())} near-parallel pairs searched as strips")
    np.savez(WORK / "pairs.npz", row_a=S["src"][keys[:, 0]], row_b=S["src"][keys[:, 1]], cost=v[:, 0], lat=v[:, 1],
             lon=v[:, 2], t_a=v[:, 3], t_b=v[:, 4], d_a=v[:, 5], d_b=v[:, 6], dgap=v[:, 7], strip=v[:, 8],
             strip_e=v[:, 9], strip_n=v[:, 10],
             **({"win": np.array([bwin[k] for k in best], np.int64)} if WINDOWS and not CLOCK else {}))
    print(f"wrote {WORK / 'pairs.npz'}")
    if cells is not None:
        guarded("pairs_diag", write_pairs_diag, keys, v, cells)


def write_pairs_diag(keys, v, cells, path=None):
    """v3.2 PR-2: pairs_diag.json. keys, v: the kept pairs and their rows as saved in pairs.npz (v[:, 1:3] the spot,
    v[:, 3] plane A's sample time, v[:, 8] the strip half-length, v[:, 9:11] its unit vector east and north);
    cells: the valid crossings (diagnostics.CrossingCells, whose cells put a crossing within about 150 m of where
    it is). A pair is listed by its row in pairs.npz. "another_meeting": outside crossings at least ANOTHER_S apart
    in time from the kept one (choice: a GA circuit takes several minutes, while one meeting's crossings span the
    gap window, +-GAP_TOL plus the slant-time spread)."""
    far_m = NODE_HALF * NODE_STEP
    strip = v[:, 8] > 0
    fa, fb, lat, lon, n, tlo, thi = cells.arrays()
    # step 4's reach (step4_score.py): a square +-far_m for a crossing pair; for a strip, +-(half + NODE_STEP) along
    # it and +-2 NODE_STEP across
    reach = np.where(strip, v[:, 8] + NODE_STEP, far_m)
    across = np.where(strip, 2 * NODE_STEP, far_m)
    ue, un = np.where(strip, v[:, 9], 1.0), np.where(strip, v[:, 10], 0.0)
    count, far, multi, far_dt = far_crossings(fa, fb, lat, lon, keys, v[:, 1], v[:, 2], reach, tlo, v[:, 3], n, thi,
                                              ue, un, across)
    other = multi & (far_dt >= ANOTHER_S)
    order = np.argsort(-far[multi], kind="stable")[:500]       # choice: the 500 farthest, enough to look through
    write_json(path or WORK / "pairs_diag.json", clean({
        "pairs": len(keys), "valid_crossings": int(n.sum()), "incomplete": cells.incomplete, "far_m": far_m,
        "reach": "crossing pairs: +-far_m east and north of the kept spot (step 4's grid); strips: +-(half-length "
                 "+ NODE_STEP) along the strip and +-2 NODE_STEP across",
        "pairs_with_several_crossings": int((count > 1).sum()),
        "pairs_with_a_crossing_beyond_reach": int(multi.sum()),
        "of_which_crossing_pairs": int((multi & ~strip).sum()), "of_which_strips": int((multi & strip).sum()),
        "another_meeting_s": ANOTHER_S, "of_which_another_meeting": int(other.sum()),
        "farthest_km_quantiles": {f"p{p}": float(np.percentile(far[multi], p)) / 1000 for p in (50, 90, 100)}
        if multi.any() else None,
        "columns": ["pair", "crossings", "farthest_km", "farthest_dt_s", "strip"],
        "largest": [[int(k), int(count[k]), float(far[k]) / 1000, float(far_dt[k]), bool(strip[k])]
                    for k in np.flatnonzero(multi)[order]]}), indent=1)


if __name__ == "__main__":
    main()
