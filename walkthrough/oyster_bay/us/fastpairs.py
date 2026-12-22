"""Step 2's neighbour search, compiled (Numba): which sample pairs are close enough to look at, and which of those
cannot make the two fly-overs whatever the rounding.

step2_pairs.abeam_spots tests every nearby pair of samples in NumPy, one core, about 0.6 µs a pair: minutes per
search on a busy day. Almost every pair fails. Here the same tests run as plain loops on every core with every limit
widened by a hair (EPS_*), so a pair this drops is one abeam_spots would drop, and a pair near a limit is kept.
abeam_spots then makes the real decision on the few that are left. pairs.npz is the same, byte for byte
(tests/test_fastpairs.py compares the two).

    Near(...)                   the search over one stretch of the day
    ByHour(...).count(most)     how many pairs are within reach: the number the run limit is set on (limit.py). The
                                tests are made along the way, up to `most` pairs
    ByHour(...).chunks(size)    (a, b) index arrays, chunk by chunk, in the order the KD-tree search gave them

Two samples can only be a pair when they are heard the measured gap apart, give or take a minute or two, so the day is
searched an hour at a time. A loose fly-over fits 25 million samples, and preparing all of them at once took 6 GB.

Without numba, or with STEP2_MODE=reference, the KD-tree does both and nothing is dropped early (KdNear).
"""
from __future__ import annotations

import itertools
import math
import os

import numpy as np

EPS_M = 0.01                 # m, added to every distance limit: far above float rounding at these sizes (1e-9 m)
EPS_S = 1e-3                 # s, added to the gap limit
EPS_REL = 1e-9               # relative, on the steepness limits and on the crossing angle's sine
NO_LIMITS = (0.0,) * 13      # the limits' place in _scan when it only counts

try:
    import numba as nb
except ImportError:
    nb = None


def mode_of(environ=None):
    """STEP2_MODE: fast (default; reference when numba is missing) or reference. Both give the same pairs."""
    m = (os.environ if environ is None else environ).get("STEP2_MODE", "fast") or "fast"
    if m not in ("fast", "reference"):
        raise SystemExit(f"STEP2_MODE={m!r}: use fast or reference")
    return "reference" if nb is None else m


class KdNear:
    """The KD-tree search v2 to v3.2.1 used. PA, PB: the two fly-overs' samples as (x, y, z, scaled heard time)."""

    def __init__(self, PA, PB, radius):
        from scipy.spatial import cKDTree
        self.PA, self.tree, self.radius = PA, cKDTree(PB), radius
        self.empty = not len(PA) or not len(PB)

    def count(self, most=None):
        from scipy.spatial import cKDTree
        return 0 if self.empty else int(cKDTree(self.PA).count_neighbors(self.tree, self.radius))

    def chunks(self, size):
        for s in range(0, len(self.PA), size):
            near = self.tree.query_ball_point(self.PA[s:s + size], self.radius)      # each list sorted by index
            a = np.repeat(np.arange(s, s + len(near)), [len(x) for x in near])
            if a.size:
                yield a, np.concatenate([np.asarray(x, np.int64) for x in near if len(x)])


if nb is not None:
    @nb.njit(cache=True, nogil=True)
    def _lower(v, x, lo, hi):
        """The first index in v[lo:hi] (ascending) whose value is >= x."""
        while lo < hi:
            m = (lo + hi) // 2
            if v[m] < x:
                lo = m + 1
            else:
                hi = m
        return lo

    @nb.njit(cache=True, nogil=True)
    def _spot_ok(s, half, na0, na1, ge, gn, nab, ga, q, p, C):
        """abeam_spots' final test of one spot s metres along plane A's abeam line, with widened limits.
        q: the two samples' (gsA, hA, tA, gsB, hB, tB); p: the limits (see Near)."""
        rA = abs(s)
        rB = math.hypot(s * na0 - ge, s * na1 - gn)
        if rA >= p[0] + EPS_M or rB >= p[0] + EPS_M:
            return False
        if half > EPS_M and abs(s * nab - ga) > p[1] + EPS_M:
            return False
        dA, dB = math.hypot(rA, q[1]), math.hypot(rB, q[4])
        if dA < p[6] - EPS_M or dA > p[7] + EPS_M or dB < p[10] - EPS_M or dB > p[11] + EPS_M:
            return False
        kA, kB = q[0] * q[0] / dA, q[3] * q[3] / dB
        if kA < p[4] * (1 - EPS_REL) or kA > p[5] * (1 + EPS_REL):
            return False
        if kB < p[8] * (1 - EPS_REL) or kB > p[9] * (1 + EPS_REL):
            return False
        gap = (q[5] + dB / C) - (q[2] + dA / C) - p[3]
        return abs(gap) < p[2] + 2 * half / C + EPS_S

    @nb.njit(cache=True, nogil=True)
    def _reach(gs, h, k_min, k_max, d_min, d_max, r_max):
        """abeam_spots' r_range for one sample: the horizontal distances its steepness and distance windows allow."""
        dlo = max(gs * gs / k_max, d_min)
        dhi = min(gs * gs / k_min, d_max)
        lo = math.sqrt(max(dlo * dlo - h * h, 0.0))
        hi = math.sqrt(max(dhi * dhi - h * h, 0.0)) if dhi > h else -1.0
        return lo, min(hi, r_max)

    @nb.njit(cache=True, nogil=True)
    def _pair_ok(i, j, XA, XB, EA, NA, QA, QB, p, C):
        """Could samples i (plane A) and j (plane B) give abeam_spots a spot? True when in doubt."""
        dx, dy, dz = XB[j, 0] - XA[i, 0], XB[j, 1] - XA[i, 1], XB[j, 2] - XA[i, 2]
        ge = dx * EA[i, 0] + dy * EA[i, 1] + dz * EA[i, 2]
        gn = dx * NA[i, 0] + dy * NA[i, 1] + dz * NA[i, 2]
        sa, ca, sb, cb = QA[i, 3], QA[i, 4], QB[j, 3], QB[j, 4]
        na0, na1 = -ca, sa
        nab = na0 * sb + na1 * cb
        ga = ge * sb + gn * cb
        q = (QA[i, 0], QA[i, 1], QA[i, 2], QB[j, 0], QB[j, 1], QB[j, 2])
        cross = abs(sa * cb - ca * sb)
        if cross > p[12] - EPS_REL and _spot_ok(ga / nab, 0.0, na0, na1, ge, gn, nab, ga, q, p, C):
            return True
        if cross > p[12] + EPS_REL:
            return False
        alo, ahi = _reach(q[0], q[1], p[4], p[5], p[6], p[7], p[0])
        blo, bhi = _reach(q[3], q[4], p[8], p[9], p[10], p[11], p[0])
        if ahi < alo - EPS_M or bhi < blo - EPS_M:
            return False
        g = ge * na0 + gn * na1
        for sa_ in (1, -1):
            A0, A1 = (alo, ahi) if sa_ > 0 else (-ahi, -alo)
            for sb_ in (1, -1):
                B0, B1 = (g + blo, g + bhi) if sb_ > 0 else (g - bhi, g - blo)
                lo, hi = max(A0, B0), min(A1, B1)
                if hi >= lo - EPS_M and _spot_ok(0.5 * (lo + hi), 0.5 * abs(hi - lo) + EPS_M, na0, na1, ge, gn, nab,
                                                 ga, q, p, C):
                    return True
        return False

    @nb.njit(cache=True, nogil=True)
    def _scan(i, PA, cellA, PB, keys, first, r, shape, test, XA, XB, EA, NA, QA, QB, p, C, out):
        """Sample i's neighbours in the 27 cells around it: how many are within r (test False), or how many of those
        pass _pair_ok (test True), their indices written to out when it has room for them."""
        n, r2 = 0, r * r
        cx, cy, cz = cellA[i, 0], cellA[i, 1], cellA[i, 2]
        for ix in range(cx - 1, cx + 2):
            for iy in range(cy - 1, cy + 2):
                for iz in range(cz - 1, cz + 2):
                    if ix < 0 or iy < 0 or iz < 0 or ix >= shape[0] or iy >= shape[1] or iz >= shape[2]:
                        continue
                    key = (ix * shape[1] + iy) * shape[2] + iz
                    c = _lower(keys, key, 0, keys.size)
                    if c == keys.size or keys[c] != key:
                        continue
                    hi = first[c + 1]
                    for j in range(_lower(PB[:, 3], PA[i, 3] - r, first[c], hi), hi):
                        dt = PA[i, 3] - PB[j, 3]
                        if dt < -r:
                            break
                        dx, dy, dz = PA[i, 0] - PB[j, 0], PA[i, 1] - PB[j, 1], PA[i, 2] - PB[j, 2]
                        if dx * dx + dy * dy + dz * dz + dt * dt > r2:
                            continue
                        if test and not _pair_ok(i, j, XA, XB, EA, NA, QA, QB, p, C):
                            continue
                        if n < out.size:
                            out[n] = j
                        n += 1
        return n

    @nb.njit(cache=True, parallel=True)
    def _reachable(lo, hi, PA, cellA, PB, keys, first, r, shape):
        """How many pairs of samples lo to hi are within reach."""
        none, few = np.empty((0, 3)), np.empty(0, np.int64)
        n = np.zeros(hi - lo, np.int64)
        for i in nb.prange(lo, hi):
            n[i - lo] = _scan(i, PA, cellA, PB, keys, first, r, shape, False, none, none, none, none, none, none,
                              NO_LIMITS, 0.0, few)
        return n.sum()

    @nb.njit(cache=True, parallel=True)
    def _counts(lo, hi, PA, cellA, PB, keys, first, r, shape, XA, XB, EA, NA, QA, QB, p, C):
        n = np.zeros(hi - lo, np.int64)
        for i in nb.prange(lo, hi):
            n[i - lo] = _scan(i, PA, cellA, PB, keys, first, r, shape, True, XA, XB, EA, NA, QA, QB, p, C,
                              np.empty(0, np.int64))
        return n

    @nb.njit(cache=True, parallel=True)
    def _fill(lo, hi, at, PA, cellA, PB, keys, first, r, shape, XA, XB, EA, NA, QA, QB, p, C):
        out = np.empty(at[-1], np.int64)
        for i in nb.prange(lo, hi):
            if at[i - lo + 1] > at[i - lo]:
                _scan(i, PA, cellA, PB, keys, first, r, shape, True, XA, XB, EA, NA, QA, QB, p, C,
                      out[at[i - lo]:at[i - lo + 1]])
        return out


class Near:
    """The compiled search over some samples. PA, PB, radius: as KdNear. sides(): both fly-overs' samples as dicts of
    arrays (X ground point, lat, lon, gs, h height above ground, t, trk), asked for only when a pair has to be looked
    at. e1, e2: the fly-overs' windows. gap: seconds between them. lim: R_MAX, ALIGN_TOL, GAP_TOL, MIN_CROSS_DEG, C from
    settings.py."""

    def __init__(self, PA, PB, radius, sides, e1, e2, gap, lim, workers=4):
        nb.set_num_threads(max(1, min(int(workers), nb.config.NUMBA_NUM_THREADS)))
        self.empty = not len(PA) or not len(PB)
        if self.empty:
            return
        PA, PB = np.ascontiguousarray(PA, np.float64), np.ascontiguousarray(PB, np.float64)
        lo = np.minimum(PA[:, :3].min(0), PB[:, :3].min(0))
        cellA, cellB = (np.column_stack([((P[:, k] - lo[k]) // radius).astype(np.int32) for k in range(3)])
                        for P in (PA, PB))                           # cells as wide as the radius: 27 hold every
        shape = np.maximum(cellA.max(0), cellB.max(0)).astype(np.int64) + 1      # neighbour
        key = (cellB[:, 0] * shape[1] + cellB[:, 1]) * shape[2] + cellB[:, 2]
        self.order = np.lexsort((PB[:, 3], key))                     # by cell, then by heard time
        keys, first = np.unique(key[self.order], return_index=True)
        self.n, self.sides, self.C = len(PA), sides, float(lim["C"])
        self.near = (PA, cellA, PB[self.order], keys.astype(np.int64), np.append(first, len(PB)).astype(np.int64),
                     float(radius), tuple(int(x) for x in shape))
        p = (lim["R_MAX"], lim["ALIGN_TOL"], lim["GAP_TOL"], gap, e1["k_min"], e1["k_max"], e1["d_min"], e1["d_max"],
             e2["k_min"], e2["k_max"], e2["d_min"], e2["d_max"], np.sin(np.radians(lim["MIN_CROSS_DEG"])))
        self.p = tuple(float(x) for x in p)

    def geometry(self):
        """What _pair_ok reads: ground points, plane A's local east and north, and each sample's (gs, h, t, sin and
        cos of the heading), plane B's in the search's order."""
        from flyloc import geo

        def q(S, order=slice(None)):
            return np.column_stack([S["gs"][order], S["h"][order], S["t"][order], np.sin(S["trk"][order]),
                                    np.cos(S["trk"][order])])
        A, B = self.sides()
        east, north, _ = geo.enu_basis(A["lat"], A["lon"])
        return (np.ascontiguousarray(A["X"], np.float64), np.ascontiguousarray(B["X"][self.order]), east, north, q(A),
                q(B, self.order), self.p, self.C)

    def count(self):
        return 0 if self.empty else int(_reachable(0, self.n, *self.near))

    def chunks(self, size):
        geom = None if self.empty else self.geometry()
        for s in range(0, 0 if self.empty else self.n, size):
            e = min(s + size, self.n)
            n = _counts(s, e, *self.near, *geom)
            at = np.append(0, np.cumsum(n))
            if at[-1] == 0:
                continue
            a = np.repeat(np.arange(s, e), n)
            b = self.order[_fill(s, e, at, *self.near, *geom)]
            k = np.lexsort((b, a))                                   # the KD-tree's order: by a, then by b's index
            yield a[k], b[k]


class ByHour:
    """The search over the whole day, an hour of plane A at a time. ta, tb: when each sample is heard (s), plane A's
    moved by the gap, so a pair's two times are at most `reach` s apart. near(a, b): the search among samples a and
    b."""

    def __init__(self, ta, tb, reach, near, hour=3600.0):
        self.ta, self.tb, self.reach, self.near, self.hour = ta, tb, reach + 1.0, near, hour

    def hours(self):
        for h in np.unique(self.ta // self.hour):
            t0, t1 = h * self.hour, (h + 1) * self.hour
            yield (np.flatnonzero(self.ta // self.hour == h),
                   np.flatnonzero((self.tb >= t0 - self.reach) & (self.tb <= t1 + self.reach)))

    def count(self, most=math.inf):
        """The pairs within reach. The ones that pass the tests are kept for chunks(), as long as the count is no more
        than `most`: past the run limit nothing asks for them."""
        n, self.found = 0, []
        for a, b in self.hours():
            near = self.near(a, b)
            n += near.count()
            if n > most:
                self.found = None
            elif self.found is not None:
                self.found += [(a[i], b[j]) for i, j in near.chunks(1 << 20)]
        return n

    def chunks(self, size):
        """The same chunks a search over the whole day gives: `size` samples of plane A each, by a, then by b. Call
        count() first."""
        if not self.found:
            return
        a, b = (np.concatenate(x) for x in zip(*self.found))
        k = np.lexsort((b, a))
        a, b = a[k], b[k]
        at = np.searchsorted(a, np.arange(0, a[-1] + size + 1, size))
        for s, e in itertools.pairwise(at):
            if e > s:
                yield a[s:e], b[s:e]
