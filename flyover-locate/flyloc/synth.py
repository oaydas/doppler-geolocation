"""Synthetic self-test: plant the Doppler curves two real flights would produce at a chosen observer into
a noise spectrogram, then run the search and report where the truth ranks. Proves the pipeline mechanics
(geometry, emission-time Doppler, pairing, silence filter, scoring) independently of any real recording."""
from __future__ import annotations

import numpy as np

from flyloc import geo, locate
from flyloc.audio import Spec
from flyloc.locate import C


def passes_at(flights, obs, radius=6000.0, min_speed=40.0):
    """(heard time, slant distance, speed, flight index) for every local closest approach within radius."""
    rows = []
    for k, fl in enumerate(flights):
        d = np.linalg.norm(fl.track.P - obs, axis=1)
        i = np.where((d[1:-1] <= d[:-2]) & (d[1:-1] <= d[2:]) & (d[1:-1] < radius))[0] + 1
        for j in i:
            if fl.speed[j] >= min_speed:
                rows.append((fl.track.t[j] + d[j] / C, d[j], fl.speed[j], k))
    rows.sort()
    return rows


def pick_pair(rows, min_gap=300.0, max_gap=1500.0, quiet=3500.0):
    """First pair of passes whose gap is in range with no other pass nearer than `quiet` m between."""
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            g = b[0] - a[0]
            if g < min_gap:
                continue
            if g > max_gap:
                break
            between = [r for r in rows if a[0] < r[0] < b[0] and r[1] < quiet]
            if not between:
                return a, b
    return None


def plant(flights, obs, fa, fb, ha, hb, f0a=120.0, f0b=140.0, th_a=600.0, noise=1.0, bright=6.0, seed=0):
    """Spectrogram with the two modeled curves (and harmonics) planted on Gaussian background."""
    rng = np.random.default_rng(seed)
    gap = hb - ha
    t = np.arange(th_a - 150, th_a + gap + 150, 0.25)
    f = np.arange(40.0, 700.0, 0.244140625)
    z = rng.normal(0, noise, (len(f), len(t)))
    offs = np.arange(-locate.CURVE_HALF, locate.CURVE_HALF + 1e-9, 0.25)
    for tr, h, f0 in ((flights[fa].track, ha, f0a), (flights[fb].track, hb, f0b)):
        T = h + offs
        ratio = tr.ratio(T, obs, C)
        tt = T - ha + th_a
        for m, amp in ((1, bright), (2, 0.7 * bright), (3, 0.4 * bright)):
            ff = f0 * m * ratio
            ok = np.isfinite(ff) & (ff < f[-1])
            ti = np.round((tt[ok] - t[0]) / 0.25).astype(int)
            fi = (ff[ok] - f[0]) / 0.244140625
            fl, fr = np.floor(fi).astype(int), np.floor(fi).astype(int) + 1
            w = fi - fl
            good = (ti >= 0) & (ti < len(t)) & (fr < len(f))
            np.add.at(z, (fl[good], ti[good]), amp * (1 - w[good]))
            np.add.at(z, (fr[good], ti[good]), amp * w[good])
    spec = Spec(t=t, f=f, z=z, db=z)
    ev_a = locate.Event("A", th_a, f0a, (0.0, 1e9), (0.0, 1e9))
    ev_b = locate.Event("B", th_a + gap, f0b, (0.0, 1e9), (0.0, 1e9))
    return spec, ev_a, ev_b, gap


def selftest(flights, dem, box, lat, lon, geoid=-30.0, seed=0, log=print, **run_kw):
    """Plant a pair at (lat, lon) and search a small box around it. Returns (results, truth)."""
    obs = geo.ecef(lat, lon, dem(lat, lon) + geoid)
    rows = passes_at(flights, obs)
    pr = pick_pair(rows)
    if pr is None:
        raise RuntimeError("no usable flight pair passes this point; try another seed/point")
    (ha, da, va, fa), (hb, db, vb, fb) = pr
    log(f"truth: {lat:.5f},{lon:.5f}  A={flights[fa].label} d={da:.0f}m v={va:.0f}  "
        f"B={flights[fb].label} d={db:.0f}m v={vb:.0f}  gap={hb - ha:.1f}s")
    spec, ev_a, ev_b, gap = plant(flights, obs, fa, fb, ha, hb, seed=seed)
    # loose but realistic stage-A ranges, as a user would give after measuring the curves
    ev_a.v, ev_a.d = (va * 0.6, va * 1.5), (max(da * 0.4, 200), da * 2.0)
    ev_b.v, ev_b.d = (vb * 0.6, vb * 1.5), (max(db * 0.4, 200), db * 2.0)
    results = locate.run(flights, spec, ev_a, ev_b, box, gap=gap, log=log, **run_kw)
    truth = {"lat": lat, "lon": lon, "flight_a": fa, "flight_b": fb}
    for r in results:
        r["dist_m"] = float(geo.dist_m(lat, lon, r["lat"], r["lon"]))
        r["is_truth"] = r["flight_a"] == fa and r["flight_b"] == fb
    return results, truth
