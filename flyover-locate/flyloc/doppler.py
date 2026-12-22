"""Doppler physics.

* line model: a source on a straight line at constant speed v, closest slant distance d, whose
  closest-approach sound is *heard* at recording time th. Used to measure an event from the spectrogram.
* ridge tracking: dynamic-programming path through the normalised spectrogram (follows faint tones).
* track model: the curve a given observer would hear from a real (interpolated) ADS-B track, using the
  emission-time radial velocity (sound heard at T left the plane at t_e = T - |p(t_e) - o| / c).
"""
from __future__ import annotations

import numpy as np


def sound_speed(temp_c=15.0):
    return 331.3 * np.sqrt(1 + temp_c / 273.15)


# ---------------------------------------------------------------- straight-line model

def line_model(tau, f0, v, d, th, c):
    """Frequency heard at recording times tau. th = time the closest-approach sound arrives."""
    tc = th - d / c                      # emission time of closest approach
    tp = np.asarray(tau, float) - tc
    disc = d * d * (c * c - v * v) + (v * c * tp) ** 2
    u = (c * c * tp - np.sqrt(disc)) / (c * c - v * v)   # emission time relative to tc
    x = v * u
    r = np.sqrt(d * d + x * x)
    vr = -v * x / r                      # velocity component toward the observer
    return f0 * c / (c - vr)


def track_ridge(spec, t0, t1, fmin, fmax, max_slope=4.0, penalty=0.4):
    """Best continuous tone path in [t0,t1]x[fmin,fmax]. Returns (t, f, z) along the path."""
    ti = (spec.t >= t0) & (spec.t <= t1)
    fi = (spec.f >= fmin) & (spec.f <= fmax)
    z = np.clip(spec.z[np.ix_(fi, ti)], -2, 8)
    nf, nt = z.shape
    jmax = max(1, int(np.ceil(max_slope * spec.dt / spec.df)))
    score = z[:, 0].copy()
    back = np.zeros((nf, nt), np.int32)
    for k in range(1, nt):
        best = np.full(nf, -np.inf)
        arg = np.zeros(nf, np.int32)
        for j in range(-jmax, jmax + 1):
            cand = np.full(nf, -np.inf)
            if j >= 0:
                cand[j:] = score[:nf - j] - penalty * abs(j)
            else:
                cand[:j] = score[-j:] - penalty * abs(j)
            better = cand > best
            best[better] = cand[better]
            arg[better] = j
        back[:, k] = arg
        score = best + z[:, k]
    path = np.empty(nt, np.int64)
    path[-1] = int(np.argmax(score))
    for k in range(nt - 1, 0, -1):
        path[k - 1] = path[k] - back[path[k], k]
    tt = spec.t[ti]
    ff = spec.f[fi][path]
    zz = z[path, np.arange(nt)]
    return tt, ff, zz


def fit_line(tt, ff, zz, c, zmin=1.0, win_over_hop=4.0):
    """Fit (f0, v, d, th) to ridge points. Returns dict with values, 1-sigma errors and fit quality."""
    from scipy.optimize import least_squares
    zs = np.convolve(zz, np.ones(5) / 5, mode="same")
    m = zs > zmin
    if m.sum() < 12:
        raise ValueError(f"only {m.sum()} ridge frames above z={zmin}; widen the window/band or lower --zmin")
    t, f, w = tt[m], ff[m], np.sqrt(np.clip(zs[m], 0.1, None))
    n = len(t)
    fa = np.median(f[: max(3, n // 6)])
    fr = np.median(f[-max(3, n // 6):])
    if fa <= fr:
        raise ValueError("tone does not fall over the window: not a fly-past (or window cuts it)")
    v0 = float(np.clip(c * (fa - fr) / (fa + fr), 15, 140))
    f00 = 2 * fa * fr / (fa + fr)
    cross = t[np.argmin(np.abs(f - f00))]
    lo = [f.min() * 0.8, 5.0, 30.0, t.min()]
    hi = [f.max() * 1.2, 200.0, 20000.0, t.max()]
    df = max(np.median(np.abs(np.diff(f))), 0.25)

    def res(p):
        return w * (line_model(t, *p, c) - f)

    best = None
    for d0 in (300, 700, 1500, 3000, 6000):
        p0 = np.clip([f00, v0, d0, cross], np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        r = least_squares(res, p0, bounds=(lo, hi), loss="soft_l1", f_scale=2 * df)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    resid = line_model(t, *p, c) - f
    dof = max(n - 4, 1)
    s2 = float(np.sum((w * resid) ** 2) / dof)
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * s2 * win_over_hop  # overlapping frames are correlated
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        err = np.full(4, np.nan)
    return {"f0": p[0], "v": p[1], "d": p[2], "th": p[3],
            "f0_err": err[0], "v_err": err[1], "d_err": err[2], "th_err": err[3],
            "rms_hz": float(np.sqrt(np.mean(resid ** 2))), "n": int(n),
            "points": (t, f)}


# ---------------------------------------------------------------- real-track model

class Track:
    """One flight resampled on a uniform 1 s grid: t (s), P and V (ECEF m, m/s)."""

    def __init__(self, t, P, V):
        self.t0 = float(t[0])
        self.dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
        self.t = t
        self.P = P
        self.V = V

    def _interp(self, arr, te):
        x = (np.asarray(te) - self.t0) / self.dt
        n = len(self.t)
        ok = (x >= 0) & (x <= n - 1)
        i = np.clip(np.floor(x).astype(np.int64), 0, max(n - 2, 0))
        a = (x - i)[..., None]
        out = arr[i] * (1 - a) + arr[np.minimum(i + 1, n - 1)] * a
        out[~ok] = np.nan
        return out

    def emission(self, T, o, c, iters=6):
        """Emission times for reception times T at observer(s) o (broadcast: o[..., None, :])."""
        T = np.asarray(T, float)
        te = T.copy()
        for _ in range(iters):
            p = self._interp(self.P, np.clip(te, self.t[0], self.t[-1]))
            r = np.linalg.norm(p - o, axis=-1)
            te = T - r / c
        valid = (te >= self.t[0]) & (te <= self.t[-1])
        te = np.where(valid, te, np.nan)
        return te

    def ratio(self, T, o, c):
        """Doppler factor f_heard / f_emitted at reception times T for observer(s) o."""
        te = self.emission(T, o, c)
        p = self._interp(self.P, te)
        v = self._interp(self.V, te)
        d = p - o
        r = np.linalg.norm(d, axis=-1)
        vr = -np.sum(d * v, axis=-1) / r
        return c / (c - vr)

    def cpa(self, o, t_guess, c, half=45):
        """Closest approach near t_guess for observers o (m,3), t_guess (m,).
        Returns emission time, slant distance, heard time, and 3-D speed at closest approach."""
        o = np.atleast_2d(o)
        tg = np.atleast_1d(np.asarray(t_guess, float))
        offs = np.arange(-half, half + 1)
        idx = np.round((tg - self.t0) / self.dt).astype(np.int64)[:, None] + offs[None, :]
        n = len(self.t)
        idxc = np.clip(idx, 0, n - 1)
        d = np.linalg.norm(self.P[idxc] - o[:, None, :], axis=-1)
        d[(idx < 0) | (idx >= n)] = np.inf
        k = np.argmin(d, axis=1)
        rows = np.arange(len(o))
        kk = np.clip(k, 1, len(offs) - 2)
        d0, d1, d2 = d[rows, kk - 1], d[rows, kk], d[rows, kk + 1]
        den = d0 - 2 * d1 + d2
        with np.errstate(invalid="ignore", divide="ignore"):
            sh = np.where(np.isfinite(den) & (den > 0), 0.5 * (d0 - d2) / den, 0.0)
        sh = np.clip(sh, -0.5, 0.5)
        ti = idxc[rows, kk] + sh
        tcpa = self.t0 + ti * self.dt
        rmin = d1 - 0.25 * (d0 - d2) * sh
        rmin = np.where(np.isfinite(rmin), rmin, d1)
        edge = (k == 0) | (k == len(offs) - 1)          # minimum at window edge: not a real pass
        speed = np.linalg.norm(self.V[np.clip(np.round(ti).astype(np.int64), 0, n - 1)], axis=-1)
        heard = tcpa + rmin / c
        return tcpa, rmin, heard, speed, ~edge
