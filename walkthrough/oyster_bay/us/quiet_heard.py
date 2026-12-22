"""The "heard" quiet check (QUIET_MODE=heard): small pure functions, no flight cache needed.

v2 asks "did a propeller plane pass within 3 km while no detection box was open?". That trusts the
detector: a heard plane without a box is a false silence, so v2 had to shrink quiet time to seconds.
This mode asks each nearby aircraft directly: "is YOUR tone in the recording?".

  1. Quiet time is the whole recording minus the two search fly-overs' spans (quiet_time).
  2. Every pass of a non-jet airframe whose closest approach is inside its class radius and heard in
     quiet time is a candidate; an aircraft flying circuits has several, and each is tested. Its track
     is interpolated between the 4 s samples, so a short stretch or a fast pass cannot fall between
     two samples (passes). "Unknown" aircraft that fly like jets are left out (fast_unknown).
  3. Its real ADS-B path gives the Doppler factor g(t) a microphone at the spot would hear
     (doppler_factor). A propeller tone of unknown rest pitch f0 would lie along f0 x g(t).
  4. heard_test measures how bright the spectrogram is along that curve, for every f0 at once and
     for a ring of spots around the nominal one (the pair's spot is only good to about 1 km), and
     compares it with the same curve laid over wrong times of the same recording (the null).
     Clearly brighter than every wrong time = "heard": the aircraft is explained, not a violation.
  5. Not heard is only evidence if a tone could have been seen there. A test tone is drawn into a
     copy of the map along the same curve, and the same search and null are run on it; if they cannot
     find even that, the verdict is "masked" (cannot tell).
  6. Only "unheard" aircraft (in range, testable, tone absent) count against a spot.

The spectrogram is first turned into a small map (build_map): log-frequency rows, 1 s columns, each
cell in units of its row's noise. On a log axis the curve f0 x g(t) is the same shape for every f0,
only moved up or down, so one pass of slice additions scores all f0 and all wrong times together.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.lib.stride_tricks import as_strided
from scipy.ndimage import maximum_filter1d, median_filter

_AFG = Path(__file__).resolve().parents[3] / "audio-flyover-geolocation/skills/en/audio-flyover-geolocation/scripts"
if str(_AFG) not in sys.path:            # common.py puts afg on the path too; this module is also imported on its own
    sys.path.insert(0, str(_AFG))
from afg.search import cpa_events

from settings import C  # = common.C (v3.2 PR-3: one value, in settings.py)

HEARD, MASKED, SKIPPED, UNHEARD = "heard", "masked", "skipped", "unheard"

# Things that broadcast a position but make no propeller tone. Doc 8643 description codes: B = balloon or
# airship, D = drone, P = parachute, V = ground vehicle, T = tower. GLID is the generic glider code
# (ULAC, GYRO and UHEL share its "no engine listed" pattern but do have engines, so they stay).
SILENT_DESC = "BDPVT"
SILENT_TYPES = ("GLID",)


def ring_offsets(rings):
    """East/north offsets (m) of a set of rings, each (radius_m, points): ((0, 1), (500, 8), (1000, 8))
    is the nominal spot, 8 points at 500 m and 8 at 1000 m. Every other ring is turned half a step so
    the points of neighbouring rings do not line up."""
    out = []
    for k, (r, n) in enumerate(rings):
        a = 2 * np.pi * (np.arange(int(n)) + 0.5 * (k % 2)) / max(int(n), 1)
        out += [(float(r) * np.sin(x), float(r) * np.cos(x)) for x in a] if r > 0 else [(0.0, 0.0)]
    return np.array(out, float)


@dataclass(frozen=True)
class Settings:
    """Everything the heard test needs; step3_quiet.py fills it from common.py."""
    z: float = 5.0                      # "heard" needs this many null sigmas (HEARD_Z)
    inject_db: float = 8.0              # level of the synthetic tone for the detectability check
    min_s: float = 20.0                 # fewer usable seconds than this -> "masked"
    half_s: float = 60.0                # window either side of the heard closest approach
    slack_s: float = 6.0                # clock slack: a 500 m offset step is up to ~6 s of flight
    slack_step_s: float = 2.0
    offsets: tuple = tuple(map(tuple, ring_offsets(((0, 1), (500, 8), (1000, 8)))))
    min_null: int = 8                   # fewer wrong-time blocks than this -> "masked"
    f0_band: tuple = (40.0, 400.0)      # rest pitch of a propeller tone (the detector's band)
    inject_f0: tuple = (60.0, 90.0, 135.0, 200.0, 300.0)
    min_elev_deg: float = 0.0           # optional elevation floor (0 = off)
    exempt_s: float = 180.0             # an event aircraft is excused this close to its own event
    self_r: float = 8000.0              # m: no wrong-time block while this aircraft itself is this close
    near_ratio: float = 2.0             # use the frames where it is within this x its closest range (-6 dB) ...
    near_min_s: float = 20.0            # ... and always this long either side of the closest approach
    tone: str = "whole"                 # where the test tone goes and what "found" means (HEARD_TONE, see heard_test)


# ---- time ---------------------------------------------------------------------------------------------

def complement(busy, lo, hi):
    """The parts of [lo, hi] not covered by any (a, b) in busy, as a sorted list of (a, b)."""
    out, a = [], lo
    for b0, b1 in sorted(busy):
        if b1 <= a or b0 >= hi:
            continue
        if b0 > a:
            out.append((a, b0))
        a = max(a, b1)
    if a < hi:
        out.append((a, hi))
    return out


def event_spans(evs, guard):
    """Recording seconds each search fly-over occupies: its traced half-span plus the guard, both sides."""
    return [(e["t_rec"] - guard - e["half_span_s"], e["t_rec"] + guard + e["half_span_s"]) for e in evs]


def quiet_time(evs, rec_len, guard, extra_busy=()):
    """Heard-mode quiet time: the whole recording minus the search fly-overs' spans (and extra_busy,
    which carries v2's hold-out and detection-box masks when HEARD_MASK_BOXES is on). Nothing else is
    masked: an aircraft that is heard without being an event is excused by its own heard test."""
    return complement(event_spans(evs, guard) + list(extra_busy), 0.0, float(rec_len))


def inside(t, spans):
    """Which of the times t fall inside any (a, b) of spans."""
    t = np.asarray(t, float)
    out = np.zeros(t.shape, bool)
    for a, b in spans:
        out |= (t >= a) & (t <= b)
    return out


# ---- which aircraft count -----------------------------------------------------------------------------

def makes_no_tone(type_code, category, desc):
    """True for a glider, balloon, airship, drone, parachute drop, ground vehicle or obstacle: it shows
    up in ADS-B but cannot make a propeller tone, so its silence says nothing about a spot.
    desc is the Doc 8643 description of the type code ("" if the code is unknown). A known aircraft
    type beats the emitter category, as in flyloc.adsb.classify; without one, categories B (gliders,
    balloons, parachutists, hang-gliders, drones) and C (surface vehicles, obstacles) are dropped."""
    type_code, category, desc = str(type_code or ""), str(category or ""), str(desc or "")
    if type_code in SILENT_TYPES or (len(desc) == 3 and desc[0] in SILENT_DESC):
        return True
    if len(desc) == 3:
        return False
    return category[:1] in ("B", "C")


def fast_unknown(cls, median_gs, limit):
    """Which airframes are "unknown" (no type code) but fly like jets: median ground speed (m/s, over the
    airframe's whole day) above `limit`. A propeller aircraft does not hold such a speed, and a jet makes no
    propeller tone, so such an aircraft's silence says nothing about a spot. Heard mode leaves them out; v2
    keeps counting them. A NaN speed (no speeds broadcast) is not fast."""
    with np.errstate(invalid="ignore"):
        return (np.asarray(cls) == "unknown") & (np.asarray(median_gs, float) > limit)


def median_speeds(start, length, pts, rows, col=5):
    """Median of the finite values in column `col` (the cache's ground speed) of each cache row in `rows`; NaN for
    a row without any. pts, start, length: flyloc's cache layout (row k is pts[start[k]: start[k] + length[k]])."""
    out = np.full(len(rows), np.nan)
    for i, k in enumerate(rows):
        v = pts[int(start[k]): int(start[k]) + int(length[k]), col]
        v = v[np.isfinite(v)]
        if v.size:
            out[i] = float(np.median(v))
    return out


# ---- tracks -------------------------------------------------------------------------------------------

def densify(t, cols, step):
    """Samples (t, cols[n, k]) interpolated linearly onto a grid of `step` seconds that keeps both ends."""
    t = np.asarray(t, float)
    n = max(2, int(np.ceil((t[-1] - t[0]) / step)) + 1)
    tq = np.linspace(t[0], t[-1], n)
    cols = np.asarray(cols, float)
    return tq, np.stack([np.interp(tq, t, cols[:, k]) for k in range(cols.shape[1])], axis=1)


def enu_axes(lat, lon):
    """Unit east, north and up vectors (ECEF) at a point given in degrees."""
    la, lo = np.radians(lat), np.radians(lon)
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return east, north, up


def velocity(t, gs, trk, h, axes):
    """ECEF velocity of track samples from the broadcast ground speed (m/s) and track (rad), plus the
    height trend for the vertical part. Broadcast speed is smoother than differences of positions,
    which jitter by a few metres. axes = enu_axes at the spot: within 10 km the basis turns < 0.1 deg."""
    east, north, up = axes
    vz = np.gradient(_smooth(np.asarray(h, float), 5), np.asarray(t, float)) if len(t) > 2 else np.zeros(len(t))
    return (gs * np.sin(trk))[:, None] * east + (gs * np.cos(trk))[:, None] * north + vz[:, None] * up


def _smooth(x, n):
    """Running mean over n samples with the ends held (ADS-B heights step in 25 ft)."""
    n = min(n, (len(x) // 2) * 2 - 1)
    if n < 3:
        return x
    return np.convolve(np.pad(x, n // 2, mode="edge"), np.ones(n) / n, "valid")


def range_minima(t, X, mic, radius, c=C):
    """Every closest approach of a stretch of track (t UTC s, X ECEF, evenly spaced samples) to mic that is
    within `radius`: afg.search.cpa_events, the minima code of step 2 and of step 5's matcher (PLAN_v3.2.md
    4a), on this stretch alone. A closest approach is a sample whose range is no larger than the one before
    and smaller than the one after, refined with a parabola on squared range (exact for straight flight); one
    at the first or last sample is kept and flagged edge. No prominence and no new number: the samples are
    searched out to half the longest step beyond the radius (the nearest sample is at most that much farther
    than a closest approach that falls between samples), and only refined ranges inside it are kept.
    Returns (t_cpa UTC, range m, edge) arrays, in time order."""
    t, X = np.asarray(t, float), np.asarray(X, float)
    n = len(t)
    if n < 2:
        return np.zeros(0), np.zeros(0), np.zeros(0, bool)
    view = SimpleNamespace(ecef=X, t=t, dt=float(np.median(np.diff(t))), gs=np.zeros(n), fid=np.zeros(n, np.int32),
                           has_prev=np.arange(n) > 0, has_next=np.arange(n) < n - 1)
    reach = 0.5 * float(np.linalg.norm(np.diff(X, axis=0), axis=1).max())
    ev = cpa_events(np.asarray(mic, float).reshape(1, 3), view, np.arange(n), radius + reach, c=c)
    ev = np.sort(ev[ev["d"] <= radius], order="t_cpa")
    return ev["t_cpa"], ev["d"].astype(float), ev["edge"].astype(bool)


def passes(t, X, mic, rec0, radius, quiet, exempt=(), c=C, step=0.5):
    """The interval test for one stretch of a flight piece at one spot: every pass of it that counts.

    t, X: the stretch's samples (UTC s, ECEF m), evenly spaced a few seconds apart; mic: the spot (ECEF);
    rec0: UTC of recording second 0; quiet: list of (a, b) in recording seconds; exempt: (t_rec, tolerance) pairs.
    A "pass" is one closest approach of range_minima (afg's cpa_events: every local range minimum inside the
    radius, track ends included; a circling aircraft makes several). The track is also interpolated every
    `step` s, so every instant of a stay inside the radius is tested, not one sample in eight. A pass counts if
    its closest approach is heard (sound delay included) in quiet time, unless that is within the tolerance of an
    exempt time (the event this airframe itself made). Returns every counting pass, closest first; if none counts
    but part of a stay is heard in quiet time, the closest such pass alone, flagged hidden; [] if the piece is
    never heard inside the radius in quiet time. Each pass is a dict:
      r, t_utc, heard  its closest approach: slant range, UTC, recording second it is heard (x: where)
      edge             the closest approach is the first or last sample of the stretch (the real one may be
                       beyond the data, e.g. a landing or a coverage hole). It is tested like any other:
                       judge_track's coverage rule skips it when too little curve is left.
      quiet_s          seconds of this stay inside the radius that are heard in quiet time
      hidden           True when no pass counts although part of a stay is heard in quiet time: the closest
                       approach itself fell in a search fly-over's span or outside the recording. Only the
                       far end of the pass is in quiet time, and a receding aircraft at reduced power is
                       not a fair test (tones were lost within 20 s of a heard closest approach), so such a
                       pass is reported for the record and never judged.
    """
    t, X = np.asarray(t, float), np.asarray(X, float)
    tq, Xq = densify(t, X, step)
    r = np.linalg.norm(Xq - mic, axis=1)
    heard = tq + r / c - rec0
    inr = r <= radius
    inq = inr & inside(heard, quiet)
    if not inq.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate([[False], inr, [False]]).astype(np.int8)))
    stays = list(zip(edges[::2], edges[1::2]))                   # each stay inside the radius: [a, b) of tq
    counting, shadow = [], None
    for tc, d, edge in zip(*range_minima(t, X, mic, radius, c)):
        h = float(tc + d / c - rec0)
        if any(abs(h - te) <= tol for te, tol in exempt):
            continue
        j = int(np.clip(np.searchsorted(tq, tc), 0, len(tq) - 1))
        a, b = next(((a, b) for a, b in stays if a - 1 <= j <= b), (j, j))   # a graze shorter than `step`: none
        heard_in_q = bool(inside([h], quiet)[0])
        if not (heard_in_q or inq[a:b].any()):                 # this stay is never heard in quiet time
            continue
        x = np.array([np.interp(tc, t, X[:, k]) for k in range(3)])
        p = dict(r=float(d), t_utc=float(tc), heard=h, x=x, hidden=not heard_in_q, edge=bool(edge),
                 quiet_s=float(inq[a:b].sum() * (tq[1] - tq[0])))
        if heard_in_q:
            counting.append(p)
        elif shadow is None or p["r"] < shadow["r"]:
            shadow = p
    if counting:
        return sorted(counting, key=lambda p: p["r"])
    return [shadow] if shadow is not None else []


def closest_pass(t, X, mic, rec0, radius, quiet, exempt=(), c=C, step=0.5):
    """The closest counting pass of passes() (or its hidden one), or None: the first build's one pass per piece."""
    lst = passes(t, X, mic, rec0, radius, quiet, exempt, c, step)
    return lst[0] if lst else None


def doppler_factor(t, X, V, mics, c=C):
    """What microphones at `mics` (m, 3) hear from a track (emission times t, ECEF X and V):
    reception times t_rx (m, n), Doppler factor g (m, n) with heard pitch = rest pitch x g, slant range.
    The same emission-time model as afg.physics.doppler_from_track, for many microphones at once."""
    D = X[None, :, :] - np.asarray(mics, float)[:, None, :]
    R = np.linalg.norm(D, axis=2)
    rdot = np.einsum("mnk,nk->mn", D, V) / np.maximum(R, 1e-9)
    return t[None, :] + R / c, 1.0 / (1.0 + rdot / c), R


# ---- the map ------------------------------------------------------------------------------------------

@dataclass
class HeardMap:
    """The spectrogram prepared for the heard test. Time runs along axis 0 so one frame's rows are contiguous."""
    raw: np.ndarray          # (cols, rows) dB above the floor: clipped, band maximum, frequency slack, 1 s mean
    zn: np.ndarray           # (cols, rows) the same in units of each row's noise, local floor removed
    cum: np.ndarray          # (pad + cols + pad + 1, rows) running sum of zn over time, zero outside
    sig: np.ndarray          # (rows,) robust sigma of each row, dB
    mean: np.ndarray         # (rows,) what was taken off each row of zn before the running sum
    ok: np.ndarray           # (cols,) False where the transient gate blanked the frame (speech, knocks, gusts)
    f: np.ndarray            # (rows,) centre frequency of each row, Hz
    dl: float                # log-frequency step per row
    octave: int              # rows per octave (the 2nd harmonic sits this many rows up)
    t0: float                # recording second of column 0
    dt: float                # seconds per column
    pad: int                 # zero columns before and after the recording in cum
    clip: float              # dB ceiling of raw
    cap: float               # ceiling (and floor, negated) of zn
    steady_s: float = 0.0    # steady tones longer than about half of this were removed from W beforehand (0 = kept)
    med: np.ndarray = None   # (rows,) median of each row of raw, dB (what zn is measured from)
    floor_rows: int = 61     # rows in the running median that takes the local floor off each column
    slack_rows: int = 1      # rows either side that each row's maximum covers (the frequency slack)

    def col(self, t_rec):
        return int(round((t_rec - self.t0) / self.dt))

    def row(self, f):
        return int(round(np.log(f / self.f[0]) / self.dl))


def build_map(W, f, t, gated=None, steady_s=0.0, dt=1.0, octave=140, f_lo=30.0, clip=15.0, slack_rows=1, floor_rows=61,
              cap=2.5, pad_s=160.0):
    """Turn a whitened spectrogram W[freq, time] (dB above the local background) into a HeardMap.

    steady_s says what was done to W beforehand: 0 = nothing, otherwise afg.audio.remove_steady(W, hop,
    steady_s) took out tones that hold one bin for more than about steady_s / 2 (engines, pumps, hum).
    Real recordings are full of those, and a curve's flat ends lock onto them at any wrong time. The
    price is that the flat ends of a real pass go too, so the detectability check must know: it only
    draws its test tone where the curve moves fast enough to survive the same removal (tone_survives).

      rows     log-spaced, `octave` per octave (0.5 % each): each takes the loudest linear bin in its
               band, then the loudest of itself and `slack_rows` neighbours (the frequency slack that
               absorbs ADS-B speed error and the rounding of the curve to whole rows).
      columns  means over dt seconds of frames.
      units    each row minus its median, over its robust sigma: wide high rows and narrow low rows
               then weigh the same. Then each column minus its running median over floor_rows rows:
               a broadband burst (wind, a car) is as bright beside a tone as on it and drops out.
               Last, cells are held within +-cap: one loud second then counts no more than one clear
               second, so a short burst cannot outweigh a tone that is there the whole pass.
    Gated frames carry no information and are set to zero."""
    hop = float(t[1] - t[0])
    n5 = max(1, int(round(dt / hop)))
    ncol = W.shape[1] // n5
    dl = np.log(2.0) / octave
    nrow = int(np.floor(np.log(f[-1] * 0.995 / f_lo) / dl))
    edges = f_lo * np.exp(dl * (np.arange(nrow + 1) - 0.5))
    idx = np.searchsorted(f, edges)
    M = np.maximum.reduceat(np.clip(W[:, : ncol * n5], 0.0, clip), idx, axis=0)[:-1]
    if slack_rows:
        M = maximum_filter1d(M, 2 * slack_rows + 1, axis=0, mode="nearest")
    raw = np.ascontiguousarray(M.reshape(nrow, ncol, n5).mean(axis=2).T, np.float32)
    g = np.zeros(W.shape[1], bool) if gated is None else np.asarray(gated, bool)
    ok = g[: ncol * n5].reshape(ncol, n5).mean(axis=1) < 0.5
    ref = raw[ok] if ok.any() else raw
    med = np.median(ref, axis=0)
    sig = np.maximum(1.4826 * np.median(np.abs(ref - med), axis=0), 0.05).astype(np.float32)
    zn = _units(raw, med, sig, floor_rows, cap)
    zn[~ok] = 0.0
    mean = zn[ok].mean(axis=0) if ok.any() else np.zeros(nrow, np.float32)
    pad = int(round(pad_s / dt))
    cum = np.zeros((pad + ncol + pad + 1, nrow), np.float32)
    cum[pad + 1: pad + ncol + 1] = np.cumsum(np.where(ok[:, None], zn - mean, 0.0), axis=0, dtype=np.float64)
    cum[pad + ncol + 1:] = cum[pad + ncol]
    return HeardMap(raw=raw, zn=zn.astype(np.float32), cum=cum, sig=sig, mean=mean.astype(np.float32), ok=ok,
                    f=f_lo * np.exp(dl * np.arange(nrow)), dl=float(dl), octave=int(octave),
                    t0=float(np.mean(t[:n5])), dt=float(n5 * hop), pad=pad, clip=float(clip), cap=float(cap),
                    steady_s=float(steady_s), med=med, floor_rows=int(floor_rows), slack_rows=int(slack_rows))


def _units(raw, med, sig, floor_rows, cap):
    """Map cells (columns, rows) of raw in noise units: minus each row's median over its sigma, minus the column's
    running median over floor_rows rows, held within +-cap. Columns are independent, so a few columns of raw give
    exactly the values build_map gives them (the test tone relies on it)."""
    zn = (raw - med) / sig
    zn -= median_filter(zn, size=(1, floor_rows), mode="nearest")
    return np.clip(zn, -cap, cap)


def block_with_tone(hm, block, on, cols, rows, level_db):
    """The on-time block of the running sum (hm.cum[on: on + L + 1]) as it would be with a test tone drawn into
    the map: at each map column cols[k] the tone reads level_db above the whitened floor at row rows[k], so each
    of that row's cells and its hm.slack_rows neighbours (the rows whose maximum covers the tone's bin) takes the
    louder of the tone and what it holds already (capped at hm.clip). Those columns are then put through the
    same units as build_map (row median and sigma, the column's local floor, the cap), so the tone also moves
    that column's floor like a real one. Only the block changes: hm itself is not modified.

    A real narrow tone fills one bin of a row's band, so the row's maximum becomes the louder of the tone and the
    band's loudest noise bin. The first build instead added the tone's power to the cell, i.e. on top of the
    band's loudest noise bin, and credited it along one row without the search: too generous (QUIET.md)."""
    cols = np.asarray(cols, int)
    rows = np.asarray(rows, int)
    block = np.array(block, np.float32)
    if cols.size == 0:
        return block
    uc, ci = np.unique(cols, return_inverse=True)
    raw = hm.raw[uc].copy()
    level = np.float32(min(level_db, hm.clip))
    nrow = raw.shape[1]
    for d in range(-hm.slack_rows, hm.slack_rows + 1):
        r = np.clip(rows + d, 0, nrow - 1)
        raw[ci, r] = np.maximum(raw[ci, r], level)
    med = hm.med if hm.med is not None else np.median(hm.raw[hm.ok] if hm.ok.any() else hm.raw, axis=0)
    delta = (_units(raw, med, hm.sig, hm.floor_rows, hm.cap)
             - _units(hm.raw[uc], med, hm.sig, hm.floor_rows, hm.cap)) * hm.ok[uc, None]
    j = hm.pad + uc + 1 - on                                 # zn column c enters hm.cum from index pad + c + 1 on
    if j.min() < 0 or j.max() >= len(block):
        raise ValueError("block_with_tone: a tone column lies outside the block")
    D = np.zeros(block.shape, np.float64)
    D[j] = delta
    return block + np.cumsum(D, axis=0).astype(np.float32)


def tone_survives(f_hz, dt, steady_s, width_hz=0.6):
    """Which frames of a tone at f_hz[k] (one value per dt seconds) are left after steady-tone removal.
    The removal subtracts each bin's running median over steady_s, so the tone goes wherever it sits
    within width_hz (its own width in a 1 s window) for more than half of that time."""
    f_hz = np.asarray(f_hz, float)
    if not steady_s:
        return np.ones(len(f_hz), bool)
    h = max(1, int(round(steady_s / dt / 2)))
    k = np.arange(len(f_hz))
    same = (np.abs(f_hz[:, None] - f_hz[None, :]) <= width_hz) & (np.abs(k[:, None] - k[None, :]) <= h)
    return same.sum(axis=1) * dt <= steady_s / 2


# ---- the heard test -----------------------------------------------------------------------------------

def _runs(a, use, k_split):
    """Stretches of used frames with one row shift, never crossing k_split: (k1, k2, shift, is_post)."""
    out, k, n = [], 0, len(a)
    while k < n:
        if not use[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and use[j + 1] and a[j + 1] == a[k] and j + 1 != k_split:
            j += 1
        out.append((k, j, int(a[k]), k >= k_split))
        k = j + 1
    return out


def _best(S, nf, harm, n):
    """Statistic of one half (or the whole) from its sums S[..., rows]: the best rest pitch, alone or with
    its 2nd and 3rd harmonics (harm = [(row offset, rest pitches that have it)], lowest first). A sum of
    n frames over H harmonics is divided by sqrt(H n), so every variant has the same noise level and
    the best of them is a fair pick. Returns (value[...], row[...], harmonics[...])."""
    acc = S[..., :nf].copy()
    row = acc.argmax(axis=-1)
    val = np.take_along_axis(acc, row[..., None], -1)[..., 0]
    cnt = np.ones(row.shape, int)
    for h, (off, m) in enumerate(harm, start=2):
        if m <= 0:
            break
        acc = acc[..., :m] + S[..., off: off + m]
        r = acc.argmax(axis=-1)
        v = np.take_along_axis(acc, r[..., None], -1)[..., 0] * np.float32(np.sqrt(1.0 / h))
        up = v > val
        val, row, cnt = np.where(up, v, val), np.where(up, r, row), np.where(up, h, cnt)
    return val / np.sqrt(n), row, cnt


def null_blocks(hm, col0, n_win, n_slack, null_ok):
    """Start columns (in hm.cum) of the on-time block and of the usable wrong-time blocks.

    A block is the window plus the clock slack on both sides. Wrong-time blocks step by half a block
    from the on-time one. They share half their frames with a neighbour, but the curve sits 67 s
    away in them, so its bend meets other audio; twice as many blocks make the null's median and
    spread steadier (a 40 min clip has about 9 whole blocks left, too few for a 5 sigma call).
    A wrong-time block must lie wholly inside columns marked null_ok (inside the recording, outside
    the search fly-overs' spans) and at least 1.5 blocks from the on-time one, so the aircraft's own
    approach and departure tones stay out of its null."""
    L = n_win + 2 * n_slack
    on = hm.pad + col0 - n_slack
    bad = np.concatenate([[0], np.cumsum(~np.asarray(null_ok, bool))])
    ncol = len(null_ok)
    stride = max(1, L // 2)
    starts = []
    for m in range(-(on // stride) - 2, (len(hm.cum) - on) // stride + 2):
        s = on + m * stride
        a = s - hm.pad
        if abs(m) < 3 or a < 0 or a + L > ncol or bad[a + L] - bad[a]:
            continue
        starts.append(s)
    return on, np.array(starts, int), L


def heard_test(hm, col_c, shifts, use, null_ok, st, detail=False, g0=None):
    """Is a tone present along this aircraft's curve?

    hm       the HeardMap
    col_c    map column of the heard closest approach (the window is col_c +- half_s)
    shifts   (offsets, frames) whole rows the curve sits above the rest pitch at each window frame, one
             line per site offset: round(ln g / hm.dl). Offset 0 is the nominal spot.
    use      (frames,) frames that are in quiet time, inside the recording and on the track
    null_ok  (map columns,) columns a wrong-time block may use
    g0       (frames,) Doppler factor of the nominal curve; only needed when steady tones were removed
    Returns a dict: verdict (HEARD / MASKED / UNHEARD), z, f0 (Hz), part ("all", "approach", "receding"),
    offset (index of the best site offset), usable_s, n_null, why.

    Statistic: for every rest pitch at once, the sum of the map along the curve over the used frames,
    divided by sqrt(frames); the 2nd and 3rd harmonics may join (all five certain passes on TS01
    show three). The approach half and the receding half are also
    scored alone (a pilot may change power at any moment, and each half then has its own pitch), the
    clock may slip by +-slack_s, and the spot may be any of the site offsets. T = the best of all.
    Null: exactly the same search in wrong-time blocks. z = (T - null median) / robust null sigma.
    HEARD needs z >= st.z and T above every null block. UNHEARD needs z < st.z and a test tone that
    would have been found (below). Everything else is MASKED: cannot tell."""
    nh = int(round(st.half_s / hm.dt))
    n_win = 2 * nh + 1
    shifts = np.atleast_2d(np.asarray(shifts, int))
    use = np.asarray(use, bool).copy()
    cols = col_c - nh + np.arange(n_win)
    inrec = (cols >= 0) & (cols < len(hm.ok))
    use &= inrec
    use[inrec] &= hm.ok[cols[inrec]]
    out = dict(verdict=MASKED, z=np.nan, f0=np.nan, part="", offset=0, usable_s=float(use.sum() * hm.dt), n_null=0,
               why="")
    if out["usable_s"] < st.min_s:
        out["why"] = "too little usable time"
        return out
    step = max(1, int(round(st.slack_step_s / hm.dt)))
    ns = int(round(st.slack_s / hm.dt)) // step * step
    on, starts, L = null_blocks(hm, col_c - nh, n_win, ns, null_ok)
    if on < 0 or on + L + 1 > len(hm.cum):
        out["why"] = "window outside the map"
        return out
    out["n_null"] = len(starts)
    if len(starts) < st.min_null:
        out["why"] = "too few wrong-time blocks"
        return out
    nrow = hm.cum.shape[1]
    sb, sr = hm.cum.strides
    B = as_strided(hm.cum, shape=(len(hm.cum) - L, L + 1, nrow), strides=(sb, sb, sr),
                   writeable=False)[np.concatenate([[on], starts])]         # block 0 is the on-time one
    a_lo, a_hi = int(shifts[:, use].min()), int(shifts[:, use].max())
    lo = max(hm.row(st.f0_band[0]), -a_lo, 0)
    hi = nrow - max(a_hi, 0)                               # rows whose curve stays inside the map
    nf = min(hm.row(st.f0_band[1]) + 1, hi) - lo           # rest pitches searched
    harm = [(off, min(nf, hi - lo - off)) for off in (hm.octave, int(round(np.log2(3.0) * hm.octave)))]
    if nf <= 0:
        out["why"] = "curve leaves the band"
        return out
    n_pre, n_post = int(use[:nh].sum()), int(use[nh:].sum())
    half_ok = min(n_pre, n_post) * hm.dt >= st.min_s / 2          # too short a half is all noise: skip it
    search = dict(shifts=shifts, use=use, nh=nh, ns=ns, step=step, lo=lo, hi=hi, nf=nf, harm=harm, n_pre=n_pre,
                  n_post=n_post, half_ok=half_ok)
    T, best = _scores(B, **search)
    t_on, null = float(T[0]), T[1:].astype(float)
    med = float(np.median(null))
    sig = max(1.4826 * float(np.median(np.abs(null - med))), 1e-6)
    out.update(z=(t_on - med) / sig, f0=float(hm.f[lo + best[2]]), part=best[4], offset=best[1],
               harmonics=best[3])
    if detail:
        out.update(t=t_on, null_median=med, null_sigma=sig, null_max=float(null.max()))
    if out["z"] >= st.z:
        if t_on > null.max():
            out["verdict"] = HEARD
        else:                       # bright, but some wrong time is as bright: maybe another aircraft's tone
            out["why"] = "a tone is there, but a wrong time scores as high"
        return out
    # Not heard. Could a tone have been seen here at all? Draw one into the map along the nominal curve and run
    # the same search (every pitch, site offset, clock slip, half and harmonic) on the on-time block again. The
    # null is not run again: its blocks are at least 1.5 blocks from the on-time one (null_blocks), so the tone
    # cannot reach them and their scores are exactly those above (a test checks this).
    #   "whole"    on the whole pass; found = the same test as HEARD (z >= st.z and above every null block)
    #   "halves"   on the approach half alone, then on the receding half alone, and both must be found:
    #              a real pass is often heard on one side only (power changes; a King Air was 14 dB
    #              louder inbound). Found = z >= st.z.
    #   "approach" on the approach half only. Found = z >= st.z.
    #   "whole-z"  on the whole pass. Found = z >= st.z, even if some wrong time scores higher.
    # The tone is drawn only where it would survive steady-tone removal (tone_survives): a curve too flat for
    # that would be erased from a real recording too, so it cannot be found and gives "masked".
    k = np.flatnonzero(use)
    c_use = cols[k]
    g0 = np.exp(shifts[0] * hm.dl) if g0 is None else np.where(np.isfinite(g0), g0, 1.0)
    halves = [(name, side) for name, side, m in (("approach", k < nh, n_pre), ("receding", k >= nh, n_post))
              if m * hm.dt >= st.min_s / 2]
    if st.tone == "approach":
        halves = halves[:1]
    elif st.tone in ("whole", "whole-z"):
        halves = [("whole", np.ones(len(k), bool))]
    bar = null.max() if st.tone == "whole" else -np.inf
    found = {name: 0 for name, _ in halves}
    tried = 0
    z_tone = []
    for f0 in st.inject_f0:
        r = hm.row(f0) + shifts[0, k]
        if r.min() < 0 or r.max() >= nrow:
            continue
        tried += 1
        alive = tone_survives(f0 * g0, hm.dt, hm.steady_s)[k]
        for name, side in halves:
            sel = side & alive
            t_inj = float(_scores(block_with_tone(hm, B[0], on, c_use[sel], r[sel], st.inject_db)[None],
                                  **search)[0][0])
            z_tone.append((t_inj - med) / sig)
            found[name] += z_tone[-1] >= st.z and t_inj > bar
    out["injected"] = ", ".join(f"{name} {n}/{tried}" for name, n in found.items())
    if detail:
        out["z_tone"] = z_tone
    if tried and halves and all(2 * n > tried for n in found.values()):
        out["verdict"] = UNHEARD
    else:
        out["why"] = "a test tone would not be found here"
    return out


def _scores(B, shifts, use, nh, ns, step, lo, hi, nf, harm, n_pre, n_post, half_ok):
    """heard_test's statistic for every block of B (blocks, L + 1, rows) at once: T[block], the best over site
    offsets, clock slips, parts (all, approach, receding) and rest pitches with their harmonics; and the best of
    block 0 as (value, offset, row, harmonics, part). The test tone calls it on its own on-time block, so a
    drawn tone is scored exactly like a real one."""
    nsl = 2 * ns // step + 1
    T = np.full(len(B), -np.inf, np.float32)
    best = (-np.inf, 0, 0, 0, "")                           # on-time: value, offset, row, harmonics, part
    done = set()
    for o in range(len(shifts)):
        key = shifts[o, use].tobytes()
        if key in done:                                     # a far aircraft: the offset changes nothing
            continue
        done.add(key)
        S = np.zeros((2, len(B), nsl, hi - lo), np.float32)
        for k1, k2, a, post in _runs(shifts[o], use, nh):
            S[int(post)] += B[:, k2 + 1: k2 + 2 + 2 * ns: step, lo + a: hi + a]
            S[int(post)] -= B[:, k1: k1 + 1 + 2 * ns: step, lo + a: hi + a]
        parts = [("all", S[0] + S[1], n_pre + n_post)]
        if half_ok:
            parts += [("approach", S[0], n_pre), ("receding", S[1], n_post)]
        for name, Sx, n in parts:
            v, r, h = _best(Sx, nf, harm, n)                # (blocks, slack)
            T = np.maximum(T, v.max(axis=1))
            j = int(v[0].argmax())
            if v[0, j] > best[0]:
                best = (float(v[0, j]), o, int(r[0, j]), int(h[0, j]), name)
    return T, best


def curve_shifts(hm, col_c, rec0, t_rx, g, st):
    """Row shifts and usable frames of the window around map column col_c, from reception times t_rx
    (offsets, n; UTC) and Doppler factors g (offsets, n) of a densified track. A frame is on the
    track only if every offset's curve covers it."""
    nh = int(round(st.half_s / hm.dt))
    t_rec = hm.t0 + (col_c - nh + np.arange(2 * nh + 1)) * hm.dt
    with np.errstate(invalid="ignore"):
        g = np.where((g > 0.5) & (g < 2.0), g, np.nan)               # a broadcast speed near or above sound: no curve
    gg = np.stack([np.interp(rec0 + t_rec, t_rx[o], g[o], left=np.nan, right=np.nan) for o in range(len(g))])
    on_track = np.isfinite(gg).all(axis=0)
    shifts = np.round(np.log(np.where(np.isfinite(gg), gg, 1.0)) / hm.dl).astype(int)
    return shifts, on_track, t_rec, gg[0]


def judge_track(hm, t, X, V, mics, rec0, heard_c, quiet, null_ok, st, detail=False, own=None):
    """The whole heard test for one pass: track samples (UTC t, ECEF X and V) and the spots to try
    (mics[0] the nominal one) -> heard_test's dict. The window is centred on heard_c, the recording
    second the closest approach is heard; only frames in `quiet` count. SKIPPED when the track covers
    less than st.min_s of the window (nothing to predict a curve from).

    Of the window, only the part where the aircraft is within st.near_ratio x its closest range is
    scored (but at least +-st.near_min_s): farther out its tone is more than 6 dB down, and those frames
    would add the recording's clutter and little of the aircraft. A 1 km pass at 55 m/s is scored over
    about +-30 s, a 3 km pass over the whole +-60 s.
    Wrong-time blocks also avoid every second in which this aircraft is within st.self_r of the spot:
    its own approach and departure tones would otherwise sit in its null and hide it. `own` lists the
    airframe's samples near the spot as (t, X) stretches, every piece and every stretch between holes
    (Tracks.own_stretches); default this pass's own track only. Its other passes are kept out of the null too."""
    near = np.abs(t - (rec0 + heard_c)) <= st.half_s + st.slack_s + 60.0       # the window plus sound delay
    if near.sum() < 3:
        return dict(verdict=SKIPPED, z=np.nan, f0=np.nan, part="", offset=0, usable_s=0.0, n_null=0,
                    why="track too short around the closest approach")
    tq, XV = densify(t[near], np.hstack([X, V])[near], hm.dt)
    t_rx, g, R = doppler_factor(tq, XV[:, :3], XV[:, 3:], mics)
    col_c = hm.col(heard_c)
    shifts, on_track, t_rec, g0 = curve_shifts(hm, col_c, rec0, t_rx, g, st)
    if on_track.sum() * hm.dt < st.min_s:
        return dict(verdict=SKIPPED, z=np.nan, f0=np.nan, part="", offset=0, usable_s=0.0, n_null=0,
                    why="track too short around the closest approach")
    r_win = np.interp(rec0 + t_rec, t_rx[0], R[0])
    close = (r_win <= st.near_ratio * R[0].min()) | (np.abs(t_rec - heard_c) <= st.near_min_s)
    tc = hm.t0 + hm.dt * np.arange(len(hm.ok))
    far = np.ones(len(tc), bool)
    for ts, Xs in [(t, X)] if own is None else own:           # each stretch alone: no range across a hole
        r = np.linalg.norm(Xs - mics[0], axis=1)
        far &= np.interp(tc, ts + r / C - rec0, r, left=np.inf, right=np.inf) > st.self_r
    return heard_test(hm, col_c, shifts, on_track & close & inside(t_rec, quiet), null_ok & far, st, detail, g0)


# ---- one spot -----------------------------------------------------------------------------------------

@dataclass
class Tracks:
    """Flight samples every few seconds in common.resample's layout: each piece's samples together and in
    time order. X is ECEF; src maps a piece to its airframe (cache row); radius is the piece's class
    radius (QUIET_R), the range inside which the aircraft is assumed loud enough to be heard."""
    t: np.ndarray
    X: np.ndarray
    gs: np.ndarray
    trk: np.ndarray
    h: np.ndarray
    fid: np.ndarray
    src: np.ndarray
    radius: np.ndarray
    first: np.ndarray = None

    def __post_init__(self):
        self.first = np.searchsorted(self.fid, np.arange(len(self.src) + 1))
        order = np.argsort(self.src, kind="stable")
        cut = np.flatnonzero(np.diff(self.src[order])) + 1
        self.pieces = {int(self.src[g[0]]): g for g in np.split(order, cut) if len(g)}   # airframe row -> pieces

    def runs(self, piece, i0, i1, pad=100, gap=6.0):
        """Sample ranges [a, b) of a piece around samples i0..i1, `pad` samples wider on both sides, cut at holes
        in time (samples above the height limit are not stored): one range per stretch without a hole."""
        a, b = max(int(self.first[piece]), i0 - pad), min(int(self.first[piece + 1]), i1 + pad + 1)
        cut = [a] + [int(x) for x in a + 1 + np.flatnonzero(np.diff(self.t[a:b]) > gap)] + [b]
        return list(pairwise(cut))

    def own_stretches(self, row, mic, t0, t1, reach, gap=6.0):
        """Every sample of airframe `row` (all its pieces) between UTC t0 and t1, on a piece that comes within `reach`
        of mic, as (t, X) stretches cut at holes in time: where judge_track's null must not look."""
        out = []
        for p in self.pieces.get(int(row), ()):
            a, b = int(self.first[p]), int(self.first[p + 1])
            a, b = a + int(np.searchsorted(self.t[a:b], t0)), a + int(np.searchsorted(self.t[a:b], t1, "right"))
            if b <= a or np.linalg.norm(self.X[a:b] - mic, axis=1).min() > reach:
                continue
            cut = [a] + [int(x) for x in a + 1 + np.flatnonzero(np.diff(self.t[a:b]) > gap)] + [b]
            out += [(self.t[u:v], self.X[u:v]) for u, v in pairwise(cut)]
        return out


def check_spot(tr, idx, mic, axes, rec0, rec_len, hm, quiet, null_ok, st, exempt=None, stop_at=1, radius=None):
    """The quiet check at one spot: every airframe in range in quiet time, closest first, with its verdict.

    idx      indices of the track samples near the spot (a ball query a little wider than the largest radius)
    mic      the spot, ECEF; axes = enu_axes there (for the site offsets and the aircraft's velocity)
    rec0     UTC of recording second 0 on this spot's clock
    exempt   {airframe row: [(event t_rec, tolerance s)]}: the search fly-overs' own aircraft
    stop_at  stop testing once this many airframes are UNHEARD (the spot is already rejected); None = test all
    radius   one radius for every class (the audit tool); default each piece's own
    Returns one dict per airframe: row, piece, r, heard, elev_deg, quiet_s, verdict ("" if not tested), z, f0, why,
    and passes (every pass tested or listed, closest first, each with the same fields).

    Every pass of an airframe counts, not only its closest: each local range minimum inside the radius whose
    closest approach is heard in quiet time, on any piece and any stretch of it between holes in the data (an
    aircraft flying circuits comes back, and the closest approach of the day is often not the pass that was
    heard or missed). Passes are tested closest first until one is UNHEARD. The airframe is UNHEARD if any pass
    is, else HEARD if any pass is, else MASKED if any is, else SKIPPED; its dict is that deciding pass (the
    closest one with the airframe's verdict). It still counts once against the spot.
    A pass whose closest approach is the first or last sample of its stretch of track (edge: a landing, or a
    hole in the coverage) is tested like any other, as PLAN_v3.2.md 4a keeps track-end minima: judge_track's
    coverage rule (st.min_s of curve on the track) decides whether enough of it is left. A pass is SKIPPED (no
    evidence) when the track around it is too short, when it is below the elevation floor, or when only the far
    end of a pass is in quiet time (then it is the airframe's only listed pass). The null of every pass avoids
    all of the airframe's samples near the spot (Tracks.own_stretches), not only this pass's stretch."""
    idx = np.asarray(idx, int)
    if idx.size == 0:
        return []
    r = np.linalg.norm(tr.X[idx] - mic, axis=1)
    heard = tr.t[idx] + r / C - rec0
    near = (heard > -10.0) & (heard < rec_len + 10.0)
    idx, r, fid = idx[near], r[near], tr.fid[idx[near]]
    cand = {}
    for p in np.unique(fid):
        m = fid == p
        row = int(tr.src[p])
        for a, b in tr.runs(p, int(idx[m].min()), int(idx[m].max())):
            if b - a < 2 or not ((idx[m] >= a) & (idx[m] < b)).any():
                continue
            for c in passes(tr.t[a:b], tr.X[a:b], mic, rec0, float(tr.radius[p]) if radius is None else radius,
                            quiet, (exempt or {}).get(row, ())):
                cand.setdefault(row, []).append(dict(c, row=row, piece=int(p), a=a, b=b))
    east, north, up = axes
    mics = mic + np.array([[e * east + n * north for e, n in st.offsets]]).reshape(-1, 3)
    airframes = []
    for lst in cand.values():
        counting = sorted((c for c in lst if not c["hidden"]), key=lambda c: c["r"])
        airframes.append(counting or [min(lst, key=lambda c: c["r"])])
    out, unheard = [], 0
    for lst in sorted(airframes, key=lambda lst: lst[0]["r"]):
        for c in lst:
            x = c.pop("x")
            c.update(elev_deg=float(np.degrees(np.arcsin(np.clip((x - mic) @ up / max(c["r"], 1.0), -1, 1)))),
                     verdict="", z=np.nan, f0=np.nan, why="")
        own = None
        if not (stop_at and unheard >= stop_at):
            for c in lst:
                a, b = c["a"], c["b"]
                if c["hidden"]:
                    c.update(verdict=SKIPPED, why="closest approach outside quiet time")
                elif st.min_elev_deg > 0 and c["elev_deg"] < st.min_elev_deg:
                    c.update(verdict=SKIPPED, why="below the elevation floor")
                else:
                    if own is None:                              # once per airframe, and only if it is judged
                        pad = st.self_r / C + 60.0                   # sound delay out to self_r, and a margin
                        own = tr.own_stretches(c["row"], mic, rec0 - pad, rec0 + rec_len + pad, st.self_r)
                    V = velocity(tr.t[a:b], tr.gs[a:b], tr.trk[a:b], tr.h[a:b], axes)
                    c.update(judge_track(hm, tr.t[a:b], tr.X[a:b], V, mics, rec0, c["heard"], quiet, null_ok, st,
                                         own=own))
                if c["verdict"] == UNHEARD:                      # the airframe is decided: one count against
                    break
        for c in lst:
            c.pop("a")
            c.pop("b")
        v = next((v for v in (UNHEARD, HEARD, MASKED, SKIPPED) if any(c["verdict"] == v for c in lst)), "")
        head = next((c for c in lst if c["verdict"] == v), lst[0])
        out.append(dict(head, passes=[dict(c) for c in lst]))
        unheard += v == UNHEARD
    return out


def pair_verdict(verdicts, min_unheard=1):
    """Counts of each verdict and whether the spot survives: fewer than min_unheard aircraft that were in
    range in quiet time, testable, and not heard."""
    n = {v: sum(1 for x in verdicts if x == v) for v in (HEARD, MASKED, SKIPPED, UNHEARD)}
    return n, n[UNHEARD] < min_unheard
