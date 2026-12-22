"""v3.2 PR-2: small helpers for the diagnostics sidecars (no imports from the pipeline).

The picker, step 2 and step 5 write what they tried and why into new files next to their outputs; no result
of theirs changes. These helpers do the counting, so it can be tested on synthetic numbers:
  work/NAME.candidates.json   (pick_events.py) every box tried: fit, sigmas, drop reasons, gated share, end slopes
  WORK/pairs_diag.json        (step 2) piece pairs whose valid crossings lie farther apart than step 4's grid reaches
  WORK/holdout_diag.json      (step 5) the power gate's criteria, every luck trial's best rms, range minima per piece
Every call that builds or writes a sidecar goes through guarded(): an error there is reported on stderr and the
step goes on, so a diagnostics bug can never stop a run or change what it writes.
"""
import math
import sys

import numpy as np

END_S = 10.0                    # s of trace at each end for the end slopes (choice: about a sixth of a GA pass)
END_MIN_PTS = 5                 # traced points an end needs for a slope (choice: a least-squares slope of fewer
                                # than 5 points at the picker's 0.2 s hop, under 1 s of trace, is mostly noise)
CELL_DEG = 0.002                # deg, step 2's diagnostics bin each pair's valid crossings into cells this size
                                # (choice: about 220 m north-south, so a cell centre is within about half of step
                                # 4's 400 m node step of every crossing it holds)
MAX_CELLS = 2_000_000           # cells step 2's diagnostics keep (choice: bounded memory on the busiest days; it
                                # holds at most about twice this, 36 B each, ~150 MB; past it the count stops and
                                # the file says "incomplete")


def guarded(what, fn, *args, **kw):
    """fn(*args, **kw), or None when it raises: no result depends on a sidecar, so a failure only prints one line
    on stderr ("diagnostics skipped: what: error") and the step carries on as v3.1 would."""
    try:
        return fn(*args, **kw)
    except Exception as e:                             # any bug in the diagnostics, never the step's own work
        print(f"  (diagnostics skipped: {what}: {type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return None


def clean(obj):
    """obj with every non-finite float (NaN, inf) as None and NumPy scalars and arrays as plain Python, so the file
    is strict JSON."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


# ---- picker ---------------------------------------------------------------------------------------------------

def read_trace_csv(path):
    """(t, f) of an afg trace CSV (comment and header lines skipped, as the picker counts its points)."""
    with open(path) as fh:
        rows = [ln.split(",")[:2] for ln in fh if ln[:1] not in "#t" and ln.strip()]
    a = np.array(rows, float).reshape(-1, 2)
    return a[:, 0], a[:, 1]


def _slope(t, f):
    t = t - t.mean()
    return float((t * (f - f.mean())).sum() / (t * t).sum())


def trace_end_slopes(t, f, model=None, span_s=END_S, min_pts=END_MIN_PTS):
    """The traced pitch's slope (Hz/s, least squares) over the first and over the last span_s of the trace, and the
    fitted curve's slope over the same points (model: t -> Hz). A trace that still falls steeply where it stops was
    likely cut at the box edge; one whose slope differs from the fit's at an end turned or changed power there.
    Returns {"start": {...}, "end": {...}}, each {t0, t1, n, slope_hz_s, fit_slope_hz_s} or None (too few points)."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    out = {}
    for side in ("start", "end"):
        if t.size < min_pts:
            out[side] = None
            continue
        sel = t <= t.min() + span_s if side == "start" else t >= t.max() - span_s
        ts, fs = t[sel], f[sel]
        if ts.size < min_pts or np.ptp(ts) <= 0:
            out[side] = None
            continue
        d = {"t0": float(ts.min()), "t1": float(ts.max()), "n": int(ts.size), "slope_hz_s": _slope(ts, fs),
             "fit_slope_hz_s": None}
        if model is not None:
            fm = np.asarray(model(ts), float)
            if np.all(np.isfinite(fm)):
                d["fit_slope_hz_s"] = _slope(ts, fm)
        out[side] = d
    return out


def gated_fraction(spec, t0, t1):
    """Share of the spectrogram's frames inside [t0, t1] that afg gated (speech, transients: zeroed before tracing);
    None when the spectrogram has no gate mask or no frame falls inside."""
    if spec is None or "gated" not in spec or "t" not in spec:
        return None
    t = np.asarray(spec["t"], float)
    g = np.asarray(spec["gated"], bool)
    if g.shape != t.shape:
        return None
    sel = (t >= t0) & (t <= t1)
    return float(g[sel].mean()) if sel.any() else None


def candidate_rows(tried, kept, replaced_by):
    """candidates.json's rows: each box the picker tried (dicts with "_e", its fit JSON or None when the fit failed,
    and "_why", the picker's own drop list) with its status: "failed" (no fit), "kept" (one of the final fly-overs,
    with its name E1, H1, ... once picked), "replaced" (kept, then replaced by the merged box replaced_by[id(e)]
    names) or "dropped" (with its reasons). kept: the final fly-overs (the same fit JSON objects)."""
    final = {id(k) for k in kept}
    out = []
    for c in tried:
        e = c.get("_e")
        d = {k: v for k, v in c.items() if not k.startswith("_")}
        if e is None:
            d["status"], d["drop"] = "failed", []
        else:
            d["drop"] = list(c.get("_why") or [])
            if id(e) in final:
                d["status"], d["name"] = "kept", e.get("_name")
            elif id(e) in replaced_by:
                d["status"], d["replaced_by"] = "replaced", replaced_by[id(e)]
            else:
                d["status"] = "dropped"
        out.append(d)
    return out


# ---- step 2 ---------------------------------------------------------------------------------------------------

def _reduce(rows, n, tmin, tmax):
    u, inv = np.unique(rows, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    lo, hi = np.full(len(u), np.inf), np.full(len(u), -np.inf)
    np.minimum.at(lo, inv, tmin)
    np.maximum.at(hi, inv, tmax)
    u = u.astype(np.int32) if np.abs(u).max(initial=0) < 2 ** 31 else u    # half the memory when it fits
    return u, np.bincount(inv, weights=n, minlength=len(u)).astype(np.int64), lo, hi


class CrossingCells:
    """Step 2's valid crossings as they come, binned per piece pair into CELL_DEG cells (count, earliest and latest
    time of plane A's sample per cell), so the memory grows with the cells, not the crossings, and stops at
    max_cells (then incomplete is True). arrays() -> (fa, fb, lat, lon, n, tmin, tmax), lat/lon the cell centres."""

    def __init__(self, cell_deg=CELL_DEG, max_cells=MAX_CELLS, compact_at=1_000_000):
        self.cell, self.max_cells, self.compact_at = cell_deg, max_cells, compact_at
        self.parts, self.rows, self.last, self.incomplete = [], 0, 0, False

    def add(self, fa, fb, lat, lon, t):
        """Bin one chunk's crossings; True (guarded() gives None when this raises)."""
        if self.incomplete or len(fa) == 0:
            return True
        q = np.column_stack([np.asarray(fa, np.int64), np.asarray(fb, np.int64),
                             np.round(np.asarray(lat, float) / self.cell).astype(np.int64),
                             np.round(np.asarray(lon, float) / self.cell).astype(np.int64)])
        t = np.asarray(t, float)
        self.parts.append(_reduce(q, np.ones(len(q)), t, t))
        self.rows += len(self.parts[-1][0])
        if self.rows >= max(self.compact_at, 2 * self.last):    # merge the chunks' cells now and then
            self._compact()
            self.incomplete = self.rows > self.max_cells
        return True

    def _compact(self):
        if len(self.parts) > 1:
            self.parts = [_reduce(*[np.concatenate([p[k] for p in self.parts]) for k in range(4)])]
        self.rows = self.last = len(self.parts[0][0]) if self.parts else 0

    def arrays(self):
        self._compact()
        if not self.parts:
            z = np.zeros(0)
            return np.zeros(0, np.int64), np.zeros(0, np.int64), z, z, np.zeros(0, np.int64), z, z
        q, n, lo, hi = self.parts[0]
        return (q[:, 0].astype(np.int64), q[:, 1].astype(np.int64), q[:, 2] * self.cell, q[:, 3] * self.cell,
                n, lo, hi)


def far_crossings(fa, fb, lat, lon, keys, best_lat, best_lon, reach, t=None, best_t=None, n=None, t_hi=None,
                  axis_e=None, axis_n=None, reach_across=None):
    """Piece pairs with valid crossings outside the part of the map step 4 scores around the one step 2 keeps (its
    lowest-cost crossing, the centre of step 4's grid): a spot the grid does not reach. That part is a rectangle
    about the kept spot, reach (m) either way along axis (axis_e, axis_n; default east) and reach_across across it
    (default reach): for a crossing pair, step 4's square +-1.6 km grid; for a strip, its band along the strip.
    reach, axis_e, axis_n, reach_across are per kept pair (arrays) or one number. One meeting of two planes smears
    its valid crossings over a few km (the gap and steepness windows), so t (plane A's sample time of each crossing,
    t_hi the latest when a crossing stands for several, as CrossingCells' cells do) and best_t (the kept one's) also
    give how far apart in time the outside crossings are: minutes mean another meeting.
    fa, fb, lat, lon: the valid crossings (pieces and spot), n how many each stands for (default 1); keys (k, 2):
    the kept pairs, with their kept spots best_lat, best_lon. Returns (crossings per kept pair, farthest crossing
    from the kept one in m, any crossing outside the rectangle, largest |t - best_t| in s among those outside;
    0 where none or no times), each of length k."""
    keys = np.asarray(keys, np.int64).reshape(-1, 2)
    k_ = len(keys)
    count, far, out, far_dt = np.zeros(k_, np.int64), np.zeros(k_), np.zeros(k_, bool), np.zeros(k_)
    fa, fb = np.asarray(fa, np.int64), np.asarray(fb, np.int64)
    if k_ == 0 or fa.size == 0:
        return count, far, out, far_dt
    per = lambda x, d: np.broadcast_to(np.asarray(d if x is None else x, float), (k_,))
    reach = per(reach, 0.0)
    ue, un = per(axis_e, 1.0), per(axis_n, 0.0)
    across = per(reach_across, 0.0) if reach_across is not None else reach
    kc = (keys[:, 0] << 32) | keys[:, 1]
    order = np.argsort(kc, kind="stable")
    kc_sorted = kc[order]
    xc = (fa << 32) | fb
    pos = np.clip(np.searchsorted(kc_sorted, xc), 0, k_ - 1)
    hit = kc_sorted[pos] == xc                         # every valid crossing belongs to a kept pair; guard anyway
    k = order[pos[hit]]
    blat, blon = np.asarray(best_lat, float)[k], np.asarray(best_lon, float)[k]
    la, lo = np.asarray(lat, float)[hit], np.asarray(lon, float)[hit]
    # equirectangular east/north offsets: exact enough at the 1-10 km this counts
    dn = np.radians(la - blat) * 6371000.0
    de = np.radians(lo - blon) * 6371000.0 * np.cos(np.radians(0.5 * (la + blat)))
    d = np.hypot(dn, de)
    along, side = de * ue[k] + dn * un[k], de * un[k] - dn * ue[k]   # step 4's strip axes (step4_score.py)
    o = (np.abs(along) > reach[k]) | (np.abs(side) > across[k])
    np.add.at(count, k, 1 if n is None else np.asarray(n, np.int64)[hit])
    np.maximum.at(far, k, d)
    np.logical_or.at(out, k, o)
    if t is not None and best_t is not None:
        bt = np.asarray(best_t, float)[k]
        dt = np.abs(np.asarray(t, float)[hit] - bt)
        if t_hi is not None:                           # |t - c| is largest at an end of [t, t_hi]
            dt = np.maximum(dt, np.abs(np.asarray(t_hi, float)[hit] - bt))
        np.maximum.at(far_dt, k, np.where(o, dt, 0.0))
    return count, far, out, far_dt


# ---- step 5 ---------------------------------------------------------------------------------------------------

def range_minima(X, fid, idx, d0, o):
    """Which of the samples idx (indices into X, sorted or not) are local minima of the range to o along their own
    piece: no farther than the previous sample and nearer than the next, as afg's cpa_events counts them. d0: their
    ranges. Samples of a piece are consecutive in X (common.resample). Returns (is_min, edge), edge = the minimum is
    a piece's first or last sample (a track end)."""
    X, fid = np.asarray(X, float), np.asarray(fid)
    idx = np.asarray(idx, np.int64)
    d0 = np.asarray(d0, float)
    n = len(fid)
    hp = (idx > 0) & (fid[np.maximum(idx - 1, 0)] == fid[idx])
    hn = (idx < n - 1) & (fid[np.minimum(idx + 1, n - 1)] == fid[idx])
    dp = np.where(hp, np.linalg.norm(X[np.maximum(idx - 1, 0)] - o, axis=1), np.inf)
    dn = np.where(hn, np.linalg.norm(X[np.minimum(idx + 1, n - 1)] - o, axis=1), np.inf)
    is_min = (d0 <= dp) & (d0 < dn)
    return is_min, is_min & ~(hp & hn)


def minima_per_piece(pieces, is_min, edge, in_window, speed_ok):
    """Per piece, its range minima inside the window: [piece, minima, at a track end, at a speed step 5 matches].
    Only pieces with at least one minimum in the window, sorted by piece."""
    pieces = np.asarray(pieces, np.int64)
    m = np.asarray(is_min, bool) & np.asarray(in_window, bool)
    if not m.any():
        return []
    p = pieces[m]
    e, s = np.asarray(edge, bool)[m], np.asarray(speed_ok, bool)[m]
    u, inv = np.unique(p, return_inverse=True)
    n_min = np.bincount(inv, minlength=u.size)
    n_edge = np.bincount(inv, weights=e, minlength=u.size).astype(int)
    n_spd = np.bincount(inv, weights=s, minlength=u.size).astype(int)
    return [[int(a), int(b), int(c), int(d)] for a, b, c, d in zip(u, n_min, n_edge, n_spd)]


def gate_label(why):
    """One word for power_gate_why's result: 'short' (too few ADS-B samples each side), 'vz', 'speed', 'vz+speed' or
    'closed'; None when no track piece was checked."""
    if not why or "samples_ok" not in why:          # no piece, or none whose curve could be compared
        return None
    if not why["samples_ok"]:
        return "short"
    return "+".join(k for k, x in (("vz", why["vz_open"]), ("speed", why["speed_open"])) if x) or "closed"


def gate_summary(conf_rows):
    """Counts over the confirmations (rows of holdout_diag's 'checks' with ok true): which criterion opened the
    best piece's gate, how many used a pitch step, and how many would not confirm without the gate's speed
    criterion (4e's candidate: "ok_without_speed" false, the best rms over all the plane's pieces with a pitch step
    only where the climb-rate criterion opens the gate)."""
    out = {"confirmations": 0, "timing_only": 0, "closed": 0, "short": 0, "vz": 0, "speed": 0, "vz+speed": 0,
           "no_track": 0, "with_pitch_step": 0, "only_by_speed_gate": 0}
    for c in conf_rows:
        if not c["ok"]:
            continue
        out["confirmations"] += 1
        if c["rms_hz"] is None and c.get("timing_only"):
            out["timing_only"] += 1
            continue
        g = c.get("gate")
        out[g if g in out else "no_track"] += 1
        if c.get("pitch_step"):
            out["with_pitch_step"] += 1
        if c.get("ok_without_speed") is False:
            out["only_by_speed_gate"] += 1
    return out
