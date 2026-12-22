"""The physical join of traced pieces of one pass (v3.3 PR-A: moved unchanged out of kt_measure.py, mode K's PR-5d).

Mode K is parked (PARKED_MODE_K.md); these functions are not. The v3.3 picker (PLAN_v3.3 PR-B, B3) replaces the picker's
"touching boxes" union (MERGE_GAP) with them, and the parked kt_measure.py imports them from here. Nothing here
changed in the move: the same rule, the same numbers (settings K_MERGE_*, K_MIN_NEFF), the same logged fields.

  join_check(...)   may one traced piece follow a chain of pieces of one pass? (the rule and its numbers: below)
  chains(pieces)    chain every piece, in time order, by join_check
  own_window(t, f)  afg's search windows of one piece on its own (None when it is too short to say anything)
  write_trace, read_points   an afg trace CSV, written and read
  trace_corr, trace_win_s    afg fit's corr_factor and the analysis window, from a trace file's header

The join rule (PLAN_v3.2 PR-5d, as kt_measure.py documented it): a piece joins the chain before it when, against the
next piece that starts after the chain's last piece starts and ends after it ends (a piece inside another's time span
is another line, a harmonic or another plane):
  - the last piece is cut where the next one starts; what is left ends at (t_a, f_a), the next starts at (t_b, f_b);
  - the next piece starts below the last one's end, within afg detect's rise tolerance: f_b <= f_a + max(3 Hz, 3 %);
  - the jump is no more than the ridge's own limit: |f_a - f_b| <= 10 Hz/s x gap + 2 Hz;
  - the joint curve puts the whole gap where |u| <= 1 (u = v (t - t_cpa) / d), or the gap is a transient gate's hole;
  - one pass, not two planes: the joint curve lies inside each piece's own afg search windows;
  - the chain's total fall is at most 2 v / (c + v) at the top of the joint curve's afg speed window.
Of the later pieces that pass, the one with the smallest gap joins (ties: the smallest jump).

No I/O at import (like settings.py): afg's folder is put on sys.path, as pick_events.py does.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_AFG = Path(__file__).resolve().parents[3] / "audio-flyover-geolocation/skills/en/audio-flyover-geolocation/scripts"
if str(_AFG) not in sys.path:
    sys.path.insert(0, str(_AFG))
from afg import physics

from settings import (
    K_MERGE_JUMP_HZ,
    K_MERGE_JUMP_HZ_S,
    K_MERGE_RISE_HZ,
    K_MERGE_RISE_REL,
    K_MERGE_SMOOTH_S,
    K_MERGE_U,
    K_MIN_NEFF,
    C,
)


def trace_corr(csv):
    """afg fit's corr_factor for a trace file: sqrt(window / hop) from its header (afg_cli._trace_meta)."""
    import afg_cli  # afg's command line: its trace-header reader
    meta = afg_cli._trace_meta(csv)
    return math.sqrt(float(meta.get("win_s", 1.0)) / float(meta.get("hop_s", 1.0)))


def trace_win_s(csv):
    """The analysis window (s) of a trace file, from its header (afg_cli._trace_meta); None when it is not there."""
    import afg_cli
    w = afg_cli._trace_meta(csv).get("win_s")
    return float(w) if w is not None else None


def own_window(t, f, corr=1.0, c=C):
    """afg's search windows of one piece on its own: physics.search_constraints of fit_linear over its points (the
    same corr as afg fit). None when the piece is too short to say anything: the fit fails, is not finite, or has
    n_eff below K_MIN_NEFF (K's admission bar)."""
    try:
        fit = physics.fit_linear(np.asarray(t, float), np.asarray(f, float), c=c, corr_factor=corr)
    except Exception:                            # too few points, or a degenerate piece: no constraint
        return None
    vals = [fit.get(k) for k in ("v", "d", "t_cpa_rx")]
    n_eff = fit.get("n_eff")
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vals) or not (
            isinstance(n_eff, (int, float)) and math.isfinite(n_eff) and n_eff >= K_MIN_NEFF):
        return None
    return physics.search_constraints(fit)


def join_check(chain_t, chain_f, a_t, a_f, b_t, b_f, corr=1.0, c=C, gated=None, win_s=None, windows=None):
    """May piece b (times b_t, pitches b_f, time order) follow a chain whose points are (chain_t, chain_f) and whose
    last piece is a (a_t, a_f)? Returns (ok, info, keep): info the numbers and the reasons it failed (info["why"]),
    keep the mask of the chain's points that stay (a's points from b's first point on are cut).
    gated(t0, t1): the share of gated frames in the gap (None when unknown); win_s: the trace's analysis window (s):
    a gap whose ungated frames add up to no more than win_s is a gate's hole, allowed outside |u| <= 1.
    windows: own_window of each earlier piece of the chain (None entries give no constraint; default: a's own,
    computed here); b's own window is always computed. The joint curve must lie inside every one."""
    tb = float(b_t[0])
    keep = chain_t < tb
    a_keep = a_t < tb
    info = {"why": []}
    if not a_keep.any() or keep.sum() < 2:
        info["why"].append("the next piece starts before the last one's first point")
        return False, info, keep
    ta, fa = float(a_t[a_keep][-1]), float(a_f[a_keep][-1])
    fb = float(b_f[0])
    gap = tb - ta
    tol = max(K_MERGE_RISE_HZ, K_MERGE_RISE_REL * fa)
    jump_max = K_MERGE_JUMP_HZ_S * gap + K_MERGE_JUMP_HZ
    info.update(t_end=ta, f_end=fa, t_start=tb, f_start=fb, gap_s=gap, rise_hz=fb - fa, rise_tol_hz=tol,
                jump_hz=abs(fa - fb), jump_max_hz=jump_max, cut_points=int((~keep).sum()))
    if fb > fa + tol:
        info["why"].append(f"starts {fb - fa:.1f} Hz above the last piece's end (tolerance {tol:.1f} Hz)")
    if abs(fa - fb) > jump_max:
        info["why"].append(f"jump {abs(fa - fb):.1f} Hz > {jump_max:.1f} Hz over a {gap:.1f} s gap")
    t = np.concatenate([chain_t[keep], b_t])
    f = np.concatenate([chain_f[keep], b_f])
    try:
        fit = physics.fit_linear(t, f, c=c, corr_factor=corr)
    except Exception as e:                       # any failure of the joint fit refuses the join
        info["why"].append(f"joint fit failed: {type(e).__name__}")
        return False, info, keep
    v, d, tc = float(fit["v"]), float(fit["d"]), float(fit["t_cpa_rx"])
    u_a, u_b = v * (ta - tc) / d, v * (tb - tc) / d
    vv = float(physics.search_constraints(fit)["v_max"])   # afg's speed window top: v + max(3 sigma, 20 %) + 4 %
    f_first = float(np.median(f[t <= t[0] + K_MERGE_SMOOTH_S]))
    f_last = float(np.median(f[t >= t[-1] - K_MERGE_SMOOTH_S]))
    fall, fall_max = (f_first - f_last) / f_first, 2 * vv / (c + vv)
    share = gated(ta, tb) if gated else None
    ungated = None if share is None else (1.0 - share) * gap
    gate_hole = ungated is not None and win_s is not None and ungated <= win_s
    info.update(joint={"v": v, "d": d, "t_cpa_rx": tc, "sigma_v": float(fit["sigma"]["v"]), "v_max": vv,
                       "f0": float(fit["f0"])}, u_end=u_a,
                u_start=u_b, fall=fall, fall_max=fall_max, gated_share=share, ungated_s=ungated, win_s=win_s,
                gate_hole=bool(gate_hole))
    if not (abs(u_a) <= K_MERGE_U and abs(u_b) <= K_MERGE_U) and not gate_hole:
        info["why"].append(f"gap at u {u_a:+.2f}..{u_b:+.2f}, outside |u| <= {K_MERGE_U:g}, and not a gate's hole"
                           + ("" if ungated is None else f" ({ungated:.1f} s ungated > window {win_s} s)"))
    k = v * v / d
    wins = list(windows) if windows is not None else [own_window(a_t[a_keep], a_f[a_keep], corr, c)]
    wins.append(own_window(b_t, b_f, corr, c))
    outside = []
    for j, w in enumerate(wins):
        if w is None:
            continue
        name = "the next piece" if j == len(wins) - 1 else f"earlier piece {j + 1}"
        if not w["v_min"] <= v <= w["v_max"]:
            outside.append(f"v {v:.0f} m/s outside {name}'s window {w['v_min']:.0f}-{w['v_max']:.0f}")
        if not w["k_min"] <= k <= w["k_max"]:
            outside.append(f"k {k:.2f} outside {name}'s window {w['k_min']:.2f}-{w['k_max']:.2f}")
        if not abs(tc - w["t_rec"]) <= w["t_tol"]:
            outside.append(f"t_cpa {tc:.1f} s outside {name}'s {w['t_rec']:.1f} +- {w['t_tol']:.1f} s")
    info["own_windows"] = [None if w is None else {x: float(w[x]) for x in ("v_min", "v_max", "k_min", "k_max",
                                                                            "t_rec", "t_tol")} for w in wins]
    if outside:
        info["why"].append("not one pass: the joint curve is " + "; ".join(outside))
    if fall > fall_max:
        info["why"].append(f"falls {fall * 100:.1f} % > {fall_max * 100:.1f} % (2v/(c+v) at the top of afg's speed "
                           f"window, {vv:.0f} m/s)")
    return not info["why"], info, keep


def chains(pieces, corr=1.0, c=C, gated=None, win_s=None):
    """Chain the traced pieces (dicts with "tag", "t", "f" and optionally "s", the snr: time order within each) by
    join_check, in time order. Returns (chains, joins): chains a list of (tags, t, f, s) in time order, one per chain
    (a single piece is a chain of one), with the chain's points as join_check cut them; joins every pair tested,
    with its numbers. Every candidate (a later piece that starts after the chain's last piece starts and ends after
    it ends) is tested; of those that pass, the smallest gap joins (ties: the smallest jump)."""
    order = sorted(pieces, key=lambda p: (float(p["t"][0]), float(p["t"][-1])))
    used, out, joins = set(), [], []
    snr = lambda q: np.asarray(q["s"], float) if q.get("s") is not None else np.zeros(len(q["t"]))
    own = {}

    def window(q):
        if q["tag"] not in own:
            own[q["tag"]] = own_window(q["t"], q["f"], corr, c)
        return own[q["tag"]]
    for p in order:
        if p["tag"] in used:
            continue
        used.add(p["tag"])
        tags, t, f, s, last = [p["tag"]], np.asarray(p["t"], float), np.asarray(p["f"], float), snr(p), p
        members = [p]
        while True:
            nxt = [q for q in order if q["tag"] not in used and q["t"][0] > last["t"][0] and q["t"][-1] > last["t"][-1]]
            best = None
            for q in nxt:
                wins = [window(m) for m in members[:-1]] + [None]      # the last piece's own window: its cut points
                lt, lf = np.asarray(last["t"], float), np.asarray(last["f"], float)
                cut = lt < float(q["t"][0])
                wins[-1] = own_window(lt[cut], lf[cut], corr, c) if cut.sum() >= 3 else None
                ok, info, keep = join_check(t, f, lt, lf, np.asarray(q["t"], float), np.asarray(q["f"], float), corr,
                                            c, gated, win_s, wins)
                joins.append({"after": "+".join(tags), "piece": q["tag"], "joined": False, **info})
                if ok and (best is None or (info["gap_s"], info["jump_hz"]) < (best[1]["gap_s"], best[1]["jump_hz"])):
                    best = (q, info, keep, len(joins) - 1)
            if best is None:
                break
            q, info, keep, j = best
            joins[j]["joined"] = True
            t = np.concatenate([t[keep], np.asarray(q["t"], float)])
            f = np.concatenate([f[keep], np.asarray(q["f"], float)])
            s = np.concatenate([s[keep], snr(q)])
            tags.append(q["tag"])
            members.append(q)
            used.add(q["tag"])
            last = q
        out.append((tags, t, f, s))
    return out, joins


def write_trace(path, header, t, f, snr):
    """A trace CSV as afg trace writes it (its comment line, header, one row per point)."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(header if header.endswith("\n") else header + "\n")
        fh.write("t,f,snr_db\n")
        for row in zip(t, f, snr):
            fh.write("{:.3f},{:.4f},{:.2f}\n".format(*row))


def read_points(csv):
    """(t, f, snr) of an afg trace CSV, in time order."""
    with open(csv) as fh:
        rows = [ln.strip().split(",")[:3] for ln in fh if ln[:1] not in "#t" and ln.strip()]
    a = np.array(rows, float).reshape(-1, 3)
    a = a[np.argsort(a[:, 0], kind="stable")]
    return a[:, 0], a[:, 1], a[:, 2]
