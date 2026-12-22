"""PARKED (v3.3 PR-A, PARKED_MODE_K.md): mode K is documentation, not practice, until the user says otherwise; nothing
runs this file. The physical join (join_check, chains, own_window) moved unchanged to us/pieces.py.

v3.2 mode K, the picker in K only (PLAN_v3.2 PR-5 "Picker, in K only", PR-5d): K's own measurement of the
picker's boxes. Mode A keeps v3.1's picker by rule; nothing here changes a file the picker or mode A writes.

The mode-A picker (pick_events.py) traces each of its MAX_TRY strongest falling boxes on afg's steady-tone view and
merges two boxes only when they touch (MERGE_GAP). For mode K this script measures the same boxes again (the same
order and tags c1, c2, ...), into the K run's tag folder (WALK_DATA/us/<recording>/K-<hash>/measure/):
  1. Plain re-trace. afg trace --steady 20 --plain-corridor: the first pass finds the curve on the steady view (as
     the picker), the second, model-guided corridor pass runs on the plain spectrogram. The steady view removes
     the flat approach and departure of a pass (afg remove_steady: "not for measuring speed from the asymptotes"),
     so the plain corridor gives the fit its asymptotes back. afg fit as the picker's; no new fit and no new sigma
     inflation (afg's own window floors stay: PLAN_v3.2 PR-5).
  2. Physical merge, in place of MERGE_GAP. The traced pieces in time order (by their first point); a piece joins
     the chain before it when, against the next piece that starts after the chain's last piece starts and ends
     after it ends (a piece inside another's time span is another line, a harmonic or another plane):
       - the last piece is cut where the next one starts (box padding can make traces overlap); what is left ends at
         (t_a, f_a), the next piece starts at (t_b, f_b), the gap is t_b - t_a > 0;
       - the next piece starts below the last one's end, within afg detect's own rise tolerance:
         f_b <= f_a + max(3 Hz, 3 % of f_a);
       - the jump is no more than the ridge's own limit: |f_a - f_b| <= 10 Hz/s x gap + 2 Hz;
       - the joint curve (afg physics.fit_linear over the chain's points and the next piece's) puts the whole gap
         where |u| <= 1, u = v (t - t_cpa) / d: the steep middle, where a 1 s window smears the sweep; or the gap is
         a transient gate's hole: its frames that afg did not gate add up to no more than one analysis window (the
         trace header's win_s: the smear one window leaves beside a gated stretch);
       - one pass, not two planes (5d review): the joint curve lies inside each piece's own afg search windows,
         physics.search_constraints of that piece's own fit (fit_linear, same corr): joint v in [v_min, v_max], joint
         k = v^2/d in [k_min, k_max], joint t_cpa within t_rec +- t_tol. These are afg's floored windows, no new
         number; a piece whose own fit fails or has n_eff < K_MIN_NEFF (8, K's admission bar) gives no constraint.
         The fall and |u| tests are judged on the joint fit itself, so alone they could not refuse two planes;
       - the chain's total fall (the median pitch of its first 5 s to that of its last 5 s, afg detect's 5 s ridge
         smoothing, as a share of the first) is at most 2 v / (c + v), the most a straight pass can fall, with v the
         top of the joint curve's afg speed window (search_constraints' v_max: v + max(3 sigma_v, 20 %) + 4 %, afg's
         own floors, no new inflation: a real engine's pitch wanders by a fraction of a percent). This bound is
         judged on the joint fit, so it rarely binds (a fitted curve falls less than 2v/(c+v) by construction); the
         per-piece window test above is the one that separates two planes.
     Every later piece that starts after the chain's last piece starts and ends after it ends is tried (in time
     order, each logged); of those that pass, the one with the smallest gap joins (ties: the smallest jump), so a
     foreign line overlapping the end of the pass cannot block its true continuation. A chain of two or more is one
     measurement: its pieces' points (each cut as above) in one trace file, fitted by afg fit; it replaces its
     pieces when that fit is admitted (kt_fits.admit_reasons), else the pieces stay apart (logged).
Output: measure/NAME.<tag>.csv/.json (each box, and each merged chain "c3+c1" in time order) and
measure/measure_k.json: every row (status measured, failed, merged or replaced), what the picker did with the
same boxes (candidates.json: picker_status, and picker_kept, the kept fits its boxes meet), the admission and seed
reasons (kt_fits: "admit" and "seed_why", empty lists when the fit is admitted / seeds), and every join tested with
its numbers. kt_seed.py reads it (kt_fits.load_fits, measured=). With no
boxes.json (a hand-written config) it writes rows: null, and K reads the picker's candidates.json as before (PR-5b).
Mode K only.
    INPUTS=inputs.json RECORDING=... python kt_measure.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # v3.3 PR-A, parked: the walkthrough's modules (us/)

import pick_events
from pieces import chains, read_points, write_trace
from pieces import trace_corr as _corr
from pieces import trace_win_s as _win_s

from diagnostics import clean, gated_fraction
from kt_fits import MEASURE_FILE, admit_reasons, measure_dir, read_candidates, seed_reasons
from settings import (
    K_MERGE_JUMP_HZ,
    K_MERGE_JUMP_HZ_S,
    K_MERGE_RISE_HZ,
    K_MERGE_RISE_REL,
    K_MERGE_U,
    K_TRACE_STEADY,
    MAX_TRY,
    C,
)

RULE = ("each of the picker's falling boxes (its MAX_TRY strongest, its tags) traced by afg trace --steady "
        f"{K_TRACE_STEADY:g} --plain-corridor (pass 2 on the plain spectrogram) and fitted by afg fit; consecutive "
        "pieces in time order joined when the later one starts below the earlier one's end within max("
        f"{K_MERGE_RISE_HZ:g} Hz, {K_MERGE_RISE_REL * 100:g} %), the jump is at most {K_MERGE_JUMP_HZ_S:g} Hz/s x "
        f"gap + {K_MERGE_JUMP_HZ:g} Hz, the gap lies where the joint curve's |u| <= {K_MERGE_U:g}, and the total "
        "fall is at most 2v/(c+v) at the top of afg's speed window; a chain replaces its pieces when its afg fit is "
        "admitted")


def falling_boxes(boxes):
    """The picker's falling boxes in its order and with its tags (pick_events.main: strongest first, the MAX_TRY
    strongest descending ones, c1, c2, ...)."""
    boxes = sorted(boxes, key=lambda e: -e["score_z"])
    desc = [b for b in boxes if b["trend"] == "descending"][:MAX_TRY]
    return [dict(b, tag=f"c{i + 1}") for i, b in enumerate(desc)]


def _points(csv):
    with open(csv) as fh:
        return sum(1 for ln in fh if ln[:1] not in "#t" and ln.strip())


def fit_row(row, csv, js, tag, afg=None):
    """afg fit on a trace file into row (fit, implausible, notes, points, admission and seed reasons)."""
    afg = afg or pick_events.afg
    afg("fit", csv, "--out", js, "--name", tag)
    e = json.loads(Path(js).read_text())
    f = e["fit"]
    row.update(fit=f, fit_json=str(js), implausible=e.get("implausible"), notes=e.get("notes"),
               residual_share=f["rms_hz"] / f["f0"] if f.get("f0") else None)
    row["admit"] = admit_reasons(f, row["points"])
    row["seed_why"] = seed_reasons(f) if all(isinstance(f.get(k), (int, float)) and math.isfinite(f[k])
                                         for k in ("v", "d")) else ["not finite"]
    return row


def measure_box(b, work, name, spec, afg=None):
    """Trace one box with the plain re-trace and fit it: a row (status "measured", or "failed" with the error;
    trace_csv/points when the trace ran, even if the fit then failed)."""
    afg = afg or pick_events.afg
    tag = b["tag"]
    csv, js = Path(work) / f"{name}.{tag}.csv", Path(work) / f"{name}.{tag}.json"
    row = {"tag": tag, "parts": [tag], "score_z": float(b["score_z"]),
           "box": {k: b[k] for k in ("t0", "t1", "core_t0", "core_t1", "fmin", "fmax", "score_z") if k in b},
           "status": "failed", "error": None}
    try:
        afg("trace", spec, "--steady", K_TRACE_STEADY, "--plain-corridor", "--out", csv, "--t0", b["t0"], "--t1",
            b["t1"], "--fmin", b["fmin"], "--fmax", b["fmax"])
    except RuntimeError as e:
        row["error"] = str(e).splitlines()[-1][:400]
        return row
    row.update(trace_csv=str(csv), points=_points(csv))
    try:
        fit_row(row, csv, js, tag, afg)
        row["status"] = "measured"
    except RuntimeError as e:
        row["error"] = str(e).splitlines()[-1][:400]
    return row


def picker_notes(rows, cands):
    """What the picker did with each row's boxes (candidates.json): picker_status of a single box's own row, and
    picker_kept, the kept fits (name, or tag before the pick was finished) whose boxes meet the row's."""
    by_tag = {r.get("tag"): r for r in cands}
    kept = [(set(str(r["tag"]).split("+")), r.get("name") or r["tag"]) for r in cands if r.get("status") == "kept"]
    for row in rows:
        own = by_tag.get(row["tag"])
        if own is not None:
            row["picker_status"] = own.get("status")
            row["picker_drop"] = own.get("drop")
        parts = set(row["parts"])
        row["picker_kept"] = [n for ps, n in kept if ps & parts]


def measure(falling, work, name, spec, cands=(), afg=None, spec_obj=None):
    """Every falling box measured, then chained and merged: (rows, joins, merges). spec: the spectrogram's path;
    spec_obj: the loaded spectrogram, for the gap's gated share (logged only)."""
    work = Path(work)
    rows = [measure_box(b, work, name, spec, afg) for b in falling]
    pieces = []
    for r in rows:
        if r.get("points"):
            t, f, s = read_points(r["trace_csv"])
            pieces.append({"tag": r["tag"], "t": t, "f": f, "s": s})
    src = next((r["trace_csv"] for r in rows if r.get("points")), None)     # the first box that traced (5d review:
    corr = _corr(src) if src else 1.0                                       # the strongest one's trace may fail)
    win = _win_s(src) if src else None
    gated = (lambda a, b: gated_fraction(spec_obj, a, b)) if spec_obj is not None else None
    found, joins = chains(pieces, corr, C, gated, win)
    by_tag = {r["tag"]: r for r in rows}
    merges = []
    for tags, t, f, s in found:
        if len(tags) < 2:
            continue
        tag = "+".join(tags)
        csv, js = work / f"{name}.{tag}.csv", work / f"{name}.{tag}.json"
        with open(by_tag[tags[0]]["trace_csv"]) as fh:
            header = fh.readline()
        write_trace(csv, header, t, f, s)             # the pieces' points, each cut where the next one starts
        parts = [by_tag[tg] for tg in tags]
        m = {"tag": tag, "parts": list(tags), "score_z": max(p["score_z"] for p in parts), "status": "merged",
             "error": None, "trace_csv": str(csv), "points": int(len(t)),
             "box": {"t0": min(p["box"]["t0"] for p in parts), "t1": max(p["box"]["t1"] for p in parts)}}
        try:
            fit_row(m, csv, js, tag, afg)
        except RuntimeError as e:
            m["error"] = str(e).splitlines()[-1][:400]
        ok = m.get("fit") is not None and not m.get("admit")
        merges.append({"tag": tag, "parts": list(tags), "used": ok,
                       "why": [] if ok else (m.get("admit") or [m.get("error") or "fit failed"])})
        if ok:
            for p in parts:
                p["status"], p["replaced_by"] = "replaced", tag
            rows.append(m)
    index = {r["tag"]: i for i, r in enumerate(rows) if r["status"] != "merged"}
    rows.sort(key=lambda r: (min(index[p] for p in r["parts"]), r["status"] != "merged"))
    picker_notes(rows, cands)
    return rows, joins, merges


def main():
    from common import DATA, NAME, REC, REPO, RUN, SPEC, write_json

    if RUN is None or RUN["mode"] != "K":
        raise SystemExit("kt_measure.py is mode K's (v3.2.1: the fallback when the picker stops): set INPUTS to an "
                         "inputs.json with tol_s <= 15 s, and INPUTS_MODE=K when the recording has a config.json")
    t0 = time.time()
    out_dir = measure_dir(DATA, NAME, RUN["tag"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pick_work = REPO / "work"
    boxes_p = pick_work / f"{NAME}.boxes.json"
    doc = {"name": NAME, "spec": str(SPEC), "boxes": str(boxes_p), "max_try": MAX_TRY, "rule": RULE, "rows": None}
    if not boxes_p.exists():
        doc["note"] = "no boxes.json (a hand-written config): mode K reads the picker's candidates.json, if any"
        print(f"kt_measure: no {boxes_p}: nothing to measure; mode K uses the config's fly-overs as in PR-5b")
    else:
        cfg_events = (REC / "config.json").exists()
        cands = read_candidates(pick_work, NAME, cfg_events)
        boxes = json.loads(boxes_p.read_text())
        falling = falling_boxes(boxes)
        print(f"kt_measure: {len(boxes)} boxes, {len(falling)} falling ones traced again (afg trace --steady "
              f"{K_TRACE_STEADY:g} --plain-corridor) into {out_dir}")
        rows, joins, merges = measure(falling, out_dir, NAME, SPEC, cands,
                                      spec_obj=pick_events._load_cached(SPEC))
        doc.update(falling=len(falling), rows=rows, joins=joins, merges=merges)
        for r in rows:
            f = r.get("fit")
            what = (f"heard closest {f['t_cpa_rx']:.1f} s, {f['v']:.0f} m/s, {f['d']:.0f} m, {r['points']} points, "
                    f"residual {r['residual_share'] * 100:.2f} %, n_eff {f.get('n_eff', float('nan')):.1f}"
                    if f else (r.get("error") or "no fit"))
            extra = (f" -> replaced by {r['replaced_by']}" if r["status"] == "replaced" else
                     ("" if not r.get("admit") else f" (not admitted: {', '.join(r['admit'])})")
                     + ("" if not r.get("seed_why") else f" (no seed: {', '.join(r['seed_why'])})"))
            print(f"  {r['tag']} [{r['status']}; picker: {r.get('picker_status') or '-'}]: {what}{extra}")
        for j in joins:
            u = f" at u {j['u_end']:+.2f}..{j['u_start']:+.2f}" if "u_end" in j else ""
            print(f"  join {j['after']} -> {j['piece']}: {'yes' if j['joined'] else 'no'}"
                  + (f" (gap {j['gap_s']:.1f} s{u}, jump {j['jump_hz']:.1f} Hz)" if "gap_s" in j else "")
                  + ("" if j["joined"] else f": {'; '.join(j['why'])}"))
        for m in merges:
            print(f"  merged {m['tag']}: " + ("used" if m["used"] else f"not used ({'; '.join(m['why'])})"))
    doc["seconds"] = round(time.time() - t0, 1)
    write_json(out_dir / MEASURE_FILE, clean(doc), indent=1)
    print(f"wrote {out_dir / MEASURE_FILE} ({doc['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
