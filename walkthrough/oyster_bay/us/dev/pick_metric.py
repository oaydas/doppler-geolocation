"""v3.3: the picker's metric and each picker PR's pass/fail rule, fixed before PR-B is measured (PLAN_v3.3 §2.4, and
the critique's ask: choosing the metric after seeing results is the easiest way to tune without meaning to).

What it measures, per clip, from the picker's own files (no step 2-5 run needed):
- the recording folder (recordings/<name>/ or a copy): config.json's kept fly-overs (flyovers, else events and
  hold-outs), each with its afg fit where the config names one;
- optionally the picker's work files (work/<name>.boxes.json, work/<name>.candidates.json) for the funnel below;
  a pick that stopped short of two fly-overs writes no config.json, and then its kept fits are candidates.json's
  rows marked "kept" (shown as e.g. "1s" under kept);
- optionally DEV_TRUTH (dev/regress.py's file, outside the repository): each clip's "heard" passes, {t: the
  reception time of closest approach in recording seconds, type, v: m/s, d: m}. Without it (the cabin clip, or no
  truth at hand) a clip gets counts only.

The match rule (stated here, before any result): a kept fit and a heard pass are the same pass when their closest
approach times are within HOLD_TOL = 15 s (settings.HOLD_TOL, step 5's own match rule and dev/regress.py's), matched
one to one, nearest pairs first. So:
- recall = heard passes with a kept fit / heard passes;
- a "false keep" is a kept fit with no heard pass within 15 s (a non-pass);
- a "duplicate" is a kept fit within 15 s of a heard pass that another kept fit already matched (one pass kept
  twice: it would count twice as independent evidence);
- pulls (fit - truth) / sigma for v, d and t_cpa_rx, over the matched kept fits only (dev/regress.py's PULL_KEYS;
  for a calibrated sigma, a median |pull| near 0.67 and about 0.3 % beyond 3).
The funnel tells where a heard pass is lost, each stage within 15 s of its t: a detection box of any trend
(boxes.json, its [t0, t1] widened by 15 s), a falling box, a box the picker tried (candidates.json), a tried box with
a fit whose t_cpa_rx is within 15 s, and kept.

The pass/fail rule for a picker PR (compare BASE NEW), every number a choice made now:
- R1 recall: no clip loses a heard pass it kept (matched count per clip: NEW >= BASE);
- R2 false keeps: per clip at most MAX_NEW_FALSE_PER_CLIP more, and at most MAX_NEW_FALSE_TOTAL more over all clips;
- R3 duplicates: no clip gains one (MAX_NEW_DUPLICATES = 0);
- R4 (with dev/regress.py's metrics.json for both sides, mode A "none" runs): no clip that was located within
  regress.WRONG_KM loses that, no clip becomes located_wrong, and the true pair's fine rank gets no worse (no rank
  counts as worse than any);
- flagged, not failed: a recall gain carried by FEW_CLIPS clips or fewer (§2.4: a change must not be justified by one
  or two clips), and a pull summary (v or d) that gets worse (a larger median |pull| or share beyond 3).
A clip on one side only, or graded on one side only, fails the comparison (the two sides must be the same clips).

Custody: the graded file (--out) holds per-pass rows (times into the clip, types, pulls), so with DEV_TRUTH it is
refused inside the repository, as DEV_TRUTH is. What may be pasted into a PR is the table that `compare` prints and
`table` prints: counts, rates and pull aggregates only (no time, type, site or aircraft).

    python dev/pick_metric.py grade --out OUT.json [--truth DEV_TRUTH] [--work WORK_DIR] CLIP=REC_DIR [...]
    python dev/pick_metric.py table OUT.json
    python dev/pick_metric.py compare BASE.json NEW.json [--regress-base DEV_OUT --regress-new DEV_OUT]

CLIP is a dev clip id from dev/clips.json (graded with DEV_TRUTH) or any other name (counts only). Exit codes:
grade and table 0; compare 0 when the rule passes, 1 when it fails; 2 on a usage error.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import regress  # dev/regress.py: custody, the truth file, the pull keys and aggregates
from regress import HOLD_TOL, PULL_KEYS

TOL = HOLD_TOL                    # s, the match rule (step 5's; see above)
MAX_NEW_FALSE_PER_CLIP = 1        # choice: one more false keep on a clip is tolerated, two fail
MAX_NEW_FALSE_TOTAL = 2           # choice: over all clips
MAX_NEW_DUPLICATES = 0            # choice: a pass kept twice is never tolerated
FEW_CLIPS = 2                     # PLAN_v3.3 §2.4: a gain from this many clips or fewer is flagged
STAGES = ("detected", "falling", "tried", "fitted", "kept")


# ---- the picker's files ----------------------------------------------------------------------------------------

def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def kept_rows(rec):
    """Every fly-over the picker kept, as step 5 lists them (dev/regress.py's kept_fits): [{"name", "t", "fit"}],
    "fit" the afg fit dict when the config names a fit file that exists, else None (a v3.0 hold-out time)."""
    rec = Path(rec)
    cfg = json.loads((rec / "config.json").read_text())

    def fit_of(path):
        if not path or not (rec / path).is_file():
            return None
        return json.loads((rec / path).read_text()).get("fit")

    if cfg.get("flyovers"):
        return [{"name": str(f["name"]), "t": float(f["t"]), "fit": fit_of(f.get("fit"))} for f in cfg["flyovers"]]
    out = []
    for path in cfg.get("events", []):
        fit = fit_of(path)
        out.append({"name": Path(path).stem, "t": float(fit["t_cpa_rx"]), "fit": fit})
    hol = cfg.get("holdouts") or [{"t": float(x)} for x in cfg.get("holdout_s", [])]
    for k, h in enumerate(hol):
        out.append({"name": Path(h["fit"]).stem if h.get("fit") else f"H{k + 1}", "t": float(h["t"]),
                    "fit": fit_of(h.get("fit"))})
    return out


def work_files(work, name):
    """The picker's boxes.json and candidates.json for recording name (None for a file that is not there)."""
    out = {}
    for key, fn in (("boxes", f"{name}.boxes.json"), ("candidates", f"{name}.candidates.json")):
        p = Path(work) / fn if work else None
        out[key] = json.loads(p.read_text()) if p is not None and p.is_file() else None
    if isinstance(out["candidates"], dict):
        out["candidates"] = out["candidates"].get("candidates") or []
    return out


# ---- matching -------------------------------------------------------------------------------------------------

def match(kept_t, heard_t, tol=TOL):
    """One-to-one matching of kept fits to heard passes within tol, nearest pairs first (ties: the earlier kept fit,
    then the earlier heard pass). Returns (pairs [(kept index, heard index)], false [kept indices with no heard pass
    within tol], duplicate [kept indices within tol of a heard pass, every one of them already matched])."""
    cand = sorted((abs(k - h), i, j) for i, k in enumerate(kept_t) for j, h in enumerate(heard_t) if abs(k - h) <= tol)
    used_k, used_h, pairs = set(), set(), []
    for _, i, j in cand:
        if i not in used_k and j not in used_h:
            used_k.add(i)
            used_h.add(j)
            pairs.append((i, j))
    near = {i for _, i, _ in cand}
    false = [i for i in range(len(kept_t)) if i not in near]
    duplicate = [i for i in range(len(kept_t)) if i in near and i not in used_k]
    return sorted(pairs), false, duplicate


def pull_row(fit, heard):
    """(fit - truth) / sigma for v, d and t (dev/regress.py's PULL_KEYS); None where a value or sigma is missing."""
    sig = (fit or {}).get("sigma") or {}
    row = {"n_eff": (fit or {}).get("n_eff")}
    for fk, hk in PULL_KEYS:
        x, y, s = (fit or {}).get(fk), heard.get(hk), sig.get(fk)
        row[hk] = (float(x) - float(y)) / float(s) if all(_num(z) for z in (x, y, s)) and s > 0 else None
    return row


def _covers(t0, t1, t, tol=TOL):
    return _num(t0) and _num(t1) and t0 - tol <= t <= t1 + tol


def funnel(heard_t, kept_t, files, tol=TOL):
    """Per heard pass, the furthest picker stage it reached within tol of its t (STAGES); a stage needs the file it
    reads (None when that file is missing: the stage is unknown, and so is every stage before it that reads it)."""
    boxes, cands = files.get("boxes"), files.get("candidates")
    pairs, _, _ = match(kept_t, heard_t, tol)
    kept_h = {j for _, j in pairs}
    out = []
    for j, t in enumerate(heard_t):
        st = {"detected": None, "falling": None, "tried": None, "fitted": None, "kept": j in kept_h}
        if boxes is not None:
            st["detected"] = any(_covers(b.get("t0"), b.get("t1"), t, tol) for b in boxes)
            st["falling"] = any(_covers(b.get("t0"), b.get("t1"), t, tol) for b in boxes
                                if b.get("trend") == "descending")
        if cands is not None:
            st["tried"] = any(_covers((c.get("box") or {}).get("t0"), (c.get("box") or {}).get("t1"), t, tol)
                              for c in cands)
            st["fitted"] = any(_num((c.get("fit") or {}).get("t_cpa_rx")) and
                               abs(float(c["fit"]["t_cpa_rx"]) - t) <= tol for c in cands)
        out.append(st)
    return out


def pull_summary(rows):
    """dev/regress.py's aggregates per quantity: n, median |pull|, share beyond PULL_BIG."""
    return regress.pull_summary(rows)


# ---- grading one clip -----------------------------------------------------------------------------------------

def stopped_kept(cands):
    """A pick that stopped short of two fly-overs writes no config.json, but candidates.json marks the fits it kept
    (status "kept"): those, as kept_rows lists them."""
    return [{"name": str(c.get("name") or c.get("tag")), "t": float(c["fit"]["t_cpa_rx"]), "fit": c["fit"]}
            for c in cands or [] if c.get("status") == "kept" and _num((c.get("fit") or {}).get("t_cpa_rx"))]


def grade_clip(clip, rec, truth=None, work=None):
    """One clip's metric: counts from the picker's files, and with truth (DEV_TRUTH's entry) recall, false keeps,
    duplicates, pulls and the funnel. Per-pass rows (times into the clip, types) are kept for the graded file only.
    A recording folder without config.json is a stopped pick: its kept fits come from candidates.json (work)."""
    rec = Path(rec)
    stopped = not (rec / "config.json").is_file()
    name = rec.name if stopped else json.loads((rec / "config.json").read_text()).get("name") or rec.name
    files = work_files(work, name) if work else {"boxes": None, "candidates": None}
    if stopped and files["candidates"] is None:
        raise SystemExit(f"pick_metric: {rec}: no config.json and no {name}.candidates.json in the work folder")
    kept = stopped_kept(files["candidates"]) if stopped else kept_rows(rec)
    cands = files["candidates"]
    m = {"clip": clip, "kept": len(kept), "stopped": stopped, "graded": truth is not None,
         "boxes": None if files["boxes"] is None else len(files["boxes"]),
         "falling": None if files["boxes"] is None else sum(b.get("trend") == "descending" for b in files["boxes"]),
         "tried": None if cands is None else len(cands),
         "fitted": None if cands is None else sum(bool(c.get("fit")) for c in cands)}
    if truth is None:
        return m
    heard = [h for h in truth.get("heard", []) if _num(h.get("t"))]
    heard_t = [float(h["t"]) for h in heard]
    kept_t = [k["t"] for k in kept]
    pairs, false, dup = match(kept_t, heard_t)
    rows = [dict(pull_row(kept[i]["fit"], heard[j]), fit=kept[i]["name"]) for i, j in pairs if kept[i]["fit"]]
    fun = funnel(heard_t, kept_t, files)
    m.update(heard=len(heard), matched=len(pairs), recall=len(pairs) / len(heard) if heard else None,
             false=len(false), duplicate=len(dup), pull_summary=pull_summary(rows),
             funnel={s: (None if any(f[s] is None for f in fun) else sum(bool(f[s]) for f in fun)) for s in STAGES},
             rows={"heard": [{"t": heard_t[j], "type": heard[j].get("type"), **fun[j]} for j in range(len(heard))],
                   "kept": [{"name": k["name"], "t": k["t"],
                             "matched_t": next((heard_t[j] for i2, j in pairs if i2 == i), None),
                             "false": i in false, "duplicate": i in dup} for i, k in enumerate(kept)],
                   "pulls": rows})
    return m


def grade(clips, truth=None, work=None):
    """{"hold_tol_s", "clips": [grade_clip ...]}; clips [(clip id, recording folder)], truth DEV_TRUTH's dict."""
    return {"hold_tol_s": TOL, "graded": truth is not None,
            "clips": [grade_clip(c, r, (truth or {}).get(c), work) for c, r in clips]}


# ---- what may be pasted into a PR -------------------------------------------------------------------------------

def _f(x, fmt):
    return fmt % x if _num(x) else "-"


def table_lines(doc):
    """Counts, rates and pull aggregates per clip; no time, type, site or aircraft. "1s" under kept: a stopped pick
    (fewer than two kept, so no config.json)."""
    out = [f"{'clip':16s} {'boxes':>5s} {'fall':>4s} {'tried':>5s} {'fit':>4s} {'kept':>4s} | {'heard':>5s} "
           f"{'match':>5s} {'recall':>6s} {'false':>5s} {'dup':>3s} | funnel det/fall/tried/fit/kept | "
           + " ".join(f"{hk + ' n med >3':>16s}" for _, hk in PULL_KEYS)]
    for m in doc["clips"]:
        kept = f"{m['kept']}{'s' if m.get('stopped') else ''}"
        line = (f"{m['clip']:16s} {_f(m['boxes'], '%d'):>5s} {_f(m['falling'], '%d'):>4s} {_f(m['tried'], '%d'):>5s} "
                f"{_f(m['fitted'], '%d'):>4s} {kept:>4s} | ")
        if m.get("graded"):
            fu = "/".join(_f(m["funnel"][s], "%d") for s in STAGES)
            ps = m["pull_summary"]
            line += (f"{m['heard']:>5d} {m['matched']:>5d} {_f(m['recall'], '%.2f'):>6s} {m['false']:>5d} "
                     f"{m['duplicate']:>3d} | {fu:30s} | " + " ".join(
                         f"{ps[hk]['n']:>3d} {_f(ps[hk]['median_abs'], '%5.2f'):>5s} "
                         f"{_f(ps[hk]['share_beyond_3'], '%5.2f'):>5s} " for _, hk in PULL_KEYS))
        else:
            line += "(not graded: counts only)"
        out.append(line.rstrip())
    return out


# ---- the pass/fail rule -----------------------------------------------------------------------------------------

def _runs(dev_out):
    """dev/regress.py's metrics.json, mode A runs without a clock ("none"), by clip."""
    if not dev_out:
        return None
    doc = json.loads((Path(dev_out) / "metrics.json").read_text())
    return {m["clip"]: m for m in doc.get("runs", []) if m.get("mode") == "none"}


def _located_right(m):
    return bool(m) and str(m.get("verdict") or "").startswith("located") and m.get("located_wrong") is False


def _pair_rank(m):
    r = ((m or {}).get("true_pair") or {}).get("fine_rank")
    return r if _num(r) else math.inf


def compare(base, new, regress_base=None, regress_new=None):
    """The rule (module docstring) on two graded files (and, for R4, two dev/regress.py DEV_OUTs). Returns
    {"pass", "fails": [str], "flags": [str], "rows": [per clip]}; fails and flags name clips and counts only."""
    fails, flags, rows = [], [], []
    b, n = {m["clip"]: m for m in base["clips"]}, {m["clip"]: m for m in new["clips"]}
    if set(b) != set(n):
        fails.append(f"not the same clips: base only {sorted(set(b) - set(n))}, new only {sorted(set(n) - set(b))}")
    if base.get("hold_tol_s") != new.get("hold_tol_s"):
        fails.append(f"not the same match rule: hold_tol_s {base.get('hold_tol_s')} vs {new.get('hold_tol_s')}")
    gains, d_false = [], 0
    for c in sorted(set(b) & set(n)):
        x, y = b[c], n[c]
        row = {"clip": c, "kept": (x["kept"], y["kept"])}
        if x.get("graded") != y.get("graded"):
            fails.append(f"{c}: graded on one side only")
        elif x.get("graded"):
            if x["heard"] != y["heard"]:
                fails.append(f"{c}: not the same truth ({x['heard']} vs {y['heard']} heard passes)")
            row.update(matched=(x["matched"], y["matched"]), false=(x["false"], y["false"]),
                       duplicate=(x["duplicate"], y["duplicate"]))
            if y["matched"] < x["matched"]:
                fails.append(f"R1 {c}: kept {x['matched'] - y['matched']} heard pass(es) fewer")
            if y["matched"] > x["matched"]:
                gains.append(c)
            if y["false"] - x["false"] > MAX_NEW_FALSE_PER_CLIP:
                fails.append(f"R2 {c}: {y['false'] - x['false']} more false keeps (at most {MAX_NEW_FALSE_PER_CLIP})")
            d_false += y["false"] - x["false"]
            if y["duplicate"] - x["duplicate"] > MAX_NEW_DUPLICATES:
                fails.append(f"R3 {c}: {y['duplicate'] - x['duplicate']} more duplicate keeps")
            for _, hk in PULL_KEYS[:2]:
                p, q = x["pull_summary"][hk], y["pull_summary"][hk]
                worse = [w for w in ("median_abs", "share_beyond_3") if _num(p[w]) and _num(q[w]) and q[w] > p[w]]
                if worse:
                    flags.append(f"pulls {c} {hk}: {', '.join(worse)} larger")
        rows.append(row)
    if d_false > MAX_NEW_FALSE_TOTAL:
        fails.append(f"R2 all clips: {d_false} more false keeps (at most {MAX_NEW_FALSE_TOTAL})")
    if gains and len(gains) <= FEW_CLIPS:
        flags.append(f"recall gain carried by {len(gains)} clip(s) ({', '.join(gains)}): PLAN_v3.3 §2.4")
    rb, rn = _runs(regress_base), _runs(regress_new)
    if (rb is None) != (rn is None):
        fails.append("R4: give dev/regress.py's DEV_OUT for both sides or neither")
    elif rb is not None:
        for c in sorted(set(rb) | set(rn)):
            x, y = rb.get(c), rn.get(c)
            if _located_right(x) and not _located_right(y):
                fails.append(f"R4 {c}: no longer located within {regress.WRONG_KM:g} km")
            if (y or {}).get("located_wrong") and not (x or {}).get("located_wrong"):
                fails.append(f"R4 {c}: located wrong (more than {regress.WRONG_KM:g} km off)")
            if _pair_rank(y) > _pair_rank(x):
                fails.append(f"R4 {c}: the true pair's fine rank got worse ({_pair_rank(x)} -> {_pair_rank(y)})")
    return {"pass": not fails, "fails": fails, "flags": flags, "rows": rows}


def compare_lines(res):
    out = [f"{'clip':16s} {'kept':>9s} {'matched':>9s} {'false':>9s} {'dup':>9s}"]
    fmt = lambda v: "-" if v is None else f"{v[0]} -> {v[1]}"
    for r in res["rows"]:
        out.append(f"{r['clip']:16s} {fmt(r['kept']):>9s} {fmt(r.get('matched')):>9s} {fmt(r.get('false')):>9s} "
                   f"{fmt(r.get('duplicate')):>9s}")
    out += [f"FAIL {x}" for x in res["fails"]] + [f"FLAG {x}" for x in res["flags"]]
    out.append("PASS" if res["pass"] else "FAIL")
    return out


# ---- command line -----------------------------------------------------------------------------------------------

def _clip_args(items, work=None):
    out = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"pick_metric: {it!r}: give CLIP=REC_DIR")
        c, r = it.split("=", 1)
        stopped = work and (Path(work) / f"{Path(r).name}.candidates.json").is_file()
        if not (Path(r) / "config.json").is_file() and not stopped:
            raise SystemExit(f"pick_metric: {r}: no config.json (not a recording; a stopped pick needs --work with "
                             "its candidates.json)")
        out.append((c, Path(r)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grade")
    g.add_argument("--out", required=True)
    g.add_argument("--truth", help="DEV_TRUTH (outside the repository)")
    g.add_argument("--work", help="the picker's work folder (boxes.json, candidates.json), for the funnel")
    g.add_argument("clips", nargs="+", help="CLIP=REC_DIR")
    t = sub.add_parser("table")
    t.add_argument("graded")
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("new")
    c.add_argument("--regress-base")
    c.add_argument("--regress-new")
    a = ap.parse_args(argv)
    if a.cmd == "grade":
        clips = _clip_args(a.clips, a.work)
        truth = None
        if a.truth:
            regress.refuse_inside(a.out, "pick_metric --out (it holds per-pass rows from DEV_TRUTH)")
            ids = regress.load_clips()[0]
            truth = regress.load_truth(a.truth, ids)
        doc = grade(clips, truth, a.work)
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
        print("\n".join(table_lines(doc)))
        print(f"\ngraded file: {a.out}" + ("" if truth else " (no DEV_TRUTH: counts only)"))
        return 0
    if a.cmd == "table":
        print("\n".join(table_lines(json.loads(Path(a.graded).read_text()))))
        return 0
    res = compare(json.loads(Path(a.base).read_text()), json.loads(Path(a.new).read_text()),
                  a.regress_base, a.regress_new)
    print("\n".join(compare_lines(res)))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
