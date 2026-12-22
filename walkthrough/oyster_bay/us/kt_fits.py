"""v3.2 mode K (PLAN_v3.2 §1.2 steps 1-2, PR-5b): which fly-over fits seed a search and serve as hold-outs.

Mode A uses the picker's kept fits only, and needs two of them. Mode K uses every usable fit on its own:
  - the picker's kept fits (config.json's events and hold-outs with a fit; with no config.json, the rows
    candidates.json marks "kept"), first;
  - every other traced, falling detection the picker tried (work/NAME.candidates.json, v3.2 PR-2), whatever its
    residual and afg's "implausible" flags: PLAN_v3.2 PR-5 (no residual cut in K: the residual measures structured
    model error, not junk; sigma already widens a seed's windows and the luck model prices a hold-out). With a
    config.json, candidates.json's kept rows are among these (a hand-written config's events need not be the pick's
    kept fits; a picker-written config's are, and same_pass drops them as duplicates);
  - every one, kept fits included (each is a seed and a hold-out in K, and PR-5 admits a hold-out at n_eff >= 8;
    PR-5b review), passes K's rule (admit_reasons): n_eff >= K_MIN_NEFF (8), and the junk guards: v < K_V_MAX_C x c,
    d not at one of afg fit_linear's bounds, at least MIN_POINTS (25) traced points, finite v, d, f0 and t_cpa_rx;
  - a part that a merged box replaced (status "replaced") is that merged pass, so it is left out;
  - a fit that is the same pass as one already taken (the picker's same_pass: heard closest within SAME_DT, speed
    within SAME_DV) is left out: kept fits first, then candidates.json's rows in the picker's order (strongest
    first, merged boxes after).
candidates.json must belong to the pick that made the folder's state: with no config.json it must be the stopped
pick's ("measured"), and never older than the picker's boxes.json (a pick that failed before writing it leaves an
earlier one behind); otherwise K refuses (read_candidates).
PR-5d (the picker in K only): when kt_measure.py has run (WORK's tag folder measure/measure_k.json, read_measured),
its list stands in for candidates.json's rows: every box the picker tried, traced again with afg trace's second pass
on the plain spectrogram, and boxes split across closest approach merged by a physical check instead of MERGE_GAP
(load_fits, measured=). Mode C never reads it.
Every admitted fit is a hold-out of the others, and a seed (kt_seed.py: a search of its own) unless seed_reasons
refuses it (PR-5d: the picker's V_MAX and D_MIN cuts, on afg's floored search windows). Hold-outs whose
+-HOLD_TOL windows overlap (heard closer than K_GROUP_GAP = 2 HOLD_TOL) form one group (group_holdouts): one test,
scored as the best of the group, whose luck null shifts the whole group by one shared shift (shift_group). The
evidence itself is PR-5c's (kt_evidence.py).

No I/O at import (like settings.py and modes.py); load_fits reads the fit files it is given.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from settings import (
    D_MIN,
    FIT_BOUND_REL,
    FIT_D_BOUNDS,
    K_GROUP_GAP,
    K_MIN_NEFF,
    K_V_MAX_C,
    MIN_POINTS,
    V_MAX,
    C,
)

MEASURE_DIR = "measure"                          # kt_measure.py's folder in the K run's tag folder
MEASURE_FILE = "measure_k.json"                  # ... and its list of measured boxes


def admit_reasons(fit, points, c=C):
    """Why a fit is not admitted in mode K (an empty list admits it). fit: afg fit's "fit" dict; points: the number of
    traced points (the picker's count, candidates.json "points"). The residual and afg's implausible flags are not
    read (PLAN_v3.2 PR-5)."""
    why = []
    vals = [fit.get(k) for k in ("v", "d", "f0", "t_cpa_rx")]
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vals):
        return ["not finite"]
    n_eff = fit.get("n_eff")
    if not (isinstance(n_eff, (int, float)) and math.isfinite(n_eff) and n_eff >= K_MIN_NEFF):
        why.append(f"n_eff {n_eff if n_eff is None else f'{n_eff:.1f}'} < {K_MIN_NEFF:g}")
    if not fit["v"] < K_V_MAX_C * c:
        why.append(f"speed {fit['v']:.0f} m/s >= {K_V_MAX_C:g} c")
    lo, hi = FIT_D_BOUNDS
    if fit["d"] <= lo * (1 + FIT_BOUND_REL) or fit["d"] >= hi * (1 - FIT_BOUND_REL):
        why.append(f"distance {fit['d']:.0f} m at the fit's bound")
    if points is None or points < MIN_POINTS:
        why.append(f"{points} points")
    return why


def seed_reasons(fit):
    """Why an admitted fit does not seed a search of its own (PLAN_v3.2 PR-5d; an empty list seeds). The picker's
    speed and distance cuts, applied to afg's own search windows for the fit (physics.search_constraints: nsig 3 and
    its floors, v +- (max(3 sigma_v, 20 %) + 4 %), d up to max(d + max(3 sigma_d, 15 %) + 4 %, v_max^2 / k_min); a
    missing sigma takes that function's own fallbacks): refused only when the whole speed window is faster than
    V_MAX (v_min > V_MAX), or the whole distance window nearer than D_MIN (d_max < D_MIN), so no plane the picker
    could keep fits it (5d review: PLAN PR-5 "sigma-based rules keep afg's existing window floors"). The plan's
    §1.2 step 1 seeds every usable fit; this guard is a judgement call beyond it (see the PR). A fit that seeds
    nothing is still a hold-out of the other seeds."""
    from afg import physics  # afg is on sys.path once common.py (or the tests' conftest) ran

    sig, cov = fit.get("sigma") or {}, fit.get("cov")
    clean = lambda x: float(x) if isinstance(x, (int, float)) and math.isfinite(x) else float("nan")
    f = {"t_cpa_rx": 0.0, "f0": 1.0, **fit, "sigma": {k: clean(sig.get(k)) for k in ("v", "d", "t_cpa_rx", "f0")},
         "cov": None if cov is None else np.asarray(cov, float)}      # (t and f0 do not enter the v and d windows)
    w = physics.search_constraints(f)
    why = []
    if w["v_min"] > V_MAX:
        why.append(f"speed {fit['v']:.0f} m/s: afg's whole speed window ({w['v_min']:.0f} m/s and up) > {V_MAX:g}")
    if w["d_max"] < D_MIN:
        why.append(f"distance {fit['d']:.0f} m: afg's whole distance window (up to {w['d_max']:.0f} m) < {D_MIN:g}")
    return why


def measure_dir(data, name, tag):
    """kt_measure.py's folder: the K run's tag folder's measure/ (WALK_DATA/us/<recording>/K-<hash>/measure/) (the
    measurement does not depend on the clock)."""
    return Path(data) / "us" / Path(name).parts[0] / tag / MEASURE_DIR


def read_measured(folder, boxes=None):
    """kt_measure.py's list (measure_k.json in folder), or None when there is none or it holds no rows (kt_measure
    found no boxes.json: K then reads the picker's candidates.json, as PR-5b). Refuses (SystemExit) a list older than
    the picker's boxes.json (a later pick's boxes were never measured)."""
    p = Path(folder) / MEASURE_FILE
    if not p.exists():
        return None
    if boxes is not None and Path(boxes).exists() and p.stat().st_mtime_ns < Path(boxes).stat().st_mtime_ns:
        raise SystemExit(f"mode K: {p} is older than {Path(boxes).name}: the boxes were picked again; delete "
                         f"{Path(folder)} and run kt_measure.py again")
    doc = json.loads(p.read_text())
    return doc if doc.get("rows") is not None else None


def _count_points(csv):
    with open(csv) as fh:
        return sum(1 for ln in fh if ln[:1] not in "#t" and ln.strip())


def in_region(lat, lon, region):
    """Which sites lie inside inputs.json's region [lat_min, lon_min, lat_max, lon_max] (all, with no region)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if region is None:
        return np.ones(lat.shape, bool)
    return (lat >= region[0]) & (lat <= region[2]) & (lon >= region[1]) & (lon <= region[3])


def read_candidates(pick_work, name, from_config):
    """The picker's work/NAME.candidates.json rows ([] when it has none, or the file names another recording).
    Refuses (SystemExit) a file older than work/NAME.boxes.json (left by an earlier pick: this pick failed before
    writing its own), and, with no config.json (from_config False), one that is not the stopped pick's ("measured";
    "picked" means its config.json has gone) or is missing: K would not know the picker's kept fits."""
    pick_work = Path(pick_work)
    cands, boxes = pick_work / f"{name}.candidates.json", pick_work / f"{name}.boxes.json"
    if not cands.exists():
        if from_config:
            return []
        raise SystemExit(f"mode K: no config.json and no {cands}: the picker's kept fits are unknown; run the pick "
                         "again")
    if boxes.exists() and cands.stat().st_mtime_ns < boxes.stat().st_mtime_ns:
        raise SystemExit(f"mode K: {cands} is older than {boxes.name}: it is an earlier pick's (this pick failed "
                         "before writing its own); run the pick again")
    doc = json.loads(cands.read_text())
    if doc.get("name") != name:
        return []
    if not from_config and doc.get("stage") != "measured":
        raise SystemExit(f"mode K: no config.json, but {cands} is at stage {doc.get('stage')!r}, not the stopped "
                         "pick's 'measured'; run the pick again")
    return doc.get("candidates", [])


def untried_falling(pick_work, name):
    """The falling boxes the picker never traced (it tries the MAX_TRY strongest): none of them is a seed or a
    hold-out (PLAN §1.2 step 2 asks for every traced, falling detection; tracing the rest is a K-only picker change
    for a later PR). {"falling", "tried", "untried", "max_try"}, or None without the picker's files."""
    pick_work = Path(pick_work)
    cands, boxes = pick_work / f"{name}.candidates.json", pick_work / f"{name}.boxes.json"
    if not (cands.exists() and boxes.exists()):
        return None
    doc = json.loads(cands.read_text())
    n = sum(b.get("trend") == "descending" for b in json.loads(boxes.read_text()))
    tried = int(doc.get("falling", n))
    return {"falling": int(n), "tried": tried, "untried": int(n) - tried, "max_try": doc.get("max_try")}


def _fit_entry(name, source, fit_json, trace_csv, points=None, tag=None):
    """One usable fit: its afg fit file's constraints (the search windows afg fit wrote, as for mode A's events) and
    fit, with where its trace is."""
    e = json.loads(Path(fit_json).read_text())
    c = dict(e["constraints"])
    c["half_span_s"] = e.get("half_span_s", 60.0)
    c["name"] = name
    return {"name": name, "source": source, "tag": tag, "fit_json": str(fit_json), "trace_csv": str(trace_csv),
            "points": _count_points(trace_csv) if points is None else int(points), "constraints": c,
            "fit": e["fit"]}


def load_fits(cfg, rec, pick_work, name, same_pass=None, measured=None):
    """The fits mode K uses, in order: (fits, dropped). cfg/rec: the recording's config and folder (config.json's
    events and its hold-outs with a fit file are the picker's kept fits; a hold-out with a time only has no fit and
    is skipped); pick_work: the picker's work folder (REPO/work), which holds NAME.candidates.json and each tried
    box's NAME.<tag>.json / .csv (read_candidates checks it is this pick's). With no events in cfg (mode K's base,
    modes.k_base: the picker stopped), the rows candidates.json marks "kept" are the kept fits; with a config.json
    they are tried like the other rows. Every fit passes admit_reasons, kept ones too. same_pass: the picker's rule
    (pick_events.same_pass, the default). dropped: [{"tag", "source", "why"}] for every kept fit and candidates.json
    row not taken (source "kept" or "candidate").
    measured (PR-5d, mode K only): kt_measure.py's list (read_measured), which then stands in for candidates.json's
    rows: every box the picker tried, traced again with the plain re-trace and merged by K's physical rule. Its rows
    that stand for a picker's kept fit (their boxes meet the kept fit's) come first, under the kept fit's name; then
    the config's kept fits no row stands for (a hand-written config's events); then the other rows. Each passes
    admit_reasons and same_pass, as above; failed and replaced rows are dropped."""
    if same_pass is None:
        from pick_events import same_pass
    rec, pick_work = Path(rec), Path(pick_work)
    fits, dropped = [], []

    def take(label, source, fj, fc, points=None, tag=None, fit=None):
        """Admit one fit (K's rule, then same_pass against the fits taken so far); dropped rows say why."""
        have = Path(fj).exists() and Path(fc).exists()
        if fit is None and have:
            fit = json.loads(Path(fj).read_text())["fit"]
        if points is None and have:
            points = _count_points(fc)
        why = admit_reasons(fit, points) if fit is not None else []
        if fit is not None and not why and same_pass(fit, fits):
            why = [SAME_PASS]
        if not why and not have:
            why = ["fit or trace file missing"]
        if why:
            dropped.append({"tag": tag or label, "source": "kept" if source == "kept" else "candidate", "why": why})
            return
        fits.append(_fit_entry(label, source, fj, fc, points, tag))

    kept_cfg = []
    for path in list(cfg.get("events", [])) + [h["fit"] for h in cfg.get("holdouts") or [] if h.get("fit")]:
        e = json.loads((rec / path).read_text())
        kept_cfg.append((e.get("name", Path(path).stem), rec / path, (rec / path).parent / e["trace_csv"]))
    from_config = bool(kept_cfg)
    if measured is not None:
        def fallback(n):                            # a stopped pick: the picker's kept row of candidates.json
            for r in read_candidates(pick_work, name, False):
                if r.get("status") == "kept" and (r.get("name") or r["tag"]) == n:
                    take(n, "kept", pick_work / f"{name}.{r['tag']}.json", pick_work / f"{name}.{r['tag']}.csv",
                         r.get("points"), r["tag"], r.get("fit"))
                    return
        _take_measured(measured, kept_cfg, take, dropped, fits, None if from_config else fallback)
        return fits, dropped
    rows = read_candidates(pick_work, name, from_config)
    for n, fj, fc in kept_cfg:                      # the picker's kept fits first
        take(n, "kept", fj, fc)
    if not from_config:                             # no config.json: candidates.json's kept rows are the kept fits
        for r in rows:
            if r.get("status") == "kept":
                take(r.get("name") or r["tag"], "kept", pick_work / f"{name}.{r['tag']}.json",
                     pick_work / f"{name}.{r['tag']}.csv", r.get("points"), r["tag"], r.get("fit"))
    for r in rows:
        if r.get("status") == "kept" and not from_config:
            continue
        tag = r.get("tag")
        if r.get("status") == "failed" or not r.get("fit"):
            dropped.append({"tag": tag, "source": "candidate", "why": ["no fit"]})
            continue
        if r.get("status") == "replaced":           # a part of a merged box: the merged pass stands for it
            dropped.append({"tag": tag, "source": "candidate", "why": [f"replaced by {r.get('replaced_by')}"]})
            continue
        take(tag, "admitted", pick_work / f"{name}.{tag}.json", pick_work / f"{name}.{tag}.csv", r.get("points"), tag,
             r["fit"])
    return fits, dropped


SAME_PASS = "same pass as one already taken"         # take()'s reason when same_pass refuses a fit


def _take_measured(measured, kept_cfg, take, dropped, fits, fallback=None):
    """load_fits with kt_measure's list: the rows standing for a kept fit first (under its name), then the config's
    kept fits no row stands for, then the other rows. A standing row that K's admission refuses (n_eff, points, the
    fit's bounds) gives way to the picker's own kept fit for each name it stood for (5d review: the plain re-trace
    can be worse than the picker's, e.g. a steady tone in its corridor; that pass would otherwise be in neither the
    seeds nor the hold-outs), marked fits[-1]["measured"]["used"] = "picker"; one refused as the same pass as a fit
    already taken does not (that pass is in). fallback(name): the picker's kept fit without a config (a stopped
    pick: candidates.json's kept row), None to skip."""
    rows = measured["rows"]
    usable = [i for i, r in enumerate(rows) if r.get("status") in ("measured", "merged") and r.get("fit")]
    stands, owner = {}, {}
    for i in usable:
        for n in rows[i].get("picker_kept") or []:
            if n not in owner:
                owner[n] = i
                stands.setdefault(i, []).append(n)
    for r in rows:
        if r.get("status") == "failed" or (r.get("status") == "measured" and not r.get("fit")):
            dropped.append({"tag": r.get("tag"), "source": "candidate", "why": ["no fit" + (
                f" ({r['error'][:120]})" if r.get("error") else "")]})
        elif r.get("status") == "replaced":
            dropped.append({"tag": r.get("tag"), "source": "candidate", "why": [f"replaced by {r.get('replaced_by')}"]})

    def take_row(i, label, source):
        r = rows[i]
        n = len(fits)
        take(label, source, r["fit_json"], r["trace_csv"], r.get("points"), r["tag"], r["fit"])
        if len(fits) > n:                           # where the fit comes from: kt_measure's row (its boxes)
            fits[-1]["measured"] = {"tag": r["tag"], "parts": r.get("parts"), "status": r["status"]}
        return len(fits) > n

    cfg_fit = {n: (fj, fc) for n, fj, fc in kept_cfg}
    for i in usable:
        if i not in stands:
            continue
        if take_row(i, "+".join(stands[i]), "kept") or dropped[-1]["why"] == [SAME_PASS]:
            continue
        why = dropped[-1]["why"]
        for n in stands[i]:                         # the re-measure was refused: the picker's own kept fit instead
            m = len(fits)
            if n in cfg_fit:
                take(n, "kept", *cfg_fit[n])
            elif fallback is not None:
                fallback(n)
            if len(fits) > m:
                fits[-1]["measured"] = {"tag": rows[i]["tag"], "parts": rows[i].get("parts"), "status": "refused",
                                        "why": why, "used": "picker"}
    for n, fj, fc in kept_cfg:
        if n not in owner:
            take(n, "kept", fj, fc)
    for i in usable:
        if i not in stands:
            take_row(i, rows[i]["tag"], "admitted")


def group_holdouts(fits, gap=K_GROUP_GAP):
    """Groups of fits heard within gap s of the next one (chained: their +-HOLD_TOL windows overlap), in time order:
    [[index into fits, ...], ...]. Each group is one hold-out test (PLAN_v3.2 §1.2 step 2)."""
    order = sorted(range(len(fits)), key=lambda i: fits[i]["fit"]["t_cpa_rx"])
    groups = []
    for i in order:
        t = fits[i]["fit"]["t_cpa_rx"]
        if groups and t - fits[groups[-1][-1]]["fit"]["t_cpa_rx"] <= gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def shift_group(times, shift):
    """The luck null's times for one group: every member moved by the same shift (PLAN_v3.2 §1.2 step 2: one shared
    shift, so a group never counts as several independent tests)."""
    return [float(t) + float(shift) for t in times]
