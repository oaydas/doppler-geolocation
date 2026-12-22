"""Dev harness: run the dev clips in every mode, blind, then grade them from a truth file kept outside git.

The clips and modes are in dev/clips.json (truth-free): Oyster Bay hand-picked (recordings/oyster_bay) and
automatic (recordings/oyster_bay_auto), and TS01-TS06, each with no start time (mode A, "none") and with the start
given to tau = 3, 15 and 60 s. 60 s only means something once v3.2's mode C exists; v3.1 just widens its clock
filter. The start a clock mode gives is set by its "start" in clips.json, from DEV_TRUTH's start T: tau3 gives T
(as the TS02-TS06 known-start dev runs did), tau15 gives T + 10 s (a fixed offset inside the tolerance), tau60 gives
T floored to the minute (offset 0 to -59 s). run.json records the offset given (seconds, never the time). Every
run is blind:
- the pipeline (run.sh, unchanged) runs on a COPY of the recording under DEV_OUT, outside git, without its answer
  key, with ANSWER_KEY pointing at a file that does not exist, and with DEV_TRUTH, ANSWER_KEY_FILE and the clock
  and spectrogram overrides removed from its environment;
- a clock mode adds "clock": {rec_start_utc, tol_s} to the copy's config.json and every S<k>/config.json, the same
  entry pick_events.py --start-utc writes (the start comes from DEV_TRUTH, so clock modes need it);
- the reports' MathJax and map tiles, and the terrain tiles, come from one DEV_CACHE that every run shares;
- TS01 and TS04 have no committed v3.1 pick: pick_events.py re-picks them from test-suite/clips/TS0x.flac into
  REC_ROOT = DEV_OUT/picks (outside the tree), once, with no clock (the clock does not change the picker's choice);
- committed recordings get their spectrograms and boxes from dev/prepare.py (the picker's own afg commands).

Grading comes afterwards, from DEV_TRUTH: a JSON file outside the repository, {clip id: entry}, entry =
  {"lat": deg, "lon": deg, "rec_start_utc": UTC s, "pair": [hex1, hex2], "heard": [{"t": s, "type": str, "v": m/s,
   "d": m}, ...]}
(pair: the planes of the primary search's E1 and E2, in that order; heard: every pass audible in the recording,
t = the RECEPTION time of closest approach in recording seconds, t_emit + d/c, as afg's t_cpa_rx: the (fit - truth) /
sigma pulls divide by sigma_t, often below 1 s, so an emission time would bias every t pull by d/(c sigma_t); v is
the ADS-B ground speed, so v pulls include the wind). Per run, into DEV_OUT/metrics.json:
- picker recall: heard passes with a kept fit within HOLD_TOL = 15 s (the pipeline's own match rule); precision:
  kept fits with a heard pass within 15 s;
- where the true pair got to: step 2 kept, step 3 kept, coarse rank, fine rank (traced-curve-consistent
  hypotheses), step 5 candidate, finalist;
- verdict, finalist count, E[others], error (km) and clock error (s) of the reported answer.
A step 5 that finds no finalist ("VERDICT: not located: no candidate reproduces the traced curves") writes no
holdout.json; that is a verdict (status done, 0 finalists), not a failure.
DEV_OUT/summary.txt is the full table (it stays in DEV_OUT: with a logged finalist start, its clock error gives the
true start back); DEV_OUT/summary_pr.txt holds only what may be committed or pasted into a PR: verdict, finalist
count, E[others] and error distance.
Without DEV_TRUTH the harness still runs mode A and reports verdicts only. DEV_TRUTH and DEV_OUT are refused if they
resolve inside the repository, and DEV_TRUTH is refused if it holds a clip id outside the dev set.
dev/golden.py's hashes of every output are written to DEV_OUT/golden.json at the end.

    DEV_OUT=/outside/dev-out WALK_DATA=/path/with/adsb [DEV_TRUTH=/outside/truth.json] \\
        python dev/regress.py [--clips TS02,TS03] [--modes none,tau3] [--force] [--rebuild] [--grade-only] [--list]
        (v3.2: the K/C runs, below)

WALK_DATA (or FLYLOC_DATA) is the folder that already holds the ADS-B day (adsb/...), the region cache and the type
table; runs read it and write their own outputs to DEV_OUT/runs/<clip>/<mode>/. DEV_CACHE (default DEV_OUT/cache)
holds the terrain tiles, map tiles and MathJax every run shares. A finished run (done or stopped) is not repeated
unless --force, which also re-picks TS01/TS04; a failed one (perhaps a passing fetch failure) is run again on the
next invocation. --rebuild makes dev/prepare.py rebuild the spectrograms instead of reusing work/'s.
dev/determinism.sh runs the matrix twice (PYTHONHASHSEED 1 and 2) and compares the golden hashes.

v3.2 modes K and C (PLAN_v3.2 §1, PR-5 "Check with DEV_TRUTH"; stage 5e; v3.2.1, PLAN_v3.2-exact). A clips.json mode
with "inputs": true gives its start in an inputs.json (modes.py's schema: {start_utc, tol_s, source}), written to
DEV_OUT/runs/<clip>/<mode>/inputs.json and named to run.sh by INPUTS, never written into config.json (the copy's
configs keep no clock at all, as in mode A: common.kc_run refuses a v3.1 clock beside INPUTS). The start follows the
same given_start() rules as the clock modes:
    k3    tol 3 s, the true start                          the exact route: C
    k15   tol 15 s, the start 10 s late                    C at what was mode K's largest tolerance (15 s)
    c60   tol 60 s, the start floored to the minute        C   (PLAN_v3.2 §4 condition 4)
v3.2.1: every start up to an hour is mode C's (modes.plan). Until v3.3 mode K was the fallback run.sh ran when the
picker stopped with "the search needs two" (a clip with no v3.1 pick to copy, re-picked and stopped), over the starts
with tol <= 15 s; v3.3 PR-A parks it (PARKED_MODE_K.md), so every K/C mode on a stopped pick is "stopped". The run's
"kind" is the mode that ran (the K/C folder with a result_k.json, C first: kc_primary; a K folder only in records made
before v3.3).
(the v3.1 clock modes tau3/tau15/tau60 stay as they were: tau3 reproduces the committed known-start records).
With INPUTS, run.sh runs mode A's picker and step 1, and its steps 2-5 only with WITH_A=1 (which regress never
passes: STRIP_ENV) or when a start is beyond an hour. When the clip's "none" run is done in the same DEV_OUT, the
run's walk folder is seeded with a COPY of the none run's mode A work folder (walk/us/NAME/, less its report/) and its
step logs (walk/NAME.*.log, which the reports and the K/C verdict read), so the K/C verdict reads mode A's result as
when mode A ran earlier; run.json says "mode_a_from": "none" (else null, and the verdict says mode A did not run).
A real copy, not hard links: run.sh rewrites files in that folder (step 1's log, the reports), and a write through a
hard link would change the none run's file too.
The K/C run tags are salted by modes.kc_salt (HMAC over the inputs, WALK_DATA/.kc_salt). Each run has its own
WALK_DATA (its walk/), so one salt per DEV_CACHE is kept (DEV_CACHE/.kc_salt, made by modes.kc_salt's own code on
first use) and copied into each run's walk/ before run.sh: two DEV_OUTs sharing a DEV_CACHE then get the same tags
(dev/golden.py names a tag folder "K-<tag>" or "C-<tag>" either way, and records the salt's SHA-256 with the
environment). The salt never enters git, metrics.json or a summary.
A K/C run is "done" when its result_k.json (kt_verdict.py, WALK/us/NAME/<K|C>-<tag>/) exists, "failed" otherwise
(with the last step run.log names), "refused" when modes.day_check refuses the given start (off the recording's ADS-B
day: checked before run.sh, and read from run.log if run.sh refuses it), "skipped" without DEV_TRUTH. run.json records
per K/C folder its verdict (the "VERDICT (C): ..." text), table row, "located", the offset scan's flag, E[others],
best p_luck, the run's own verdict (kc_verdict), whether mode A's result was there (a_ran) and mode A's verdict.
Graded (DEV_TRUTH): the error (km) of the located answer and of the best answer (kc_answer), located_wrong (located,
more than WRONG_KM off), the answers' clock errors (metrics.json and summary.txt only), and for mode C where the true
pair got to (pair_stage on the C folder: steps 2-5 write the same files there). Mode K's ranked_k.json is not graded
for the pair (its seeds are single fly-overs, not pairs). Without DEV_TRUTH every K/C mode is skipped. summary.txt and
summary_pr.txt gain a K/C table; summary_pr.txt has the verdict (offsets in seconds blanked), the answer count,
E[others] and the error distance. (The wrong-time and wrong-date runs, --wrong-time and --wrong-date, are gone in
v3.2.1: PLAN_v3.2-exact §5.5.)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
US = HERE.parent
REPO = US.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(US))

# HOLD_TOL (s): a heard pass and a kept fit are the same pass within this (step 5's match rule). Both come from
# settings.py, which does no I/O (v3.2 PR-3; common.py is not imported: it reads a config at import). modes.py (v3.2:
# the inputs.json schema, the run tags' salt, day_check) does no I/O at import either
import modes
from settings import CONUS, HOLD_TOL

WRONG_KM = 5.0                     # PLAN_v3.2.md: a "located" farther off than this is a confident wrong answer
# Never passed to a dev run: the custody variables, and every override of what v3.1 reads by default
STRIP_ENV = ("DEV_TRUTH", "ANSWER_KEY_FILE", "ANSWER_KEY", "START_UTC", "CLOCK_TOL", "SPEC", "RECORDING",
             "SCORE_STEADY", "REC_ROOT", "EVENT_EXEMPT_S", "INPUTS", "INPUTS_MODE",
             "WITH_A",                   # v3.2.1: a K/C run's mode A is the none run (seeded), never rerun
             "STEP4_PRUNE")              # PR #16: changes the fine pass's pairs (STEP4_MODE / _WORKERS pass through)
# KC_PASS_TEST (v3.2 PR-5f) passes through, as STEP4_MODE does: mode A never reads it, and a K/C run records it in
# evidence_k.json and result_k.json. Use a DEV_OUT of its own per value: regress does not repeat a finished run and
# wipes any other run's folder before run.sh, so run.sh's refusal of a folder made under another value never fires
# here; grade_kc refuses a K/C result made under another value (kc_pass_test_of)
STRIP_PREFIX = ("QUIET_", "HEARD_")    # common.OVERRIDE_PREFIXES; with STRIP_ENV's EVENT_EXEMPT_S and STEP4_PRUNE,
                                       # every name of common.frozen_overrides() but KC_PASS_TEST (passed through)


def load_clips(path=HERE / "clips.json"):
    d = json.loads(Path(path).read_text())
    return d["clips"], d["modes"]


# ---- custody ------------------------------------------------------------------------------------------------

def inside_repo(path):
    p = Path(path).expanduser().resolve()
    return p == REPO or REPO in p.parents


def refuse_inside(path, what):
    if inside_repo(path):
        raise SystemExit(f"regress: {what} resolves inside the repository ({Path(path).expanduser().resolve()}); "
                         "keep it outside git")
    return Path(path).expanduser().resolve()


def _utc(x):
    if isinstance(x, (int, float)):
        return float(x)
    import numpy as np
    return np.datetime64(str(x).rstrip("Z"), "ms").astype("int64") / 1000.0


def load_truth(path, ids):
    """DEV_TRUTH, checked: outside the repository, dev clips only, every entry with a site and a start time."""
    p = refuse_inside(path, "DEV_TRUTH")
    d = json.loads(p.read_text())
    if not isinstance(d, dict):
        raise SystemExit("regress: DEV_TRUTH must be a JSON object {clip id: entry}")
    extra = sorted(set(d) - set(ids))
    if extra:
        raise SystemExit(f"regress: DEV_TRUTH holds clip ids outside the dev set ({', '.join(extra)}); refusing. "
                         "It may hold only the clips of dev/clips.json")
    out = {}
    for k, e in d.items():
        miss = [f for f in ("lat", "lon", "rec_start_utc") if f not in e]
        if miss:
            raise SystemExit(f"regress: DEV_TRUTH {k} lacks {', '.join(miss)}")
        out[k] = dict(e, lat=float(e["lat"]), lon=float(e["lon"]), rec_start_utc=_utc(e["rec_start_utc"]),
                      pair=[str(x) for x in e.get("pair", [])], heard=list(e.get("heard", [])))
    return out


def clean_env(extra):
    env = {k: v for k, v in os.environ.items() if k not in STRIP_ENV and not k.startswith(STRIP_PREFIX)}
    env.update({k: str(v) for k, v in extra.items()})
    return env


# ---- recordings ---------------------------------------------------------------------------------------------

def copy_recording(src, dst):
    """The picker's files only: no answer key, no old results."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("answer_key.json", "results*", "__pycache__"))
    return dst


def configs(rec):
    return [rec / "config.json"] + sorted(rec.glob("S*/config.json"))


def set_clock(rec, start=None, tol=None):
    """Mode A: no clock entry. A clock mode: clock = {rec_start_utc, tol_s} in config.json and every S<k>/config.json
    (pick_events.py --start-utc writes the same entry, plus the given text)."""
    for p in configs(rec):
        cfg = json.loads(p.read_text())
        cfg.pop("clock", None)
        if start is not None:
            cfg["clock"] = {"rec_start_utc": float(start), "tol_s": float(tol)}
        p.write_text(json.dumps(cfg, indent=1))


def kept_fits(rec):
    """(name, heard-closest time in s) of every fly-over the picker kept, as step 5's flyovers() lists them."""
    cfg = json.loads((rec / "config.json").read_text())
    if cfg.get("flyovers"):
        return [(f["name"], float(f["t"])) for f in cfg["flyovers"]]
    out = []
    for p in cfg["events"]:
        e = json.loads((rec / p).read_text())
        out.append((p.rsplit(".", 1)[0], float(e["fit"]["t_cpa_rx"])))
    hol = cfg.get("holdouts") or [{"t": float(x)} for x in cfg.get("holdout_s", [])]
    out += [((h.get("fit") or f"H{k + 1}").rsplit(".", 1)[0], float(h["t"])) for k, h in enumerate(hol)]
    return out


def last_line(path):
    try:
        lines = [ln.strip() for ln in Path(path).read_text(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return ""
    return lines[-1] if lines else ""


# ---- grading ------------------------------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def picker_scores(kept_t, heard_t, tol=HOLD_TOL):
    """Recall (heard passes with a kept fit within tol) and precision (kept fits with a heard pass within tol)."""
    hit_h = [any(abs(k - h) <= tol for k in kept_t) for h in heard_t]
    hit_k = [any(abs(k - h) <= tol for h in heard_t) for k in kept_t]
    return {"heard": len(heard_t), "kept": len(kept_t),
            "recall": sum(hit_h) / len(hit_h) if hit_h else None,
            "precision": sum(hit_k) / len(hit_k) if hit_k else None,
            "missed_t": [h for h, ok in zip(heard_t, hit_h) if not ok],
            "unmatched_kept_t": [k for k, ok in zip(kept_t, hit_k) if not ok]}


def _consistent(ranked):
    return [r for r in ranked if r["trace_check"]["consistent"] is not False]


def pair_stage(work, icao, pair):
    """Where the true pair (E1's plane, E2's plane) got to in the primary search, as step 4's grading reports it."""
    import numpy as np
    out = {"step2": None, "step3": None, "coarse_rank": None, "n_scored": None, "fine_rank": None,
           "step5_candidate": None, "finalist": None, "order": "as given"}
    if len(pair) != 2:
        return out

    icao = np.char.lower(np.asarray(icao).astype(str))       # ICAO addresses compared without case, everywhere
    pair = [str(x).lower() for x in pair]
    same = lambda r: [str(r["hex1"]).lower(), str(r["hex2"]).lower()] == list(pair)

    def rows(path, p):
        if not path.exists():
            return None
        with np.load(path) as Q:
            return np.flatnonzero((icao[Q["row_a"]] == p[0]) & (icao[Q["row_b"]] == p[1]))

    in2 = rows(work / "pairs.npz", pair)
    if in2 is not None and not in2.size and rows(work / "pairs.npz", pair[::-1]).size:
        pair, out["order"] = pair[::-1], "reversed"       # the key's order is E2, E1: grade the pair either way
        in2 = rows(work / "pairs.npz", pair)
    in3 = rows(work / "pairs_quiet.npz", pair)
    out["step2"] = None if in2 is None else bool(in2.size)
    out["step3"] = None if in3 is None else bool(in3.size)
    if in3 is not None and in3.size and (work / "coarse.npz").exists():
        with np.load(work / "coarse.npz") as Z:
            order = Z["order"]
        out["coarse_rank"], out["n_scored"] = int(np.flatnonzero(order == in3[0])[0]) + 1, int(order.size)
    if (work / "ranked.json").exists():
        cons = _consistent(json.loads((work / "ranked.json").read_text()))
        fin = [i for i, r in enumerate(cons) if same(r)]
        out["fine_rank"] = fin[0] + 1 if fin else None
    if (work / "holdout.json").exists():
        H = json.loads((work / "holdout.json").read_text())
        cands = H.get("candidates", [])
        idx = [i for i, r in enumerate(cands) if same(r)]
        out["step5_candidate"] = bool(idx)
        out["finalist"] = any(i in H.get("finalists", []) for i in idx)
    return out


NO_FINALIST = "VERDICT: not located: no candidate reproduces the traced curves"   # step5_holdout.py, early return


def outcome(work, log=None):
    """Verdict, finalists and E[others] from step 5's holdout.json (None when step 5 did not finish). Step 5 writes
    no holdout.json when no search has a finalist: then its log's VERDICT line is the verdict, with 0 finalists."""
    p = work / "holdout.json"
    if not p.exists():
        try:
            text = Path(log).read_text(errors="replace") if log else ""
        except OSError:
            text = ""
        lines = text.splitlines()
        if NO_FINALIST in lines and "Traceback" not in text:
            return {"verdict": NO_FINALIST[len("VERDICT: "):], "n_finalists": 0, "e_others": None,
                    "best_p_luck": None, "finalists": [], "n_candidates": 0}
        return None
    H = json.loads(p.read_text())
    fin = [H["candidates"][i] for i in H.get("finalists", [])]
    return {"verdict": H["verdict"], "n_finalists": len(fin), "e_others": H.get("expected_chance_others"),
            "best_p_luck": H.get("best_p_luck"), "finalists": fin, "n_candidates": len(H.get("candidates", []))}


# ---- v3.2 K/C runs: their outcome and grading -------------------------------------------------------------------

KC_FOLDER = re.compile(rf"^[KC]-[0-9a-f]{{{modes.HASH_LEN}}}$")    # modes.work_dir's tag folder
_TAG = re.compile(rf"\b([KC])-[0-9a-f]{{{modes.HASH_LEN}}}\b")


def untag(text):
    """A text with every K/C run tag (K-<12 hex>) written K-<tag>: the tag is salted per DEV_CACHE, and step names
    in run.log ("<tag>.seed") carry it; metrics and summaries name the mode, never the tag."""
    return _TAG.sub(r"\1-<tag>", text) if isinstance(text, str) else text


def kc_folders(work):
    """The K/C tag folders of a run's mode A work folder (WALK/us/NAME/<K|C>-<tag>/), sorted by name."""
    work = Path(work)
    return sorted(p for p in work.glob("[KC]-*") if p.is_dir() and KC_FOLDER.match(p.name)) if work.is_dir() else []


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None



# ---- (fit - truth) / sigma: is a fit's sigma calibrated? (PLAN_v3.2 PR-5: "reported as a check, never as a setting";
# 5d review) -----------------------------------------------------------------------------------------------------

PULL_KEYS = (("v", "v"), ("d", "d"), ("t_cpa_rx", "t"))    # fit key, DEV_TRUTH heard key
PULL_BIG = 3.0                   # |pull| beyond 3: a 3 sigma miss (afg search_constraints' nsig), reported as a share


def picker_fit_dicts(rec):
    """(name, afg fit) of every kept fly-over with a fit file (config.json's events and hold-outs with "fit")."""
    rec = Path(rec)
    cfg = json.loads((rec / "config.json").read_text())
    paths = list(cfg.get("events", [])) + [h["fit"] for h in cfg.get("holdouts") or [] if h.get("fit")]
    out = []
    for path in paths:
        e = json.loads((rec / path).read_text())
        out.append((Path(path).stem, e["fit"]))
    return out


def measured_fit_dicts(kc_folder):
    """(tag, afg fit) of every K-measured row with a fit that K could use (measured or merged; kt_measure.py)."""
    p = Path(kc_folder) / "measure" / "measure_k.json"
    doc = _read(p) or {}
    return [(r["tag"], r["fit"]) for r in doc.get("rows") or []
            if r.get("status") in ("measured", "merged") and r.get("fit")]


def fit_pulls(fits, heard, tol=HOLD_TOL):
    """Each fit matched to the heard pass of DEV_TRUTH nearest its closest-approach time, within tol (HOLD_TOL, the
    pipeline's own match rule): its pulls (fit - truth) / sigma for v, d and t (t: the fit's heard closest approach,
    t_cpa_rx, against the truth's heard t, both in recording seconds). A quantity with no truth value or no finite
    sigma has none. Rows hold no site, aircraft or absolute time."""
    hs = [h for h in heard if isinstance(h.get("t"), (int, float))]
    rows = []
    for name, f in fits:
        t = f.get("t_cpa_rx")
        if not isinstance(t, (int, float)) or not hs:
            continue
        h = min(hs, key=lambda x: abs(float(x["t"]) - t))
        if abs(float(h["t"]) - t) > tol:
            continue
        sig = f.get("sigma") or {}
        row = {"fit": name, "n_eff": f.get("n_eff")}
        for fk, hk in PULL_KEYS:
            x, y, s = f.get(fk), h.get(hk), sig.get(fk)
            ok = all(isinstance(z, (int, float)) and math.isfinite(z) for z in (x, y, s)) and s > 0
            row[hk] = (float(x) - float(y)) / float(s) if ok else None
        rows.append(row)
    return rows


def pull_summary(rows):
    """Per quantity: how many pulls, their median |pull| and the share beyond PULL_BIG (for a calibrated sigma about
    0.67 and 0.3 %). What may be committed: aggregates only."""
    out = {}
    for _, hk in PULL_KEYS:
        xs = sorted(abs(r[hk]) for r in rows if r.get(hk) is not None)
        out[hk] = {"n": len(xs), "median_abs": xs[len(xs) // 2] if xs else None,
                   "share_beyond_3": sum(x > PULL_BIG for x in xs) / len(xs) if xs else None}
    return out


def pull_lines(metrics):
    """DEV_OUT/pulls.txt: the aggregates per run and fit list (picker's, K's measured)."""
    out = [f"{'clip':16s} {'mode':6s} {'fits':10s} " + " ".join(f"{k:>18s}" for _, k in PULL_KEYS),
           f"{'':34s}" + " ".join(f"{'n  med|p|  >3':>18s}" for _ in PULL_KEYS)]
    f = lambda x, fmt: (fmt % x) if isinstance(x, (int, float)) else "-"
    for m in metrics:
        for which, g in (m.get("pulls") or {}).items():
            sm = g["summary"]
            out.append(f"{m['clip']:16s} {m['mode']:6s} {which:10s} " + " ".join(
                f"{sm[k]['n']:>3d} {f(sm[k]['median_abs'], '%6.2f'):>6s} {f(sm[k]['share_beyond_3'], '%6.2f'):>6s}"
                for _, k in PULL_KEYS))
    return out

def kc_outcome(folder):
    """One K/C folder's outcome from its result_k.json (kt_verdict.py), or None when it has none: the K/C verdict
    (the text after "VERDICT (C): "), its row of the verdict table (kt_verdict.decide), whether it is located, the
    offset scan's flag, E[others], best p_luck, the run's own verdict (kc_verdict, before the checks), whether mode A's
    result was there (a_ran) and mode A's verdict. Also the answer count (evidence_k.json) and, for
    mode C, step 5's finalist count in the C folder (its holdout.json). No site, start or aircraft."""
    folder = Path(folder)
    R = _read(folder / "result_k.json")
    if R is None:
        return None
    ev = _read(folder / "evidence_k.json")
    hold = _read(folder / "holdout.json")
    return {"folder": folder.name, "mode": R.get("mode") or folder.name[0], "verdict": R.get("verdict"),
            "row": R.get("row"), "located": R.get("located") is not None, "kc_verdict": R.get("kc_verdict"),
            "scan_flagged": (R.get("scan") or {}).get("flagged") if R.get("scan") is not None else None,
            "e_others": R.get("e_others"), "best_p_luck": R.get("best_p_luck"),
            "a_ran": (R.get("mode_a") or {}).get("ran"), "verdict_a": (R.get("mode_a") or {}).get("verdict"),
            "n_answers": len(ev.get("answers", [])) if ev else None,
            "n_finalists": len(hold.get("finalists", [])) if hold else None}


def kc_primary(man):
    """The run.json entry of the K/C folder that ran (v3.2.1: the C run, or the K fallback when the pick stopped):
    the one of the run's kind (man["kind"]) when it has a result, else the first with one, C before K; None."""
    kcs = man.get("kc") or []
    return next((k for k in kcs if k["mode"] == man.get("kind")), None) or \
        next((k for m in ("C", "K") for k in kcs if k["mode"] == m), None)


FLAG_ROWS = (2, 4)     # kt_verdict.decide's table: "conflict: given time suspect" and "the given time is not supported"


def kc_pass_test_of(result_path, R, environ=None):
    """v3.2 PR-5f: refuse (SystemExit) to grade a K/C result made under another KC_PASS_TEST than this run's. regress
    does not repeat a finished run, so a DEV_OUT reused with another value would grade the old verdict as new.
    R: the result_k.json dict ({} for none, not checked); a file without the key takes its evidence_k.json's mode
    (modes.recorded_pass_tests)."""
    if not R:
        return
    want = modes.pass_test_mode(modes.kc_pass_test(os.environ if environ is None else environ))
    got = modes.recorded_pass_tests(Path(result_path).parent).get(Path(result_path), "heard")
    if got != want:
        raise SystemExit(f"regress.py: {result_path} was made with KC_PASS_TEST={got!r}, this run's is {want!r}: use a "
                         "DEV_OUT of its own per value (or --force)")


def grade_kc(man, truth, icao):
    """metrics.json entry of a K/C run (clips.json "inputs": true). Per K/C folder: its outcome (kc_outcome, from
    run.json) and, with DEV_TRUTH, the error (km) of the located answer (result_k.json "located") and of the best
    answer ("kc_answer"), located_wrong (located and more than WRONG_KM off), their clock errors (s; metrics.json
    and summary.txt only: next to a logged start they give the true one back), and for mode C where the true pair got
    to (pair_stage on the C folder, whose steps 2-5 write the same files as mode A's). Mode K is not graded for the
    pair (its seeds are single fly-overs). "given_flagged" (with or without DEV_TRUTH): the K/C result is row 2
    ("conflict: given time suspect") or row 4 ("the given time is not supported") of kt_verdict.decide's table, the
    two rows that say the given time is wrong; every run here is given the right time, so a flag is a false alarm
    (row 3 is neither). The row's own fields are the folder that ran (kc_primary)."""
    rd = Path(man["dir"])
    work = rd / "walk" / "us" / man["name"]
    m = {k: man.get(k) for k in ("clip", "mode", "kind", "tol_s", "given_offset_s", "status", "verdict",
                                 "verdict_a", "seconds", "reports_ok", "mode_a_from")}
    m["inputs"] = True
    kcs = []
    for k in man.get("kc") or []:
        g = {x: k.get(x) for x in ("mode", "row", "located", "kc_verdict", "scan_flagged", "e_others",
                                   "best_p_luck", "n_answers", "n_finalists", "a_ran", "verdict_a")}
        g["verdict"] = untag(k.get("verdict"))
        g["given_flagged"] = k.get("row") in FLAG_ROWS if k.get("row") is not None else None
        R = _read(work / k["folder"] / "result_k.json") or {}
        kc_pass_test_of(work / k["folder"] / "result_k.json", R)
        if truth is not None:
            for key, ans in (("located", R.get("located")), ("answer", R.get("kc_answer"))):
                if ans:
                    g[f"{key}_error_km"] = haversine_km(truth["lat"], truth["lon"], ans["lat"], ans["lon"])
                    g[f"{key}_clock_err_s"] = float(ans["rec_start_utc"]) - truth["rec_start_utc"]
            g["located_wrong"] = bool(g["located"] and g.get("located_error_km", 0.0) > WRONG_KM)
            if k["mode"] == "C" and icao is not None and truth.get("pair"):
                g["true_pair"] = pair_stage(work / k["folder"], icao, truth["pair"])
            if k["mode"] == "K":                             # K's measured fits: (fit - truth) / sigma, a check only
                rows = fit_pulls(measured_fit_dicts(work / k["folder"]), truth.get("heard", []))
                if rows:
                    m.setdefault("pulls", {})["k_measured"] = {"rows": rows, "summary": pull_summary(rows)}
        kcs.append(g)
    m["kc"] = kcs
    if truth is not None and man.get("kind") == "K":
        rec = rd / "rec" / man["name"]
        if (rec / "config.json").exists():
            rows = fit_pulls(picker_fit_dicts(rec), truth.get("heard", []))
            if rows:
                m.setdefault("pulls", {})["picker"] = {"rows": rows, "summary": pull_summary(rows)}
    p = next((g for g in kcs if g["mode"] == man.get("kind")), None)
    if p is not None:
        m.update({x: p.get(x) for x in ("row", "located", "n_answers", "n_finalists", "e_others", "best_p_luck",
                                        "scan_flagged", "given_flagged", "a_ran")})
        for x in ("answer_error_km", "located_error_km", "located_wrong", "answer_clock_err_s", "true_pair"):
            if x in p:
                m[x] = p[x]
        if "answer_error_km" in p:
            m["error_km"] = p["answer_error_km"]
    return m


def grade_run(man, truth, icao):
    """metrics.json entry of one run. Never holds a site or an aircraft: distances, ranks and rates only."""
    if man.get("inputs"):                          # v3.2 K/C run (its mode A is the clip's "none" row)
        return grade_kc(man, truth, icao)
    rd = Path(man["dir"])
    work = rd / "walk" / "us" / man["name"]
    m = {k: man.get(k) for k in ("clip", "mode", "tol_s", "given_offset_s", "status", "verdict", "seconds",
                                 "reports_ok")}
    o = outcome(work, rd / "walk" / f"{man['name']}.holdout.log") if man.get("status") == "done" else None
    if o:
        m.update(n_finalists=o["n_finalists"], e_others=o["e_others"], best_p_luck=o["best_p_luck"],
                 n_candidates=o["n_candidates"])
    if truth is None:
        return m
    rec = rd / "rec" / man["name"]
    if (rec / "config.json").exists():
        m["picker"] = picker_scores([t for _, t in kept_fits(rec)], [float(h["t"]) for h in truth.get("heard", [])])
        rows = fit_pulls(picker_fit_dicts(rec), truth.get("heard", []))
        if rows:                                   # (fit - truth) / sigma: a check, never a setting (PLAN PR-5)
            m["pulls"] = {"picker": {"rows": rows, "summary": pull_summary(rows)}}
    if o and o["finalists"]:
        a = o["finalists"][0]
        m["error_km"] = haversine_km(truth["lat"], truth["lon"], a["lat"], a["lon"])
        m["clock_err_s"] = float(a["rec_start_utc"]) - truth["rec_start_utc"]
        m["located_wrong"] = o["verdict"].startswith("located") and m["error_km"] > WRONG_KM
    if (work / "ranked.json").exists():
        cons = _consistent(json.loads((work / "ranked.json").read_text()))
        if cons:
            m["top_audio_error_km"] = haversine_km(truth["lat"], truth["lon"], cons[0]["lat"], cons[0]["lon"])
    if icao is not None and truth.get("pair"):
        m["true_pair"] = pair_stage(work, icao, truth["pair"])
    return m


def region_icao(data, date):
    """ICAO addresses of the day's region cache (only that array is read)."""
    import numpy as np
    os.environ["FLYLOC_DATA"] = str(data)
    sys.path.insert(0, str(REPO / "flyover-locate"))
    from flyloc import adsb
    p = adsb.cache_path(date, CONUS)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        return z["icao"]


def summary_pr_lines(metrics):
    """What may be committed or pasted into a PR (PLAN_v3.2.md, PR-1 "Effect"): per run, the verdict, the finalist
    count, E[others] and the error distance. Nothing else: no clock error, ranks or picker scores."""
    head = f"{'clip':16s} {'mode':6s} {'fin':>3s} {'E[oth]':>6s} {'err km':>8s} verdict"
    out = [head, "-" * len(head)]
    f = lambda x, fmt: (fmt % x) if isinstance(x, (int, float)) and x is not None else "-"
    for m in metrics:
        if m.get("inputs"):                        # v3.2 K/C rows: their own table, below
            continue
        out.append(f"{m['clip']:16s} {m['mode']:6s} {f(m.get('n_finalists'), '%d'):>3s} "
                   f"{f(m.get('e_others'), '%.3f'):>6s} {f(m.get('error_km'), '%.2f'):>8s} "
                   f"{(m.get('verdict') or m.get('status') or '')[:70]}")
    kc = [m for m in metrics if m.get("inputs")]
    if kc:
        out += ["", *summary_pr_kc_lines(kc)]
    return out


_SECONDS = re.compile(r"[+-]?\d+(\.\d+)?(?= s\b)")


def redact_seconds(text):
    """A K/C verdict with every number of seconds blanked ("best offset +3597 s" -> "best offset <n> s", "starts +12 s
    apart" -> "<n> s"): an offset next to the given start's public rule (k15 is 10 s late) is the answer's clock
    error, which summary_pr.txt never shows. Distances, counts and E[others] stay."""
    return _SECONDS.sub("<n>", text or "")


def summary_pr_kc_lines(metrics):
    """summary_pr.txt's K/C table (v3.2): per run, the K/C verdict (seconds blanked: redact_seconds), the answer
    count, E[others] and the error distance of the best answer. Never a clock error, an offset in seconds, a tag, a
    site or an aircraft."""
    head = f"{'clip':16s} {'mode':8s} {'K/C':3s} {'ans':>3s} {'E[oth]':>6s} {'err km':>8s} verdict (K/C)"
    out = [head, "-" * len(head)]
    f = lambda x, fmt: (fmt % x) if isinstance(x, (int, float)) and x is not None else "-"
    for m in metrics:
        kind = m.get("kind") or "-"
        v = redact_seconds(untag(m.get("verdict") or m.get("status")))
        out.append(f"{m['clip']:16s} {m['mode']:8s} {kind:3s} {f(m.get('n_answers'), '%d'):>3s} "
                   f"{f(m.get('e_others'), '%.3f'):>6s} {f(m.get('error_km'), '%.2f'):>8s} {v[:120]}")
    return out


def summary_kc_lines(metrics):
    """summary.txt's K/C table (v3.2; it stays in DEV_OUT): per run the K/C verdict, its table row, answer count,
    E[others], best p_luck, the offset scan's flag, whether the given time was flagged (given_flagged: rows 2 and 4),
    whether mode A's result was there (A), the error (km) of the best and of the located answer, the best answer's
    clock error (s) and located_wrong. No sites, aircraft, tags or times."""
    head = (f"{'clip':16s} {'mode':8s} {'K/C':3s} {'row':>3s} {'ans':>3s} {'E[oth]':>6s} {'p_luck':>8s} "
            f"{'scan':4s} {'flag':4s} {'A':1s} {'err km':>8s} {'loc km':>8s} {'clk s':>7s} "
            f"{'wrong':5s} verdict (K/C) | mode A")
    out = [head, "-" * len(head)]
    f = lambda x, fmt: (fmt % x) if isinstance(x, (int, float)) and x is not None else "-"
    yn = lambda x: "-" if x is None else ("y" if x else "n")
    for m in metrics:
        out.append(f"{m['clip']:16s} {m['mode']:8s} {m.get('kind') or '-':3s} {f(m.get('row'), '%d'):>3s} "
                   f"{f(m.get('n_answers'), '%d'):>3s} {f(m.get('e_others'), '%.3f'):>6s} "
                   f"{f(m.get('best_p_luck'), '%.2e'):>8s} "
                   f"{yn(m.get('scan_flagged')):4s} {yn(m.get('given_flagged')):4s} {yn(m.get('a_ran')):1s} "
                   f"{f(m.get('error_km'), '%.2f'):>8s} "
                   f"{f(m.get('located_error_km'), '%.2f'):>8s} {f(m.get('answer_clock_err_s'), '%+.1f'):>7s} "
                   f"{yn(m.get('located_wrong')):5s} "
                   f"{(m.get('verdict') or m.get('status') or '')[:90]} | {(m.get('verdict_a') or '-')[:50]}")
    return out


def summary_lines(metrics):
    """The full table (no sites, aircraft or times, but clock errors and ranks): it stays in DEV_OUT. A clock error
    next to a logged finalist start gives the true start back, so a PR gets summary_pr_lines instead."""
    head = f"{'clip':16s} {'mode':6s} {'fin':>3s} {'E[oth]':>6s} {'err km':>8s} {'clk s':>6s} {'rec':>4s} " \
           f"{'prec':>4s} {'true pair (s2 s3 coarse fine F)':32s} verdict"
    out = [head, "-" * len(head)]
    f = lambda x, fmt: (fmt % x) if isinstance(x, (int, float)) and x is not None else "-"
    for m in metrics:
        if m.get("inputs"):                        # v3.2 K/C rows: their own table, below
            continue
        tp = m.get("true_pair") or {}
        yn = lambda x: "-" if x is None else ("y" if x else "n")
        stage = (f"{yn(tp.get('step2'))} {yn(tp.get('step3'))} {f(tp.get('coarse_rank'), '%d')} "
                 f"{f(tp.get('fine_rank'), '%d')} {yn(tp.get('finalist'))}") if tp else "-"
        pk = m.get("picker") or {}
        out.append(f"{m['clip']:16s} {m['mode']:6s} {f(m.get('n_finalists'), '%d'):>3s} "
                   f"{f(m.get('e_others'), '%.3f'):>6s} {f(m.get('error_km'), '%.2f'):>8s} "
                   f"{f(m.get('clock_err_s'), '%+.1f'):>6s} {f(pk.get('recall'), '%.2f'):>4s} "
                   f"{f(pk.get('precision'), '%.2f'):>4s} {stage:32s} "
                   f"{(m.get('verdict') or m.get('status') or '')[:70]}")
    kc = [m for m in metrics if m.get("inputs")]
    if kc:
        out += ["", *summary_kc_lines(kc)]
    return out


# ---- running ------------------------------------------------------------------------------------------------

def _link(target, link):
    target.mkdir(parents=True, exist_ok=True)
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(target, target_is_directory=True)


def prepare_clip(clip, c, dev_out, py, rebuild=False):
    """dev/prepare.py for a committed recording: its spectrograms and boxes in work/, checked against the config
    (rebuild: the spectrograms too, not only when missing). The log names each spectrogram's SHA-256."""
    log = dev_out / "prepare" / f"{clip}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        rc = subprocess.run([py, "-u", str(HERE / "prepare.py"), clip, *(["--rebuild"] if rebuild else [])], cwd=US,
                            env=clean_env({}), stdout=fh, stderr=subprocess.STDOUT).returncode
    return rc == 0, log


def pin_type_table(data):
    """The aircraft type table in flyloc's data folder, fetched now if missing (not by the first run that needs it,
    partway through the matrix), and its SHA-256 printed; golden.json records it too."""
    p = Path(data) / "icao_aircraft_types2.json"
    if not p.exists():
        print(f"  type table missing in {data}: fetching it before the runs", flush=True)
        old = os.environ.get("FLYLOC_DATA")
        try:
            os.environ["FLYLOC_DATA"] = str(data)
            sys.path.insert(0, str(REPO / "flyover-locate"))
            from flyloc import adsb
            adsb.type_table()
        except Exception as e:                          # the runs fetch it themselves (or fail and say so)
            print(f"  could not fetch the type table ({type(e).__name__}: {e}); a run will try again", flush=True)
            return None
        finally:
            os.environ.pop("FLYLOC_DATA") if old is None else os.environ.__setitem__("FLYLOC_DATA", old)
    from golden import sha256_file
    sha = sha256_file(p)
    print(f"  type table {p.name}: sha256 {sha[:16]}", flush=True)
    return sha


def repick(clip, c, dev_out, py, force=False):
    """pick_events.py into DEV_OUT/picks (REC_ROOT), once per DEV_OUT (again with force). Returns (recording folder
    or None, reason)."""
    root = dev_out / "picks"
    rec = root / c["pick"]
    if force and rec.exists():
        shutil.rmtree(rec)
    if (rec / "config.json").exists():
        return rec, None
    root.mkdir(parents=True, exist_ok=True)
    log = root / f"{c['pick']}.pick.log"
    print(f"  re-picking {clip} as {c['pick']} (log {log})", flush=True)
    with open(log, "w") as fh:
        subprocess.run([py, "-u", str(US / "pick_events.py"), str(REPO / c["audio"]), "--name", c["pick"], "--date",
                        c["date"]], cwd=US, env=clean_env({"REC_ROOT": root}), stdout=fh, stderr=subprocess.STDOUT)
    if (rec / "config.json").exists():
        return rec, None
    return None, last_line(log) or "the picker wrote no config"


FINISHED = ("done", "stopped", "refused")   # not repeated without --force; "failed" (maybe a passing fetch) is
                                            # retried. "refused" (v3.2): modes.day_check refuses the given start


def finished(dev_out, clip, mode, also=()):
    """The finished run's manifest (status in FINISHED or also), or None."""
    p = dev_out / "runs" / clip / mode / "run.json"
    man = json.loads(p.read_text()) if p.exists() else None
    return man if man and man.get("status") in (*FINISHED, *also) else None


START_RULES = ("exact", "offset", "floor_minute")


def given_start(true_start, mode):
    """(start given to a clock or K/C mode, its offset from the truth in s) by the mode's "start" rule in clips.json.
    exact, offset and floor_minute stay inside tol_s (else SystemExit)."""
    rule = mode.get("start", "exact")
    true_start = float(true_start)
    if rule == "exact":
        given = true_start
    elif rule == "offset":
        given = true_start + float(mode["offset_s"])
    elif rule == "floor_minute":
        given = math.floor(true_start / 60.0) * 60.0
    else:
        raise SystemExit(f"regress: clips.json mode start rule {rule!r} is not one of {', '.join(START_RULES)}")
    if abs(given - true_start) > float(mode["tol_s"]):
        raise SystemExit(f"regress: a {rule} start is {given - true_start:+.1f} s off, outside tol_s {mode['tol_s']}")
    return given, round(given - true_start, 3)


def run_one(clip, mode, c, tol, src, pick_reason, start, dev_out, data, cache, py, force, offset=None, mspec=None,
            no_start=None):
    """One blind run.sh run on a copy; returns its manifest (also written to its run.json). start: the start the
    clock mode gives (offset: how far that is from the truth, s). mspec: the mode's clips.json entry; a v3.2 K/C mode
    ("inputs": true) goes to run_kc (no_start: why start is None, when not for want of DEV_TRUTH)."""
    if mspec and mspec.get("inputs"):
        return run_kc(clip, mode, mspec, c, src, pick_reason, start, dev_out, data, cache, py, force, offset,
                      no_start)
    rd = dev_out / "runs" / clip / mode
    mpath = rd / "run.json"
    if not force and (man := finished(dev_out, clip, mode)):
        return man
    if rd.exists():
        shutil.rmtree(rd)
    rd.mkdir(parents=True)
    name = c.get("recording") or c["pick"]
    man = {"clip": clip, "mode": mode, "tol_s": tol, "name": name, "dir": str(rd), "date": c["date"],
           "audio": str(REPO / c["audio"]), "data": str(data), "cache": str(cache), "python": py,
           "spec": None, "status": None, "verdict": None, "seconds": None, "reports_ok": None,
           "given_offset_s": offset if tol is not None else None}
    if tol is not None and start is None:
        man.update(status="skipped", verdict="skipped: a clock mode needs the start time from DEV_TRUTH")
    elif src is None:
        man.update(status="stopped", verdict=f"picker stopped: {pick_reason}")
    if man["status"]:
        mpath.write_text(json.dumps(man, indent=1))
        return man
    rec = copy_recording(src, rd / "rec" / name)
    set_clock(rec, start if tol is not None else None, tol)
    cfg = json.loads((rec / "config.json").read_text())
    man["spec"] = str(REPO / cfg["spec"]) if cfg.get("spec") else None
    walk = rd / "walk"
    # terrain tiles: one cache for every run, as WALK_DATA/terrain (v3.2 PR-3, where common.Terrain caches them)
    # and as each WORK/terrain (v3.1's folder, which common.Terrain still reads first)
    _link(cache / "terrain", walk / "terrain")
    for sub in ["", *[p.parent.name for p in configs(rec)[1:]]]:
        _link(cache / "terrain", walk / "us" / name / sub / "terrain")
    _link(cache / "tiles", walk / "tiles")
    _link(cache / "vendor", walk / "vendor")                     # the reports' MathJax: fetched once, not per run
    no_key = rd / "no-answer-key.json"                           # must not exist: steps 4-5 then stay blind
    env = clean_env({"WALK_DATA": walk, "FLYLOC_DATA": data, "REC_ROOT": rd / "rec", "ANSWER_KEY": no_key,
                     "PYTHON": py, "PYTHONUNBUFFERED": "1"})
    t0 = time.time()
    with open(rd / "run.log", "w") as fh:
        rc = subprocess.run(["bash", str(US / "run.sh"), name, str(REPO / c["audio"]), c["date"]], cwd=US, env=env,
                            stdout=fh, stderr=subprocess.STDOUT).returncode
    if no_key.exists():
        raise SystemExit(f"regress: {no_key} appeared during the run: the run was not blind")
    man["seconds"] = round(time.time() - t0, 1)
    o = outcome(walk / "us" / name, walk / f"{name}.holdout.log")
    if o:
        man.update(status="done", verdict=o["verdict"], reports_ok=rc == 0)
    else:
        steps = [ln.split()[1] for ln in (rd / "run.log").read_text(errors="replace").splitlines()
                 if ln.startswith("===== ") and len(ln.split()) > 1]
        man.update(status="failed", verdict=f"failed at {steps[-1] if steps else 'start'} (exit {rc})")
    mpath.write_text(json.dumps(man, indent=1))
    return man


# ---- v3.2: one K/C run (clips.json "inputs": true) --------------------------------------------------------------

def shared_salt(cache, walk):
    """The run tags' salt for one run: DEV_CACHE/.kc_salt (made by modes.kc_salt's own code on first use: 128 random
    bits, exclusive create), copied into the run's WALK_DATA (walk/.kc_salt), where run.sh and the steps read it. One
    salt per DEV_CACHE, so the same inputs get the same tag in every run and DEV_OUT that shares the cache (a copy,
    not a link: nothing a run does can change the cache's). Returns the run's salt file."""
    modes.kc_salt(cache)
    walk.mkdir(parents=True, exist_ok=True)
    dst = walk / modes.SALT_FILE
    shutil.copyfile(Path(cache) / modes.SALT_FILE, dst)
    os.chmod(dst, 0o600)
    return dst


def seed_mode_a(dev_out, clip, name, walk):
    """Mode A's work for a K/C run, from the clip's finished "none" run in the same DEV_OUT (status done, same NAME):
    a COPY of its WALK/us/NAME/ (less report/, which run.sh rebuilds, and any K/C folder) and of its step logs
    (WALK/NAME.<step>.log; the reports and kt_verdict.py's mode A read them), so run.sh skips A's steps 2-5. Real
    copies (copy2), never hard links: run.sh rewrites files there (step 1's log, the reports), and a write through a
    hard link would change the none run's file too. The terrain links are copied as links (one shared cache).
    Returns "none" when seeded, else None: v3.2.1, run.sh then runs mode A's picker and step 1 only (regress strips
    WITH_A), so the K/C verdict says mode A was not run (run.json's a_ran)."""
    man = finished(dev_out, clip, "none")
    if not man or man.get("status") != "done" or man.get("name") != name:
        return None
    src_walk = Path(man["dir"]) / "walk"
    src = src_walk / "us" / name
    if not src.is_dir():
        return None
    skip = lambda _d, names: [n for n in names if n in ("report", "__pycache__") or KC_FOLDER.match(n)]
    shutil.copytree(src, walk / "us" / name, symlinks=True, ignore=skip)
    for p in sorted(src_walk.glob(f"{name}.*.log")):
        if p.is_file() and not _TAG.search(p.name):
            shutil.copy2(p, walk / p.name)
    return "none"


# modes.day_check's refusals (common.kc_run prints them in a step's log, which run.sh's run() tails into run.log), and
# modes.py plan's early +-1 day check, which run.sh makes before mode A (its message goes to run.log too)
REFUSALS = ("is not on the recording's ADS-B day", "window lies on the recording's ADS-B day",
            "is not near the recording's date")


def refusal_text(msg):
    """modes.day_check's message with the given start's epoch blanked (with a public wrong offset it gives the true
    start back)."""
    return re.sub(r"start_utc -?\d+(\.\d+)?", "start_utc <given>", str(msg))


def run_kc(clip, mode, mspec, c, src, pick_reason, start, dev_out, data, cache, py, force, offset, no_start=None):
    """One blind v3.2 K/C run (module docstring): run.sh on a copy of the recording (no clock in its configs), with
    INPUTS = DEV_OUT/runs/<clip>/<mode>/inputs.json {start_utc, tol_s, source}, the DEV_CACHE salt copied in, and mode
    A seeded from the none run where it can be (seed_mode_a). The run's kind (v3.2.1): mode C (modes.mode_of); after
    the run, the mode that has a result (kc_primary). Returns its manifest (run.json): status done (result_k.json),
    failed, refused (modes.day_check), skipped (no DEV_TRUTH start) or stopped (the picker stopped short of two
    fly-overs: C needs the picker's pairs, and mode K, the fallback until v3.3, is parked). no_start: the skip reason
    when start is None for another reason than a missing DEV_TRUTH."""
    rd = dev_out / "runs" / clip / mode
    mpath = rd / "run.json"
    if not force and (man := finished(dev_out, clip, mode)):
        return man
    if rd.exists():
        shutil.rmtree(rd)
    rd.mkdir(parents=True)
    tol = float(mspec["tol_s"])
    kind = modes.mode_of(tol)
    name = c.get("recording") or c["pick"]
    date = c["date"]
    man = {"clip": clip, "mode": mode, "tol_s": mspec["tol_s"], "name": name, "dir": str(rd), "date": date,
           "audio": str(REPO / c["audio"]), "data": str(data), "cache": str(cache), "python": py,
           "spec": None, "status": None, "verdict": None, "seconds": None, "reports_ok": None,
           "given_offset_s": offset, "inputs": True, "kind": kind, "mode_a_from": None, "verdict_a": None,
           "kc": []}
    if start is None:
        man.update(status="skipped", verdict=f"skipped: {no_start or 'a K/C mode needs the start time from DEV_TRUTH'}")
    elif src is None:                                      # v3.3 PR-A: no K fallback (mode K is parked)
        man.update(status="stopped", verdict=f"picker stopped: {pick_reason}; mode {kind} needs the picker's two "
                                             f"fly-overs (mode K is parked: PARKED_MODE_K.md)")
    if man["status"]:
        mpath.write_text(json.dumps(man, indent=1))
        return man
    rec = copy_recording(src, rd / "rec" / name)           # (v3.3 PR-A: a stopped pick returned above)
    set_clock(rec)                                         # no clock: the start is in inputs.json only
    cfg = json.loads((rec / "config.json").read_text())
    man["spec"] = str(REPO / cfg["spec"]) if cfg.get("spec") else None
    rec_len = float(cfg["rec_len"])
    subs = [p.parent.name for p in configs(rec)[1:]]
    inp = {"start_utc": float(start), "tol_s": tol, "source": f"dev/regress.py mode {mode}"}
    modes.validate(inp)
    (rd / "inputs.json").write_text(json.dumps(inp, indent=1) + "\n")
    walk = rd / "walk"
    shared_salt(cache, walk)
    if rec_len is not None:                                # refused before run.sh spends mode A's time
        try:
            modes.day_check(modes.select_run(modes.validate(inp), kind, salt=modes.kc_salt(walk)), date, rec_len)
        except modes.InputsError as e:
            man.update(status="refused", verdict="refused: modes.day_check: the given start's window is off the "
                                                 "recording's ADS-B day", refused_detail=refusal_text(e))
            mpath.write_text(json.dumps(man, indent=1))
            return man
    man["mode_a_from"] = seed_mode_a(dev_out, clip, name, walk)
    _link(cache / "terrain", walk / "terrain")
    for sub in ["", *subs]:
        _link(cache / "terrain", walk / "us" / name / sub / "terrain")
    _link(cache / "tiles", walk / "tiles")
    _link(cache / "vendor", walk / "vendor")
    no_key = rd / "no-answer-key.json"
    env = clean_env({"WALK_DATA": walk, "FLYLOC_DATA": data, "REC_ROOT": rd / "rec", "ANSWER_KEY": no_key,
                     "PYTHON": py, "PYTHONUNBUFFERED": "1", "INPUTS": rd / "inputs.json"})
    t0 = time.time()
    with open(rd / "run.log", "w") as fh:
        rc = subprocess.run(["bash", str(US / "run.sh"), name, str(REPO / c["audio"]), date], cwd=US, env=env,
                            stdout=fh, stderr=subprocess.STDOUT).returncode
    if no_key.exists():
        raise SystemExit(f"regress: {no_key} appeared during the run: the run was not blind")
    man["seconds"] = round(time.time() - t0, 1)
    man["kc"] = [o for o in map(kc_outcome, kc_folders(walk / "us" / name)) if o]
    prim = kc_primary(man)
    log = (rd / "run.log").read_text(errors="replace")
    if prim is not None:
        man.update(status="done", kind=prim["mode"], verdict=prim["verdict"], verdict_a=prim["verdict_a"],
                   reports_ok=rc == 0)
    elif any(r in log for r in REFUSALS):
        line = next(ln for ln in log.splitlines() if any(r in ln for r in REFUSALS))
        man.update(status="refused", verdict="refused: modes.day_check: the given start's window is off the "
                                             "recording's ADS-B day", refused_detail=refusal_text(line.strip()))
    else:
        steps = [ln.split()[1] for ln in log.splitlines() if ln.startswith("===== ") and len(ln.split()) > 1]
        man.update(status="failed", verdict=untag(f"failed at {steps[-1] if steps else 'start'} (exit {rc})"))
    mpath.write_text(json.dumps(man, indent=1))
    return man


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clips", help="comma-separated clip ids (default: all of dev/clips.json)")
    ap.add_argument("--modes", help="comma-separated modes (default: all of dev/clips.json)")
    ap.add_argument("--force", action="store_true", help="run again even when a run finished, and re-pick")
    ap.add_argument("--rebuild", action="store_true", help="dev/prepare.py rebuilds the spectrograms in work/")
    ap.add_argument("--grade-only", action="store_true", help="grade the runs already in DEV_OUT")
    ap.add_argument("--list", action="store_true", help="print the runs that would be made, and stop")
    ap.add_argument("--no-golden", action="store_true", help="do not write DEV_OUT/golden.json")
    a = ap.parse_args(argv)
    clips, mdefs = load_clips()
    sel_c = a.clips.split(",") if a.clips else list(clips)
    sel_m = a.modes.split(",") if a.modes else list(mdefs)
    bad = [x for x in sel_c if x not in clips] + [x for x in sel_m if x not in mdefs]
    if bad:
        ap.error(f"not in dev/clips.json: {', '.join(bad)}")
    # v3.2: the K/C modes after the others, so a clip's "none" run is done first and seeds their mode A
    sel_m = [m for m in sel_m if not mdefs[m].get("inputs")] + [m for m in sel_m if mdefs[m].get("inputs")]
    if not os.environ.get("DEV_OUT"):
        ap.error("set DEV_OUT to a folder outside the repository")
    dev_out = refuse_inside(os.environ["DEV_OUT"], "DEV_OUT")
    cache = refuse_inside(os.environ.get("DEV_CACHE") or dev_out / "cache", "DEV_CACHE")
    truth_path = os.environ.get("DEV_TRUTH")
    truth = load_truth(truth_path, clips) if truth_path else None    # checked now, before hours of runs
    # v3.2 PR-3: FLYOVER_DATA last, as common.data_dir and run.sh fall back to it
    data = os.environ.get("FLYLOC_DATA") or os.environ.get("WALK_DATA") or os.environ.get("FLYOVER_DATA")
    if a.list:
        for c in sel_c:
            for m in sel_m:
                need = mdefs[m]["tol_s"] is not None and not (truth and c in truth)
                why = "(skipped: no start time without DEV_TRUTH)" if need else ""
                print(f"{c:16s} {m:6s} {why}")
        return 0
    if not data:
        ap.error("set WALK_DATA (or FLYLOC_DATA or FLYOVER_DATA) to the folder that holds the ADS-B day and its "
                 "region cache")
    data = Path(data).expanduser().resolve()
    py = os.environ.get("PYTHON") or sys.executable
    dev_out.mkdir(parents=True, exist_ok=True)
    if not a.grade_only:
        pin_type_table(data)
    mans = []
    for clip in sel_c:
        c = clips[clip]
        if a.grade_only:
            mans += [json.loads((dev_out / "runs" / clip / m / "run.json").read_text()) for m in sel_m
                     if (dev_out / "runs" / clip / m / "run.json").exists()]
            continue
        src, reason = None, None
        also = () if truth else ("skipped",)           # without DEV_TRUTH a clock mode stays skipped: finished
        if not a.force and all(finished(dev_out, clip, m, also) for m in sel_m):
            pass                                        # every run of this clip is finished: nothing to prepare
        elif c.get("recording"):
            src = US / "recordings" / c["recording"]
            ok, log = prepare_clip(clip, c, dev_out, py, a.rebuild)
            if not ok:                                  # carry on: the run records what that changes
                print(f"  {clip}: dev/prepare.py failed or found a difference from the committed config "
                      f"({last_line(log)[:120]}); see {log}", flush=True)
        else:
            src, reason = repick(clip, c, dev_out, py, a.force)
        for m in sel_m:
            tol = mdefs[m]["tol_s"]
            start = offset = no_start = None
            if tol is not None and truth and clip in truth:
                start, offset = given_start(truth[clip]["rec_start_utc"], mdefs[m])
            print(f"===== {clip} {m} {time.strftime('%H:%M:%S')}", flush=True)
            man = run_one(clip, m, c, tol, src, reason, start, dev_out, data, cache, py, a.force, offset,
                          mspec=mdefs[m], no_start=no_start)
            print(f"  {man['status']}: {untag(man['verdict'])}"
                  + (f" ({man['seconds']:.0f} s)" if man["seconds"] else ""), flush=True)
            mans.append(man)
    truth = load_truth(truth_path, clips) if truth_path else None
    icao = {}
    metrics = []
    for man in mans:
        t = truth.get(man["clip"]) if truth else None
        if t is not None and man["date"] not in icao:
            icao[man["date"]] = region_icao(data, man["date"])
        metrics.append(grade_run(man, t, icao.get(man["date"])))
    (dev_out / "metrics.json").write_text(json.dumps({"graded": truth is not None, "hold_tol_s": HOLD_TOL,
                                                      "runs": metrics}, indent=1))
    lines = summary_lines(metrics)
    (dev_out / "summary.txt").write_text("\n".join(lines) + "\n")
    (dev_out / "summary_pr.txt").write_text("\n".join(summary_pr_lines(metrics)) + "\n")
    if any(m.get("pulls") for m in metrics):     # aggregates only: may be committed (per-fit rows stay in metrics.json)
        (dev_out / "pulls.txt").write_text("\n".join(pull_lines(metrics)) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nfor a PR: {dev_out / 'summary_pr.txt'} (summary.txt and metrics.json stay in DEV_OUT)")
    print(f"\nmetrics: {dev_out / 'metrics.json'}" + ("" if truth else " (no DEV_TRUTH: verdicts only)"))
    if not a.no_golden and not a.grade_only:
        from golden import record_dev_out
        g = record_dev_out(dev_out)
        (dev_out / "golden.json").write_text(json.dumps(g, indent=1, sort_keys=True))
        print(f"golden hashes: {dev_out / 'golden.json'} ({len(g['runs'])} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
