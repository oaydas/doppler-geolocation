"""v3.2 (PLAN_v3.2 §1, PR-5a): what a given start time selects, and the clock windows mode C searches over.

A run with no inputs.json is mode A: v3.1.1, unchanged, and nothing in this module is reached. An inputs.json (named
by the INPUTS environment variable, never copied into config.json) states what is known about the recording's start:

    {"start_utc": "2024-01-01T12:00:00Z" or epoch seconds,     required
     "tol_s": tau,                                             required, s, how far the start may be off
     "alternatives": [{"offset_s": s, "why": "text", "tol_s": s}],   optional; tol_s optional (default: tau)
     "region": [lat_min, lon_min, lat_max, lon_max] or null,   optional (K/C only; used from PR-5c)
     "source": "text"}                                         optional: where the time came from

Unknown keys are refused, at the top level and in an alternative. An alternative is another start the true one may
be: the given start + offset_s, for a known kind of mistake (a whole-hour time-zone or DST slip, a file's end time
taken as its start; hour_set() and stamp_minus_length() write them). Its own tol_s, when given, is how far that
start may be off; without one it is tau.

Mode selection (v3.2.1, PLAN_v3.2-exact §3), by each start's own tolerance:
    tau <= C_MAX_TOL (3600 s, inclusive)     C   v3.1's pair search over the union of the clock windows (exact times
                                                 too: at tau = 3 s the clock filter keeps about 1/1,900 of the pairs)
    tau > C_MAX_TOL                          A   (and no window of its own: mode A is needed, run.sh runs it)
The given start and its alternatives up to an hour form one C run. Mode K is parked (v3.3 PR-A, PARKED_MODE_K.md:
documentation, not practice, until the user says otherwise): plan() never selects it, select_run refuses it, and
when the picker stops short of two fly-overs run.sh writes the parked verdict (`modes.py parked`, write_parked)
instead of running it. Until v3.3 K was the fallback over the starts with tau <= K_MAX_TOL (15 s); its base config
(k_base, write_k_base) is in parked/mode_k/modes_k.py. Mode A's steps 2-5 run alongside only when asked (run.sh's
WITH_A=1) or when a start's tolerance exceeds an hour ("A needed"); the C verdict (kt_verdict.py) reads mode A's
holdout.json when there is one. There are
no decoys (PLAN_v3.2-exact §5.4): a given start is checked by the luck model and the offset scan only.

K/C outputs go to WALK_DATA/us/NAME/<mode>-<hash>/ (work_dir), with their own VERSION (KC_VERSION, "v3.2.1"), so they
never overwrite mode A's files and mode A keeps v3.1.1. The hash is over the normalised inputs (input_hash): the
same inputs reuse a folder, other inputs get another. It is salted (PLAN_v3.2: low-entropy answer-bearing data is
never hashed unsalted; a start to the second and a few standard alternatives could be brute-forced from an unsalted
hash): HMAC-SHA-256 keyed by a 128-bit random salt kept in WALK_DATA/.kc_salt (kc_salt: made on first use, never
committed). So the tag in folder names, log names and run.sh's output says nothing about the start without that file,
and holdout.json does not record the hash.

A window must lie on the recording's ADS-B day (config "date": step 1 extracts that UTC day only): day_check refuses
inputs whose given start does not (an epoch in ms, another date), and leaves out (with a note, "searched": false in
holdout.json) an alternative whose window has no traffic to search (e.g. +4..+8 h past UTC midnight).

This module does no I/O at import (like settings.py), so common.py, the steps and the tests can import it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
from pathlib import Path

from settings import (
    C_MAX_TOL,
    CLOCK_SLACK,
    K_ENABLED,
    KC_VERSION,
    C,
)

PARKED_K = "mode K is parked (PARKED_MODE_K.md)"   # v3.3 PR-A: the refusal and the stop verdict name it

TOP_KEYS = {"start_utc", "tol_s", "alternatives", "region", "source"}
ALT_KEYS = {"offset_s", "why", "tol_s"}
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?Z?$")   # UTC only: no +hh:mm offsets
HASH_LEN = 12                            # hex digits of the inputs' salted hash in a folder name (choice: 48 bits keep
                                         # the folders of one recording apart; a clash is also caught by
                                         # check_inputs_file, which compares the stored inputs)
SALT_FILE = ".kc_salt"                   # in WALK_DATA: the run tags' salt (kc_salt), never committed
SALT_BYTES = 16                          # 128 bits (PLAN_v3.2 PR-6: a >= 128-bit nonce)
DAY_S = 86400.0


class InputsError(ValueError):
    """An inputs.json that does not follow the schema (the message says which key and why)."""


# ---- the schema ---------------------------------------------------------------------------------------------------

def _number(x, where, lo=None):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise InputsError(f"{where}: a finite number is needed, not {x!r}")
    if lo is not None and x < lo:
        raise InputsError(f"{where}: must be >= {lo:g}, not {x!r}")
    return float(x)


def parse_start(x):
    """The start as epoch seconds (UTC): epoch seconds as given, or an ISO time in UTC (trailing Z optional,
    'T' between date and time, no other offset), read as the picker reads --start-utc."""
    if isinstance(x, str):
        if not ISO.match(x):
            raise InputsError(f"start_utc: {x!r} is not an ISO UTC time such as 2024-01-01T12:00:00Z (no offsets)")
        import numpy as np
        try:
            return float(np.datetime64(x.rstrip("Z"), "ms").astype("int64")) / 1000.0
        except ValueError as e:                      # e.g. month 13 or 30 February
            raise InputsError(f"start_utc: {x!r} is not a valid date and time ({e})") from None
    return _number(x, "start_utc")


def validate(raw):
    """The normalised inputs (start as epoch s, every optional key filled), or InputsError."""
    if not isinstance(raw, dict):
        raise InputsError("inputs.json must hold one JSON object")
    extra = sorted(set(raw) - TOP_KEYS)
    if extra:
        raise InputsError(f"unknown key(s) {extra}; allowed: {sorted(TOP_KEYS)}")
    for k in ("start_utc", "tol_s"):
        if k not in raw:
            raise InputsError(f"{k} is required")
    out = {"start_utc": parse_start(raw["start_utc"]), "tol_s": _number(raw["tol_s"], "tol_s", 0.0)}
    alts = raw.get("alternatives")
    if alts is None:
        alts = []
    if not isinstance(alts, list):
        raise InputsError("alternatives: a list of {offset_s, why[, tol_s]} is needed")
    out["alternatives"] = []
    for i, a in enumerate(alts):
        where = f"alternatives[{i}]"
        if not isinstance(a, dict):
            raise InputsError(f"{where}: an object is needed")
        extra = sorted(set(a) - ALT_KEYS)
        if extra:
            raise InputsError(f"{where}: unknown key(s) {extra}; allowed: {sorted(ALT_KEYS)}")
        if "offset_s" not in a:
            raise InputsError(f"{where}: offset_s is required")
        why = a.get("why", "")
        if not isinstance(why, str):
            raise InputsError(f"{where}.why: text is needed")
        alt = {"offset_s": _number(a["offset_s"], f"{where}.offset_s"), "why": why}
        if a.get("tol_s") is not None:
            alt["tol_s"] = _number(a["tol_s"], f"{where}.tol_s", 0.0)
        out["alternatives"].append(alt)
    reg = raw.get("region")
    if reg is not None:
        if not isinstance(reg, list) or len(reg) != 4:
            raise InputsError("region: [lat_min, lon_min, lat_max, lon_max] or null is needed")
        la0, lo0, la1, lo1 = (_number(v, f"region[{k}]") for k, v in enumerate(reg))
        if not (-90 <= la0 < la1 <= 90 and -180 <= lo0 < lo1 <= 180):
            raise InputsError(f"region: {reg} is not lat_min < lat_max in -90..90, lon_min < lon_max in -180..180")
        reg = [la0, lo0, la1, lo1]
    out["region"] = reg
    src = raw.get("source", "")
    if not isinstance(src, str):
        raise InputsError("source: text is needed")
    out["source"] = src
    return out


def load(path):
    """validate() of the JSON file at path."""
    try:
        raw = json.loads(Path(path).read_text())
    except json.JSONDecodeError as e:
        raise InputsError(f"{path}: not JSON ({e})") from None
    return validate(raw)


def data_dir(environ=None):
    """WALK_DATA, else FLYOVER_DATA, else us/data: common.data_dir's rule (common does I/O at import, so modes.py's
    command line, which run.sh calls before any step, cannot import it; a test ties the two)."""
    env = os.environ if environ is None else environ
    return Path(env.get("WALK_DATA") or env.get("FLYOVER_DATA") or Path(__file__).resolve().parent / "data").resolve()


def kc_salt(data):
    """The run tags' salt: SALT_BYTES random bytes in data/.kc_salt (hex), made on first use (exclusive create, so
    two steps starting together agree), read after. Never committed: WALK_DATA is outside git."""
    p = Path(data) / SALT_FILE
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w") as fh:
                fh.write(secrets.token_hex(SALT_BYTES) + "\n")
    salt = p.read_text().strip()
    if len(salt) < 2 * SALT_BYTES:
        raise SystemExit(f"{p}: not a salt of {SALT_BYTES} bytes (remove the file to make a new one)")
    return bytes.fromhex(salt)


def input_hash(inp, salt):
    """HMAC-SHA-256 keyed by salt (first HASH_LEN hex digits) of the normalised inputs, keys sorted: the same inputs,
    written in any order or with the start as ISO or epoch, give the same hash; without the salt it reveals nothing
    of the start."""
    if not salt:
        raise ValueError("input_hash needs a salt (kc_salt): the inputs are low-entropy and answer-bearing")
    blob = json.dumps(inp, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hmac.new(bytes(salt), blob.encode(), hashlib.sha256).hexdigest()[:HASH_LEN]


# ---- modes and runs -----------------------------------------------------------------------------------------------

def mode_of(tol):
    """The mode one start's tolerance selects (v3.2.1, PLAN_v3.2-exact §3): C up to C_MAX_TOL inclusive (exact times
    too), A beyond. K is never selected (v3.3 PR-A: parked, PARKED_MODE_K.md)."""
    if tol <= C_MAX_TOL:
        return "C"
    return "A"


def windows(inp):
    """Every start the inputs name, as dicts {start, tol, offset_s, label, mode}: the given one first, then each
    alternative (given start + offset_s, its own tol_s or tau)."""
    out = [{"start": inp["start_utc"], "tol": inp["tol_s"], "offset_s": 0.0, "label": "given",
            "mode": mode_of(inp["tol_s"])}]
    for a in inp["alternatives"]:
        tol = a.get("tol_s", inp["tol_s"])
        out.append({"start": inp["start_utc"] + a["offset_s"], "tol": tol, "offset_s": a["offset_s"],
                    "label": f"{a['offset_s']:+g} s" + (f" ({a['why']})" if a["why"] else ""), "mode": mode_of(tol)})
    return out


def plan(inp, *, salt):
    """What the inputs select (v3.2.1, PLAN_v3.2-exact §3): {"primary": the given start's mode ("C", or "A" beyond
    C_MAX_TOL), "hash", "runs": [the C run {"mode", "tag", "windows"}] (empty when every start is beyond C_MAX_TOL),
    "a_needed": a start's tolerance exceeds C_MAX_TOL (mode A covers it, so run.sh runs mode A's steps 2-5 even without
    WITH_A), "notes": [...]}. Windows whose tolerance selects A are left to mode A, with a note. salt: kc_salt's, for
    the tag. v3.3 PR-A: no "fallback" (mode K is parked; until v3.3 it was the K run over the windows with
    tol <= K_MAX_TOL, run when the picker stopped short of two fly-overs)."""
    h = input_hash(inp, salt)
    ws = windows(inp)
    notes = []
    if ws[0]["mode"] == "A":
        notes.append(f"tol_s {inp['tol_s']:g} s > {C_MAX_TOL:g} s: mode A only for the given start; "
                     f"{len(ws) - 1} alternative(s) run by their own tolerance")
    for w in ws[1:]:
        if w["mode"] == "A":
            notes.append(f"alternative {w['label']}: tol {w['tol']:g} s > {C_MAX_TOL:g} s, left to mode A")
    c = [w for w in ws if w["mode"] == "C"]
    runs = [{"mode": "C", "tag": f"C-{h}", "windows": c}] if c else []
    return {"primary": ws[0]["mode"], "hash": h, "runs": runs,
            "a_needed": any(w["mode"] == "A" for w in ws), "notes": notes}


def select_run(inp, mode=None, *, salt):
    """The one run a step serves: the C run when mode is None or "C". InputsError when the inputs have no such run, and
    for mode "K" (v3.3 PR-A: parked, PARKED_K; until v3.3 the fallback when the picker wrote no config.json)."""
    p = plan(inp, salt=salt)
    m = (mode or "C").upper()
    if m == "K":
        raise InputsError(f"INPUTS_MODE=K: {PARKED_K}" + ("" if not K_ENABLED else " (K_ENABLED is set, but this "
                                                                                    "module has no K run)"))
    if m != "C":
        raise InputsError(f"INPUTS_MODE={mode!r}: use C (mode K is parked)")
    if not p["runs"]:
        raise InputsError(f"no C run in these inputs (every start's tol_s is above {C_MAX_TOL:g} s: mode A "
                          f"covers them)")
    run = p["runs"][0]
    return dict(run, hash=p["hash"], inputs=inp, version=KC_VERSION)


# ---- the alternative sets (PLAN_v3.2 §1, "Inputs and the mode each selects") --------------------------------------

def hour_set(dst=True, local_as_utc=True, pst=False):
    """Whole-hour alternatives for a possible time-zone or DST mistake, as {"offset_s", "why"} to add to the given
    start. Convention (the blind protocol's, PLAN_v3.2 §4): a mistake makes given = true + error, so the alternative
    that undoes it is offset = -error.
      dst           error +-1 h                          -> offsets -3600, +3600
      local_as_utc  CONUS daylight time (UTC-4 .. UTC-7) written as UTC: given = true - k h, k = 4..7
                                                         -> offsets +4 .. +7 h
      pst           Pacific standard time (UTC-8) written as UTC         -> offset +8 h
    (The plan's table lists these mistakes as -4..-7 h and -8 h: the error, given - true.)"""
    out = []
    if dst:
        out += [{"offset_s": -3600.0, "why": "DST, 1 h ahead"}, {"offset_s": 3600.0, "why": "DST, 1 h behind"}]
    if local_as_utc:
        out += [{"offset_s": k * 3600.0, "why": f"local time (UTC-{k}) read as UTC"} for k in (4, 5, 6, 7)]
    if pst:
        out.append({"offset_s": 8 * 3600.0, "why": "PST (UTC-8) read as UTC"})
    return out


def stamp_minus_length(rec_len):
    """The file time stamp is often the end of the recording: the start is the stamp minus the length."""
    return [{"offset_s": -float(rec_len), "why": "stamp is the end of the recording"}]


def expand(*sets):
    """The product of alternative sets, offsets added (each set also contributes 'no offset'), without the given
    start itself and without repeats (an offset two combinations reach keeps both whys, joined by " or "). E.g.
    expand(stamp_minus_length(L), hour_set()) gives {stamp, stamp - L} x the hour set, less the stamp."""
    combos = [(0.0, [])]
    for s in sets:
        combos = [(o + a["offset_s"], w + [a["why"]]) for o, w in combos for a in [{"offset_s": 0.0, "why": ""}, *s]]
    out, seen = [], {}
    for o, w in combos:
        if o == 0.0:
            continue
        why = "; ".join(x for x in w if x)
        if o in seen:                                # two mistakes give the same start: keep both reasons
            a = out[seen[o]]
            if why and why not in a["why"].split(" or "):
                a["why"] = f"{a['why']} or {why}" if a["why"] else why
            continue
        seen[o] = len(out)
        out.append({"offset_s": o, "why": why})
    return out


# ---- mode C's clock windows ---------------------------------------------------------------------------------------

def day_span(date):
    """The UTC day of the ADS-B extract (config "date", YYYY-MM-DD) as [t0, t0 + 86400) in epoch s."""
    import numpy as np
    t0 = float(np.datetime64(date, "D").astype("datetime64[s]").astype("int64"))
    return t0, t0 + DAY_S


def day_check(run, date, rec_len):
    """Marks each window of the run "searched" when [start - tol, start + rec_len + tol] overlaps the ADS-B day (the
    only traffic step 1 extracts): a window off the day has nothing to search. Returns notes. InputsError when the
    given start itself is off the day (an epoch in ms, another date: the inputs or the date are wrong), or when no
    window of the run is on it (the run would search nothing, which is not a test of the inputs)."""
    d0, d1 = day_span(date)
    inp = run["inputs"]
    lo, hi = inp["start_utc"] - inp["tol_s"], inp["start_utc"] + rec_len + inp["tol_s"]
    if not (hi > d0 and lo < d1):
        raise InputsError(f"start_utc {inp['start_utc']:.0f} (+- {inp['tol_s']:g} s) is not on the recording's ADS-B "
                          f"day {date} (UTC): another date, or an epoch in ms? Give the start on that day, or "
                          f"extract the right day")
    notes = mark_searched(run, date, rec_len)
    if not any(w["searched"] for w in run["windows"]):
        raise InputsError(f"no {run['mode']} window lies on the recording's ADS-B day {date}: nothing to search")
    return notes


def mark_searched(run, date, rec_len):
    """day_check's per-window part: each window "searched" when [start - tol, start + rec_len + tol] overlaps the
    ADS-B day; returns the notes."""
    d0, d1 = day_span(date)
    notes = []
    for w in run["windows"]:
        lo, hi = w["start"] - w["tol"], w["start"] + rec_len + w["tol"]
        w["searched"] = bool(hi > d0 and lo < d1)
        if not w["searched"]:
            notes.append(f"window {w['label']}: off the ADS-B day {date}, not searched (no traffic extracted)")
        elif lo < d0 or hi > d1:
            notes.append(f"window {w['label']}: partly off the ADS-B day {date}, searched on that day only")
    return notes


def clock_windows(run):
    """The run's searched windows as (start, tol) pairs, the given start first (day_check leaves out a window off
    the ADS-B day; without day_check every window)."""
    return tuple((w["start"], w["tol"]) for w in run["windows"] if w.get("searched", True))


def heard_in_windows(t, e, wins):
    """Step 2's prefilter clock test over the union of windows: v3.1's single-clock test (step2_pairs.prefilter,
    `if CLOCK:`) for each (start, tol), OR'ed. One window gives v3.1's mask exactly."""
    import numpy as np
    m = np.zeros(np.shape(t), bool)
    for start, tol in wins:
        t_heard = start + e["t_rec"]
        pad = tol + e.get("t_tol", 5.0) + CLOCK_SLACK
        m |= (t >= t_heard - pad - e["d_max"] / C) & (t <= t_heard + pad - e["d_min"] / C)
    return m


def pair_window(ta, dA, e1, tb, dB, e2, half, wins):
    """Step 2's pair clock test over the union of windows: the index (into wins) of the window both planes' implied
    clocks fit (one recording has one clock), each as v3.1's single-clock test (step2_pairs.main, `if CLOCK:`); the
    one whose start is nearest (the larger of the two planes' offsets) when several fit, -1 when none. Step 2 saves
    it per pair (pairs.npz "win"): step 4 scores the pair on that window's clock."""
    import numpy as np
    best = np.full(np.shape(ta), -1, np.int64)
    dist = np.full(np.shape(ta), np.inf)
    for k, (start, tol) in enumerate(wins):
        w = np.ones(np.shape(ta), bool)
        far = np.zeros(np.shape(ta))
        for t_, d_, e in ((ta, dA, e1), (tb, dB, e2)):
            off = np.abs(t_ + d_ / C - e["t_rec"] - start)
            w &= off <= tol + e.get("t_tol", 5.0) + CLOCK_SLACK + 2 * half / C
            far = np.maximum(far, off)
        take = w & (far < dist)
        best[take], dist[take] = k, far[take]
    return best


def pair_in_windows(ta, dA, e1, tb, dB, e2, half, wins):
    """pair_window(...) >= 0: the pair fits one window with both planes."""
    return pair_window(ta, dA, e1, tb, dB, e2, half, wins) >= 0


def merged_clocks(wins):
    """Overlapping windows merged: [(lo, hi)] of start times, sorted, disjoint. Step 4's scorer takes one clock per
    candidate (afg score_point's cfg["clock"] = (start, tol)): a merged span [lo, hi] is the clock
    ((lo + hi) / 2, (hi - lo) / 2), which for one window is (start, tol)."""
    spans = sorted((s - t, s + t) for s, t in wins)
    out = []
    for lo, hi in spans:
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def scorer_clocks(wins):
    """Step 4's clocks for mode C (PLAN_v3.2 §1.3): one per merged span, (centre, half-width + CLOCK_SLACK); for one
    window that is (start, tau + CLOCK_SLACK)."""
    return [(0.5 * (lo + hi), 0.5 * (hi - lo) + CLOCK_SLACK) for lo, hi in merged_clocks(wins)]


def window_spans(wins):
    """For each window, the index of the merged span (merged_clocks, scorer_clocks) that holds it: step 4 maps a
    pair's window (pairs.npz "win", from pair_window) to its scorer clock."""
    import numpy as np
    spans = merged_clocks(wins)
    return np.array([next(k for k, (lo, hi) in enumerate(spans) if lo <= s - t and s + t <= hi) for s, t in wins],
                    np.int64)


def window_of(rec_start, run):
    """Step 5's finalist clock test over the union (v3.1's `if CLOCK:` per window, tol + CLOCK_SLACK): the index of
    the window the start falls in (the nearest one when several do), or None."""
    best = None
    for i, w in enumerate(run["windows"]):
        if not w.get("searched", True):              # off the ADS-B day (day_check): no finalist can use it
            continue
        d = abs(rec_start - w["start"])
        if d <= w["tol"] + CLOCK_SLACK and (best is None or d < best[0]):
            best = (d, i)
    return None if best is None else best[1]


# ---- the K/C work folder --------------------------------------------------------------------------------------------

def work_dir(data, name, tag):
    """WALK_DATA/us/<recording>/<tag>/<search>: a search's config name is "<recording>/S<k>", so its K/C folder sits
    under the recording's tag folder, as mode A's S<k>/ sits under the recording's folder."""
    top, *rest = Path(name).parts
    base = Path(data) / "us" / top / tag
    return base / Path(*rest) if rest else base


def check_inputs_file(work, inp):
    """work/inputs.json holds the normalised inputs that made the folder: written on first use, compared after (a
    hash clash, or a hand-edited file, stops the step)."""
    p = Path(work) / "inputs.json"
    if p.exists():
        old = json.loads(p.read_text())
        if old != json.loads(json.dumps(inp)):
            raise SystemExit(f"{p} holds other inputs than INPUTS: remove the folder or use other inputs")
    else:
        p.write_text(json.dumps(inp, indent=1, sort_keys=True) + "\n")


def not_in_k(run, step):
    """Steps 2-5 are modes A and C (SystemExit for a K run: v3.3 PR-A, mode K is parked and select_run never makes one;
    the guard stays so a K run, should one be made by hand, cannot reach steps 2-5)."""
    if run is not None and run["mode"] == "K":
        raise SystemExit(f"{step} is mode A/C's: {PARKED_K}")


def pr5c_hook(run, hyps):
    """PLAN_v3.2 PR-5c: K/C's step 5 additions run after step 5, in their own steps: kt_evidence.py (every traced,
    falling detection as a hold-out, grouped by overlapping +-HOLD_TOL windows with one shared shift in the luck
    null; per-finalist q from 52 shifts; the heard test at finalists; p_luck by a dynamic program; E[others] over every
    answer that confirms anything; the offset scan) and kt_verdict.py (the offset scan's flag, the region, mode A when
    it ran and the K/C verdict, PLAN_v3.2-exact §3). Step 5 itself keeps v3.1.1's kept set and rule over the C
    finalists, reported unchecked (kc_verdict). Returns the finalists unchanged."""
    print(f"mode {run['mode']} ({KC_VERSION}): the verdict below is v3.1.1's rule over the {run['mode']} finalists, "
          f"UNCHECKED: the K/C verdict (PR-5c: extra hold-outs, heard test, offset scan, mode A when it ran) is "
          f"kt_evidence.py's and kt_verdict.py's (result_k.json)")
    return hyps


UNCHECKED = ("unchecked (v3.1.1's rule only; the K/C verdict, with the extra hold-outs, the offset scan and mode A "
             "when it ran, is kt_verdict.py's)")


def kc_verdict(run, verdict):
    """The verdict step 5 reports in K/C. PLAN_v3.2 §1.4: a given time is a hypothesis, and K/C is never "located"
    without the extra hold-outs and heard test (kt_evidence.py), the offset scan and the comparison with mode A when it
    ran, which kt_verdict.py applies. Without them a "located (audio only)" on the audio margin, which §1.2 keeps out
    of the K/C verdict, would stand. So a "located..." becomes "unchecked (...): v3.1.1's rule over the C finalists
    says located..."; "not located" and "ambiguous" are kept (they never claim a site)."""
    if verdict.startswith("located"):
        return f"{UNCHECKED}: v3.1.1's rule over the {run['mode']} finalists says {verdict}"
    return verdict


def describe(run):
    """What holdout.json records about a K/C run: mode, version and windows (labels, tolerances, whether searched:
    day_check). The run tag's hash is not recorded (it is salted, but holdout.json needs none of it)."""
    out = {"mode": run["mode"], "pipeline_version": KC_VERSION,
           "windows": [{"label": w["label"], "offset_s": w["offset_s"], "tol_s": w["tol"],
                        "searched": w.get("searched", True)} for w in run["windows"]]}
    return out


def write_parked(inp, name, date, kept, data=None, salt=None):
    """v3.3 PR-A: the verdict when the picker stops short of two fly-overs and a start is given (run.sh): mode K, which
    ran then until v3.3, is parked, and mode C needs two fly-overs. Writes result_k.json into the C run's folder
    (work_dir, stamped with KC_VERSION and the inputs as common.kc_run stamps it), with no location, and returns
    (path, verdict). None when the inputs have no C run (every start beyond an hour: mode A's stop, as before)."""
    data = Path(data) if data is not None else data_dir()
    p = plan(inp, salt=salt if salt is not None else kc_salt(data))
    if not p["runs"]:
        return None
    run = dict(p["runs"][0], hash=p["hash"], inputs=inp, version=KC_VERSION)
    work = work_dir(data, name, run["tag"])
    work.mkdir(parents=True, exist_ok=True)
    v = work / "VERSION"
    if not v.exists():
        v.write_text(f"{KC_VERSION} (modes.py parked)\n")
    elif (v.read_text().split() or [""])[0] != KC_VERSION:
        raise SystemExit(f"{v} names another version than {KC_VERSION}: use another WALK_DATA or remove the folder")
    check_inputs_file(work, inp)
    verdict = (f"not located ({PARKED_K}: the picker kept {kept} fly-over(s), and mode C needs two)")
    res = {"mode": "C", "pipeline_version": KC_VERSION, "verdict": verdict, "kc_verdict": verdict,
           "kc_answer": None, "located": None, "parked": "K", "kept": int(kept), "date": date,
           "run": describe(run)}
    (work / "result_k.json").write_text(json.dumps(res, indent=1) + "\n")
    return work / "result_k.json", verdict


# ---- v3.2 PR-5f: the heard/pass evidence a K/C folder was made with (run.sh's refusal) ------------------------------

PASS_TEST_MODES = ("heard", "pass", "off")       # KC_PASS_TEST's values (kt_evidence.pass_test_mode)


def pass_test_mode(mode):
    """KC_PASS_TEST's validation (kt_evidence.pass_test_mode's, which calls it): mode, or SystemExit for any other
    value than "heard", "pass", "off"."""
    if mode not in PASS_TEST_MODES:
        raise SystemExit(f"KC_PASS_TEST={mode!r}: use one of {', '.join(PASS_TEST_MODES)}")
    return mode


def kc_pass_test(environ=None):
    """The KC_PASS_TEST the K/C steps will use, by common.py's rule (the environment variable unless empty, else
    settings.KC_PASS_TEST), without importing common.py: that builds the run's folder and needs its config, and run.sh
    asks before any step of a K/C run, also when the picker stopped and K's base config is not written yet."""
    from settings import KC_PASS_TEST
    env = os.environ if environ is None else environ
    return env.get("KC_PASS_TEST", "").strip() or KC_PASS_TEST


def recorded_pass_tests(work):
    """{path: mode} for every file of the K/C folder work that records its heard/pass evidence: evidence_k.json
    (kt_evidence.main's "pass_test") and result_k.json (kt_verdict.main's), in that order. An evidence file without the
    key is from before PR-5f and was made by the heard test. A result_k.json without the key takes the evidence's mode:
    from e8d0130 on, kt_verdict only wrote one when that evidence matched KC_PASS_TEST (same_pass_test), and before
    PR-5f both were the heard test's (no evidence file left: "heard"). A C folder's S<k>/ holds steps 2-4's files
    only: run.sh runs kt_evidence.py and kt_verdict.py at the tag folder, never at a search, and steps 2-5 do not read
    KC_PASS_TEST, so they are not read. SystemExit naming a file that cannot be read. (v3.2.1: no decoy folders. A
    v3.2 folder is refused by its VERSION at the first K/C step that runs, at the latest kt_verdict.py, which runs every
    time, so it is never reused; this check may read its two files first.)"""
    work = Path(work)
    paths = [work / "evidence_k.json", work / "result_k.json"]
    out = {}
    for p in paths:
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            raise SystemExit(f"run.sh: {p} cannot be read ({e}): delete it, then run again") from None
        rec = d.get("pass_test") if isinstance(d, dict) else None
        if rec is None:
            rec = out.get(work / "evidence_k.json", "heard") if p.name == "result_k.json" else "heard"
        out[p] = rec
    return out


def check_pass_test(work, mode=None, environ=None):
    """v3.2 PR-5f: run.sh skips kt_evidence.py where evidence_k.json exists, so a folder made under another
    KC_PASS_TEST would silently keep its old evidence, and a verdict and reports made from it. Refuses (SystemExit)
    when any file recorded_pass_tests reads was made with another mode than mode (default KC_PASS_TEST,
    kc_pass_test; validated by pass_test_mode), naming the current mode, the recorded one(s) and
    the exact files to delete: the evidence files that differ, result_k.json and report/ (both show the old verdict).
    A folder with none of these files, or whose files all match, passes silently. kt_verdict.same_pass_test refuses
    the same mix at the verdict (its wording)."""
    mode = pass_test_mode(kc_pass_test(environ) if mode is None else mode)
    work = Path(work)
    bad = {p: m for p, m in recorded_pass_tests(work).items() if m != mode}
    if not bad:
        return
    by_mode = {}
    for p, m in bad.items():
        by_mode.setdefault(m, []).append(p.relative_to(work).as_posix())
    made = " and ".join(f"{m!r} in {', '.join(ps)}" for m, ps in by_mode.items())
    drop = [str(p) for p in bad if p.name == "evidence_k.json"]
    drop += [str(work / "result_k.json")] if (work / "result_k.json").exists() else []
    drop += [f"{work / 'report'}/"] if (work / "report").exists() else []
    raise SystemExit(f"run.sh: KC_PASS_TEST is {mode!r} but {work} holds heard/pass evidence made with {made} (a "
                     f"file without \"pass_test\" was made with 'heard'); run.sh skips finished steps, so it would "
                     f"keep that evidence and any verdict and reports made from it. Delete\n"
                     + "\n".join(f"  {p}" for p in drop) + "\nthen run again")


# ---- command line: run.sh asks for the plan --------------------------------------------------------------------------

def main(argv=None):
    """python modes.py plan INPUTS [--date YYYY-MM-DD]   prints (v3.2.1) 'A needed' or 'A optional' (a start beyond
        C_MAX_TOL needs mode A's steps 2-5; else they run only with run.sh's WITH_A=1), then 'RUN C <tag> <n windows>'
        for the C run (v3.3 PR-A: no 'FALLBACK K' line, mode K is parked); notes on stderr (exit 2: invalid; with
        --date, also a given start more than a day off that UTC date: common.kc_run checks each window against the day
        exactly). The tag's salt is WALK_DATA's (kc_salt)
    python modes.py hours [--pst] [--no-dst] [--no-local] [--stamp-minus-length L]   prints the alternatives (JSON)
    python modes.py parked INPUTS --name NAME --date DATE --kept N   v3.3 PR-A: the picker kept N < 2 fly-overs; writes
        the parked verdict (write_parked) into the C run's folder and prints 'VERDICT (C): ...' (exit 0), or prints
        nothing and exits 3 when the inputs have no C run (every start beyond an hour: mode A's stop)
    python modes.py passtest FOLDER   v3.2 PR-5f: run.sh's check before each K/C run (check_pass_test): silent
        (exit 0) when FOLDER's heard/pass evidence was made with KC_PASS_TEST or it has none, else the refusal (stderr,
        exit 1)"""
    import argparse
    import sys
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("plan")
    p1.add_argument("inputs")
    p1.add_argument("--date", help="the recording's UTC date: refuse a given start not near it (epoch ms, a typo)")
    p2 = sub.add_parser("hours")
    p2.add_argument("--pst", action="store_true")
    p2.add_argument("--no-dst", action="store_true")
    p2.add_argument("--no-local", action="store_true")
    p2.add_argument("--stamp-minus-length", type=float)
    p3 = sub.add_parser("parked")
    p3.add_argument("inputs")
    p3.add_argument("--name", required=True)
    p3.add_argument("--date", required=True)
    p3.add_argument("--kept", type=int, required=True)
    p4 = sub.add_parser("passtest")
    p4.add_argument("folder")
    a = ap.parse_args(argv)
    if a.cmd == "passtest":
        check_pass_test(a.folder)                    # SystemExit (stderr, exit 1) on a refusal
        return 0
    if a.cmd == "parked":
        try:
            out = write_parked(load(a.inputs), a.name, a.date, a.kept)
        except (InputsError, OSError, ValueError) as e:
            print(f"parked: {e}", file=sys.stderr)
            return 2
        if out is None:
            return 3
        path, verdict = out
        print(f"VERDICT (C): {verdict}")
        print(f"  wrote {path}")
        return 0
    if a.cmd == "hours":
        sets = [hour_set(dst=not a.no_dst, local_as_utc=not a.no_local, pst=a.pst)]
        if a.stamp_minus_length:
            sets.insert(0, stamp_minus_length(a.stamp_minus_length))
        print(json.dumps(expand(*sets), indent=1))
        return 0
    try:
        inp = load(a.inputs)
        if a.date:                       # an early, loose test (rec_len is not known before the picker): +- 1 day
            d0, d1 = day_span(a.date)
            if not (d0 - DAY_S <= inp["start_utc"] + inp["tol_s"] and inp["start_utc"] - inp["tol_s"] < d1):
                raise InputsError(f"start_utc {inp['start_utc']:.0f} is not near the recording's date {a.date} (UTC): "
                                  f"another date, or an epoch in ms?")
        p = plan(inp, salt=kc_salt(data_dir()))
    except (InputsError, OSError, ValueError) as e:
        print(f"inputs: {e}", file=sys.stderr)
        return 2
    print(f"inputs: the given start selects mode {p['primary']}; mode A's steps 2-5 are "
          + ("needed (a start's tolerance is above an hour)" if p["a_needed"] else "optional (WITH_A=1 runs them)")
, file=sys.stderr)
    for n in p["notes"]:
        print(f"inputs: {n}", file=sys.stderr)
    print("A needed" if p["a_needed"] else "A optional")
    for r in p["runs"]:
        print(f"RUN {r['mode']} {r['tag']} {len(r['windows'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
