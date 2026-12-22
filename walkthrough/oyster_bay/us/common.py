"""US-wide search for where a recording was made, from its audio.

The only facts given about a recording are its UTC date and its audio. The flight data is every
aircraft adsb.lol saw over the continental US that day. Each recording has a folder
(recordings/<name>/) with config.json (date, length, measured fly-overs, hold-out times) and,
for grading only, answer_key.json. Choose it with RECORDING=<folder>; default oyster_bay.
The settings are frozen: change them only between tests, never during one. v3.2 PR-3: they live in settings.py
(no I/O, so the picker and dev/ can import them too) and are re-exported here, so `from common import X` still works.
v3.2 PR-3 also: WALK_DATA falls back to $FLYOVER_DATA (the project's data folder, outside the repo); terrain
tiles are cached once in $WALK_DATA/terrain for every recording (a tile already in a recording's WORK/terrain is
still read from there); and WORK/VERSION names the pipeline version that made the folder, so a step never mixes
outputs of two versions (check_version).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
AFG = REPO / "audio-flyover-geolocation/skills/en/audio-flyover-geolocation/scripts"
sys.path.insert(0, str(REPO / "flyover-locate"))
sys.path.insert(0, str(AFG))

from settings import (  # noqa: F401 (re-exported: every frozen setting is importable from common, as before)
    ALIGN_TOL,
    C_MAX_TOL,
    CLOCK_SLACK,
    CONUS,
    D_MAX,
    D_MIN,
    DET_PAD,
    E_OTHERS_MAX,
    F_REL,
    FIT_BOUND_REL,
    FIT_D_BOUNDS,
    GAP_TOL,
    GEOID_N,
    GUARD,
    HOLD_HALF,
    HOLD_R,
    HOLD_TOL,
    HOLD_V,
    K_ENABLED,
    K_GROUP_GAP,
    K_MAX_TOL,
    K_MERGE_JUMP_HZ,
    K_MERGE_JUMP_HZ_S,
    K_MERGE_RISE_HZ,
    K_MERGE_RISE_REL,
    K_MERGE_SMOOTH_S,
    K_MERGE_U,
    K_MIN_NEFF,
    K_SHIFT_RANGE,
    K_SHIFT_STEP,
    K_TOP_PLANES,
    K_TRACE_STEADY,
    K_TRACK_PAD,
    K_V_MAX_C,
    KC_CONFLICT_KM,
    KC_DP_MAX_STATES,
    KC_DP_RES,
    KC_E_OTHERS_MAX,
    KC_PASS_TEST,
    KC_SCAN_HALF_POINTS,
    KC_SCAN_MIN_WINDOWS,
    KC_SCAN_P_MAX,
    KC_SCAN_REACH,
    KC_SCAN_STEP,
    KC_SCAN_TOP,
    KC_VERSION,
    KEEP_REL_RMS,
    LEGACY_VERSION,
    MAX_SEARCHES,
    MAX_TRY,
    MERGE_GAP,
    MIN_CROSS_DEG,
    MIN_FLY_MULTI,
    MIN_FLYOVERS,
    MIN_POINTS,
    N_CHECK,
    NODE_HALF,
    NODE_STEP,
    PAIR_CLASSES,
    PARTNER_GAP,
    PIPELINE_VERSION,
    PT_ALPHA,
    PT_COVER,
    PT_F0_BAND,
    PT_GATE_MIN,
    PT_GATE_S,
    PT_HALF,
    PT_HOP,
    PT_LOG_STEP,
    PT_N_SAMPLE,
    PT_REACH,
    PT_SAT_EVERY,
    PT_SAT_Q,
    PT_STEADY_S,
    PT_TONE_SLACK_ROWS,
    PT_V,
    QUIET_DEFAULTS,
    QUIET_R,
    R_MAX,
    RUN_COST_S,
    RUN_LIMIT_S,
    SAME_DT,
    SAME_DV,
    STEP_GATE_V,
    STEP_GATE_VZ,
    STEP_MAX,
    TOP_PAIRS,
    UNKNOWN_JET_GS,
    V_MAX,
    V_MIN,
    V_WINDOW,
    C,
)


# Big files stay out of the repository: WALK_DATA holds the adsb.lol day (adsb/<tag>/*.tar.a?) and work files.
# v3.2 PR-3: unset (or empty), it is $FLYOVER_DATA, the project's data folder outside the repo that
# scripts/fetch_data.py fills (same adsb/<tag>/ layout); with neither set, us/data as before. fetch_data.py's own
# default (~/flyover-data, when FLYOVER_DATA is unset) is not followed on purpose: a run with nothing set writes
# where v3.1 wrote.
def data_dir(environ=None):
    """The data folder: WALK_DATA, else FLYOVER_DATA, else us/data (an empty value counts as unset)."""
    env = os.environ if environ is None else environ
    return Path(env.get("WALK_DATA") or env.get("FLYOVER_DATA") or HERE / "data").resolve()


DATA = data_dir()
os.environ.setdefault("FLYLOC_DATA", str(DATA))
PICK_WORK = Path(os.environ.get("PICK_WORK") or REPO / "work")   # the picker's spectrograms, traces and fits (v3.3:
                                        # ./locate keeps them in the data folder, so a new copy of the code finds them)
REC = Path(os.environ.get("RECORDING", HERE / "recordings" / "oyster_bay")).resolve()


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj, **kw):
    with open(path, "w") as f:
        json.dump(obj, f, **kw)


def read_trace(path, ncol=2):
    """The first ncol columns (t, f, ...) of an afg trace CSV as a float array; comment and header lines skipped."""
    with open(path) as f:
        rows = [ln.split(",")[:ncol] for ln in f if ln[:1] not in "#t" and ln.strip()]
    return np.array(rows, float)


def _git_short(where=REPO):
    """The repository's short commit hash, or "" when git or the repository is not there."""
    try:
        r = subprocess.run(["git", "-C", str(where), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           timeout=10)      # s, choice: git answers in well under 1 s; a hung git must not stop a step
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def _has_outputs(work):
    """True when the folder holds any file a step wrote: anything but VERSION files and terrain tiles, in the folder
    or its S<k>/ subfolders. dev/regress.py makes S<k>/terrain links before any step runs, so an empty S<k>/ (or one
    that holds only tiles) is not an output. Symlinked folders are not followed (the terrain links). v3.2: a K/C run's
    folder (<mode>-<hash>, modes.work_dir) has its own VERSION and is not mode A's output (mode K may make it before
    mode A's folder has any file: the picker stopped)."""
    import re
    for _root, dirs, files in os.walk(work):
        dirs[:] = [d for d in dirs if d != "terrain" and not re.fullmatch(r"[KC]-[0-9a-f]{12}", d)]
        if any(f != "VERSION" for f in files):
            return True
    return False


def check_version(work, version=PIPELINE_VERSION):
    """v3.2 PR-3: work/VERSION names the pipeline version that made the folder ("v3.1 <git short hash>"). It is
    written on first use; a folder whose VERSION names another version stops the step (SystemExit), so a re-run
    never mixes, say, v3.1's pairs with v3.1.1's hold-out check. The commit hash is a note only: the same version at
    another commit may reuse the folder. A folder that already holds outputs but no VERSION predates this check, so
    v3.1 or an earlier version made it: its VERSION is written as LEGACY_VERSION ("v3.1", "folder made before VERSION
    existed") and then checked like any other, so v3.1 reuses it as before and a later version refuses it.
    Returns the version read or written."""
    p = Path(work) / "VERSION"
    if not p.exists():
        if _has_outputs(work):
            p.write_text(f"{LEGACY_VERSION} (folder made before VERSION existed)\n")
        else:
            p.write_text(" ".join(x for x in (version, _git_short()) if x) + "\n")
            return version
    words = p.read_text().split()
    found = words[0] if words else ""
    if found != version:
        raise SystemExit(f"{work} was made by pipeline {found or '(unnamed)'}, this is {version}: use another "
                         f"WALK_DATA or remove the folder (its VERSION file says so)")
    return found


# When the picker stopped short of two fly-overs there is no config.json. Until v3.3, with INPUTS, mode K's base config
# (modes.py kbase) stood in; v3.3 PR-A parks mode K (PARKED_MODE_K.md), so a step refuses to start (run.sh writes the
# parked verdict instead of running steps: modes.py parked). Mode A (no INPUTS) reads config.json as before.
if os.environ.get("INPUTS", "").strip() and not (REC / "config.json").exists():
    raise SystemExit(f"{REC / 'config.json'} is missing: the picker kept fewer than two fly-overs, mode C needs two, "
                     f"and mode K, which ran without them until v3.3, is parked (PARKED_MODE_K.md)")
CFG = read_json(REC / "config.json")
NAME = CFG["name"]
WORK = DATA / "us" / NAME
WORK.mkdir(parents=True, exist_ok=True)
check_version(WORK)
WORK_A = WORK                            # v3.2: mode A's folder (a K/C run reads its old terrain tiles from there)


def kc_run(environ=None):
    """v3.2 PR-5a (modes.py): the K/C run INPUTS (the path of an inputs.json) selects, and its work folder
    WALK_DATA/us/<recording>/<mode>-<hash>/[S<k>/] (modes.work_dir: beside mode A's files, never over them), stamped
    with KC_VERSION ("v3.2.1") and holding the normalised inputs. The run is C (modes.select_run); INPUTS_MODE, when
    set, must say C (v3.3 PR-A: K is parked and refused; until v3.3 INPUTS_MODE=K, or no config.json, chose mode K's
    fallback, from modes.k_base's config). A config with a v3.1 clock (pick_events.py --start-utc) is refused: that
    single-clock path and INPUTS would filter twice. The run tag is salted
    (modes.kc_salt, WALK_DATA/.kc_salt). Each window is checked against the ADS-B day (config "date",
    modes.day_check): a given start off the day is refused, an alternative off it is not searched (a note). Returns
    (run, work); SystemExit on bad inputs."""
    import modes
    env = os.environ if environ is None else environ
    mode = env.get("INPUTS_MODE", "").strip() or None      # v3.3 PR-A: no K default (mode K is parked)
    try:
        run = modes.select_run(modes.load(env["INPUTS"]), mode, salt=modes.kc_salt(DATA))
        notes = modes.day_check(run, CFG["date"], float(CFG["rec_len"]))
    except (modes.InputsError, OSError) as e:
        raise SystemExit(f"INPUTS: {e}") from None
    for n in notes:
        print(f"INPUTS: {n}")
    if CFG.get("clock"):
        raise SystemExit("INPUTS: this recording's config.json has a v3.1 clock (pick_events.py --start-utc); give "
                         "the start in inputs.json only (re-pick without --start-utc)")
    work = modes.work_dir(DATA, NAME, run["tag"])
    work.mkdir(parents=True, exist_ok=True)
    check_version(work, run["version"])
    modes.check_inputs_file(work, run["inputs"])
    return run, work


RUN = None                               # mode A: no inputs.json, nothing of modes.py is reached
if os.environ.get("INPUTS", "").strip():
    RUN, WORK = kc_run()                 # v3.2 K/C: every step reads and writes the K/C folder instead
SPEC = Path(os.environ.get("SPEC", REPO / CFG.get("spec", f"work/{NAME}.spec.npz")))   # afg_cli.py spectrogram output
KEY = Path(os.environ.get("ANSWER_KEY", REC / "answer_key.json"))   # grading only; absent while a test is blind

DATE = CFG["date"]                       # given: UTC date of the recording
REC_LEN = float(CFG["rec_len"])          # s


ENV_ERRORS = []                          # overrides _env could not read: step 3 and quiet_audit.py refuse to run


def _env(name, default):
    """A setting that an experiment may override from the environment. Frozen during a test, like the rest:
    frozen_overrides() names every override, step 3 logs them, and run.sh refuses them when FROZEN=1.
    An empty value is unset. A value that does not read as the default's type keeps the default and is noted in
    ENV_ERRORS, so a stray export never stops the steps that do not use it (every step imports this module);
    check_env() then stops step 3 and quiet_audit.py with the variable's name."""
    v = os.environ.get(name, "").strip()
    if not v:
        return default
    if isinstance(default, bool):
        if v.lower() in ("1", "true", "yes", "on"):
            return True
        if v.lower() in ("0", "false", "no", "off"):
            return False
    else:
        try:
            return type(default)(v)
        except ValueError:
            pass
    ENV_ERRORS.append(f"{name}={os.environ[name]!r} does not read as {type(default).__name__} (default {default!r})")
    return default


def check_env():
    """Stop (SystemExit) if any quiet-check override could not be read: the run would not be the one asked for."""
    if ENV_ERRORS:
        raise SystemExit("unreadable setting(s) in the environment: " + "; ".join(ENV_ERRORS))


OVERRIDE_PREFIXES = ("QUIET_", "HEARD_")         # every quiet-check setting _env reads, and any misspelt one
OVERRIDE_NAMES = ("EVENT_EXEMPT_S", "STEP4_PRUNE",    # STEP4_PRUNE (PR #16): which pairs reach the fine pass
                  "KC_PASS_TEST")                    # v3.2 PR-5f: which heard/pass evidence K and C use
KC_ONLY_OVERRIDES = ("KC_PASS_TEST",)            # v3.2 PR-5f review: read by K and C only, so steps 1-5 (mode A) never
                                                 # print or record them (step3_quiet.overrides_text); a frozen run
                                                 # still refuses them (frozen_overrides, run.sh, blind_check.sh)


def frozen_overrides(environ=None):
    """Names of the environment variables that override a quiet-check setting (QUIET_*, HEARD_*, EVENT_EXEMPT_S),
    or step 4's STEP4_PRUNE (PR #16: it changes which pairs reach the fine pass; STEP4_MODE and STEP4_WORKERS do not
    change the ranking and are not listed), or K's and C's KC_PASS_TEST (v3.2 PR-5f: which heard/pass evidence they
    use), sorted. Any name with those prefixes counts, read by _env or not: a misspelt override is also not a frozen
    run. A blind run (FROZEN=1) refuses to start while any is set (run.sh matches the same names)."""
    env = os.environ if environ is None else environ
    return sorted(k for k in env if k.startswith(OVERRIDE_PREFIXES) or k in OVERRIDE_NAMES)


# The quiet check has two modes (QUIET.md). "v2" is the frozen baseline: time masks only. "heard" asks each
# nearby aircraft whether its own tone is in the recording, so quiet time can be the whole recording again.
# Their defaults, with what each means and where it comes from, are settings.QUIET_DEFAULTS.
_Q = QUIET_DEFAULTS
QUIET_MODE = _env("QUIET_MODE", _Q["QUIET_MODE"])
HEARD_Z = _env("HEARD_Z", _Q["HEARD_Z"])
HEARD_INJECT_DB = _env("HEARD_INJECT_DB", _Q["HEARD_INJECT_DB"])
HEARD_TONE = _env("HEARD_TONE", _Q["HEARD_TONE"])
HEARD_MIN_S = _env("HEARD_MIN_S", _Q["HEARD_MIN_S"])
HEARD_STEADY_S = _env("HEARD_STEADY_S", _Q["HEARD_STEADY_S"])
HEARD_SITE_OFFSETS = _env("HEARD_SITE_OFFSETS", _Q["HEARD_SITE_OFFSETS"])
HEARD_MASK_BOXES = _env("HEARD_MASK_BOXES", _Q["HEARD_MASK_BOXES"])
EVENT_EXEMPT_S = _env("EVENT_EXEMPT_S", _Q["EVENT_EXEMPT_S"])
QUIET_KEEP_V2 = _env("QUIET_KEEP_V2", _Q["QUIET_KEEP_V2"])
QUIET_MIN_UNHEARD = _env("QUIET_MIN_UNHEARD", _Q["QUIET_MIN_UNHEARD"])
QUIET_MIN_ELEV_DEG = _env("QUIET_MIN_ELEV_DEG", _Q["QUIET_MIN_ELEV_DEG"])
QUIET_WORKERS = _env("QUIET_WORKERS", min(8, os.cpu_count() or 1))   # processes; they share one small heard map
# v3.2 PR-5f: the heard/pass evidence of modes K and C, settings.KC_PASS_TEST ("heard") unless the environment variable
# KC_PASS_TEST is set (an empty value is unset). kt_evidence.pass_test_mode refuses a value other than "heard", "pass"
# and "off"; a frozen run refuses the variable itself (OVERRIDE_NAMES). Mode A never reads it
KC_PASS_TEST = os.environ.get("KC_PASS_TEST", "").strip() or KC_PASS_TEST
HOLDOUTS = CFG.get("holdouts") or [{"t": float(x)} for x in CFG.get("holdout_s", [])]   # kept out of the search
HOLDOUT_S = [float(h["t"]) for h in HOLDOUTS]
DETECTIONS = [tuple(map(float, d)) for d in CFG.get("detections", [])]   # every detection box (core span, s)
CLOCK = CFG.get("clock")                 # v3.1 option: {"rec_start_utc": s, "tol_s": s} when the start is known
WINDOWS = ()                             # v3.2 mode C: the clock windows ((start, tol), ...), the given start first
if RUN is not None:
    import modes
    WINDOWS = modes.clock_windows(RUN)


def events():
    """The two measured fly-overs, as afg_cli's _load_events returns them: search constraints
    (t_rec, v/k/d windows, f0, t_tol), traced ridge points, and the straight-line fit."""
    evs, traces, fits = [], [], []
    for path in CFG["events"]:
        e = read_json(REC / path)
        e["trace_csv"] = str((REC / path).parent / e["trace_csv"])       # v3: event files may sit one level up
        c = dict(e["constraints"])
        c["half_span_s"] = e.get("half_span_s", 60.0)
        c["name"] = e.get("name", path)
        evs.append(c)
        t, f = read_trace(Path(e["trace_csv"])).T
        traces.append((t, f))
        fits.append(e["fit"])
    return evs, traces, fits



def quiet_intervals(evs, mode=None):
    """When the recording is known to hear no plane (v2, the video's rule): only the time BETWEEN the two
    search fly-overs (from the end of the first's traced span to the start of the second's), minus
    +-(HOLD_HALF + GUARD) around every hold-out fly-over and +-DET_PAD around every detection box,
    kept or dropped by the picker. v1 used the whole recording and only the search events; in busy
    airspace the picker misses or misfits real passes, and those vetoed the true spot (blind test 1).

    In "heard" mode the per-aircraft heard test takes over from the masks, and quiet time is the whole
    recording minus the two search fly-overs' spans (HEARD_MASK_BOXES puts v2's masks back)."""
    if (mode or QUIET_MODE) == "heard":
        from quiet_heard import quiet_time
        return quiet_time(evs, REC_LEN, GUARD, v2_masks() if HEARD_MASK_BOXES else ())
    e1, e2 = sorted(evs, key=lambda e: e["t_rec"])[:2]
    lo = e1["t_rec"] + GUARD + e1["half_span_s"]
    hi = e2["t_rec"] - GUARD - e2["half_span_s"]
    busy = v2_masks()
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


def v2_masks():
    """v2's busy spans: +-(GUARD + HOLD_HALF) around every hold-out and +-DET_PAD around every detection box."""
    busy = [(t - GUARD - HOLD_HALF, t + GUARD + HOLD_HALF) for t in HOLDOUT_S]
    return busy + [(a - DET_PAD, b + DET_PAD) for a, b in DETECTIONS]


# ---- flights ------------------------------------------------------------------------------------------

def heights(p, ref=None, msl=False):
    """Ellipsoidal height (m) for raw flyloc points (cols t, lat, lon, baro_ft, geom_ft, gs_kt, trk, vr, flags).
    The rule: geometric (GNSS, ellipsoidal) where present; else baro + the median geom - baro offset of ref's
    samples that have both, when it has at least 3; with fewer, NaN if ref has any geometric height (the sample is
    dropped), and baro + GEOID_N if it has none (baro read as height above sea level).
    v3.1.1 (PLAN_v3.2 4d): one rule for every step. ref (default p) is the points the offset and the branch are
    taken from: resample() passes the whole cache row (row_points) as p, and afg_tracks passes a window of it as p
    with the whole row as ref, so both give a sample the same offset. msl=True returns the same heights above sea
    level (HAE - GEOID_N), afg's datum: rows with no geometric height are plain baro, as afg's own finalize gives
    them, so they come out the same float (no + GEOID_N - GEOID_N round trip)."""
    from flyloc import geo
    r = p if ref is None else ref
    baro, geom = p[:, 3], p[:, 4]
    both = np.isfinite(r[:, 3]) & np.isfinite(r[:, 4])
    if both.sum() >= 3:
        off = float(np.median(r[both, 4] - r[both, 3]))
        h = np.where(np.isfinite(geom), geom, baro + off) * geo.FT
    elif np.isfinite(r[:, 4]).any():
        h = geom * geo.FT
    else:
        return baro * geo.FT if msl else baro * geo.FT + GEOID_N
    return h - GEOID_N if msl else h


def row_points(z, row):
    """A cache row's raw points, time-sorted, with repeats (< 0.05 s after the previous one) dropped: the points
    resample() takes heights over (before it splits them into pieces at gaps)."""
    p = z["pts"][z["start"][row]: z["start"][row] + z["length"][row]]
    p = p[np.argsort(p[:, 0], kind="stable")]
    return p[np.concatenate([[True], np.diff(p[:, 0]) > 0.05])] if len(p) else p


def load_cache():
    from flyloc import adsb
    z = adsb.read_cache(adsb.cache_path(DATE, CONUS))      # v3.3: the points stay on disk, read as they are used
    table = adsb.type_table()
    cls = np.array([adsb.classify(str(t), str(c), table) for t, c in zip(z["type"], z["cat"])])
    return z, cls


def ecef_day(lat, lon, h, chunk=1 << 20):
    """geo.ecef for a whole day's samples, a piece at a time: the same numbers without its GBs of in-between arrays."""
    from flyloc import geo
    X = np.empty((len(lat), 3))
    for i in range(0, len(lat), chunk):
        s = slice(i, i + chunk)
        X[s] = geo.ecef(lat[s], lon[s], h[s])
    return X


def resample(z, cls, classes, dt=4.0):
    """Flights of the given classes as samples every dt s (gaps > 45 s split a flight into pieces):
    piece id, time, lat, lon, ellipsoidal height, ground speed, heading. 'src' maps piece -> cache row."""
    from flyloc import geo
    cols = {k: [] for k in ("fid", "t", "lat", "lon", "h", "gs", "trk")}
    packed, src, n = {k: [] for k in cols}, [], 0

    def pack():
        """The pieces so far as one array per column: a hundred thousand small arrays left lying would keep twice
        the memory (v3.3)."""
        for k, v in cols.items():
            if v:
                packed[k].append(np.concatenate(v))
                v.clear()

    for k in np.flatnonzero(np.isin(cls, classes)):
        p = row_points(z, k)
        h = heights(p)
        ok = np.isfinite(h) & np.isfinite(p[:, 5]) & np.isfinite(p[:, 6])
        p, h = p[ok], h[ok]
        if len(p) < 3:
            continue
        for seg in np.split(np.arange(len(p)), np.where(np.diff(p[:, 0]) > 45.0)[0] + 1):
            t = p[seg, 0]
            if t[-1] - t[0] < 30:
                continue
            tq = np.arange(np.ceil(t[0] / dt) * dt, t[-1], dt)
            if len(tq) < 3:
                continue
            trk = np.radians(p[seg, 6])
            cols["fid"].append(np.full(len(tq), len(src), np.int32))
            cols["t"].append(tq)
            cols["lat"].append(np.interp(tq, t, p[seg, 1]))
            cols["lon"].append(np.interp(tq, t, p[seg, 2]))
            cols["h"].append(np.interp(tq, t, h[seg]))
            cols["gs"].append(np.interp(tq, t, p[seg, 5]) * geo.KT)
            cols["trk"].append(np.arctan2(np.interp(tq, t, np.sin(trk)), np.interp(tq, t, np.cos(trk))))
            src.append(k)
            n += len(tq)
            if n > 1_000_000:
                pack()
                n = 0
    pack()
    none = {k: np.empty(0, np.int32 if k == "fid" else float) for k in cols}            # no flight of these classes
    S = {k: np.concatenate(packed.pop(k) or [none[k]]) for k in cols}      # a column at a time: a day is over 1.5 GB
    S["src"] = np.array(src, np.int64)
    return S


def day_samples(z, cls, classes):
    """resample() of the day's flights, worked out once per day and kept next to the day's extract: every search needs
    it two or three times, and it takes 15 s and 2 GB. The arrays are read-only maps of the files, so memory holds
    only what is being read. The pieces of PAIR_CLASSES come first and are all a step gets that asks for those; they
    also have "hagl", the height above the ground under the plane (step 2 needs it; NaN below 30 m above sea level).
    Another set of classes, or a full disk, gives resample() itself."""
    from flyloc import adsb
    every = tuple(QUIET_R)
    if classes not in (PAIR_CLASSES, every) or not set(PAIR_CLASSES) < set(every):
        return resample(z, cls, classes)
    used = np.where(np.isin(cls, every), cls, "").astype("U8")        # which flights count, and as what
    made = adsb.cache_path(DATE, CONUS)
    folder = made.with_name(f"{made.stem}_4s_{hashlib.sha256(used.tobytes()).hexdigest()[:10]}")
    pair = classes == PAIR_CLASSES
    try:
        if not folder.exists():
            _write_samples(z, cls, every, folder)
        n = json.loads((folder / "counts.json").read_text())
        if pair and not (folder / "hagl.npy").exists():
            _write_heights(folder, n["samples"])
    except OSError as e:
        print(f"  the day's samples are not kept on disk ({e})")
        return resample(z, cls, classes)
    S = {k: np.load(folder / f"{k}.npy", mmap_mode="r") for k in (*SAMPLE_COLUMNS, "src", *["hagl"] * pair)}
    return {k: v[:n["pieces"] if k == "src" else n["samples"]] for k, v in S.items()} if pair else S


SAMPLE_COLUMNS = ("fid", "t", "lat", "lon", "h", "gs", "trk")


def _write_samples(z, cls, every, folder):
    """day_samples' files, in a folder that appears only when it is complete."""
    rest = tuple(c for c in every if c not in PAIR_CLASSES)
    tmp = folder.with_name(f"{folder.name}.{os.getpid()}.tmp")
    tmp.mkdir(parents=True)
    try:
        S = resample(z, cls, PAIR_CLASSES)
        n = {"samples": len(S["t"]), "pieces": len(S["src"])}
        more = resample(z, cls, rest)
        more["fid"] += n["pieces"]
        for k in (*SAMPLE_COLUMNS, "src"):
            with open(tmp / f"{k}.npy", "wb") as f:                  # plain writes: a full disk is an OSError
                np.lib.format.write_array_header_1_0(f, {"descr": np.lib.format.dtype_to_descr(S[k].dtype),
                                                         "fortran_order": False, "shape": (len(S[k]) + len(more[k]),)})
                S[k].tofile(f)
                more[k].astype(S[k].dtype).tofile(f)
            del S[k]
        (tmp / "counts.json").write_text(json.dumps(n))
        if not folder.exists():
            tmp.rename(folder)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write_heights(folder, n):
    """day_samples' "hagl": the height above the ground of the first n samples (step2_pairs.heights_above_ground)."""
    lat, lon, h = (np.load(folder / f"{k}.npy", mmap_mode="r")[:n] for k in ("lat", "lon", "h"))
    up = np.flatnonzero(h - GEOID_N > 30)
    ter = Terrain()
    ter.prefetch(lat[up], lon[up], keep=False)
    hagl = np.full(n, np.nan)
    hagl[up] = h[up] - (ter.sample(lat[up], lon[up], keep=False) + GEOID_N)
    tmp = folder / f"hagl.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, hagl)
    tmp.replace(folder / "hagl.npy")


def afg_tracks(z, cls, windows, path):
    """Write the cache rows in `windows` ({row: (t0, t1)}) as an afg tracks.npz, so afg's own
    resampling and curve model run on them. Returns {afg fid: (row, t_first, t_last)}.
    v3.1.1 (PLAN_v3.2 4d): the heights follow heights()'s rule over the whole cache row, as in steps 2, 3 and 5's
    pass 1, written above sea level (msl=True), the datum afg's Resampled and curve model use with the microphone
    at elev + 2 m. v3.1 called afg's finalize(acc, "auto", 1013.25, GEOID_N): the same float where a sample has a
    geometric height or its row has none, but a baro-only sample of a row with geometric heights got baro at
    standard pressure, without the row's geom - baro offset (a 1000 hPa day: about 13 hPa x 8.3 m/hPa = 110 m;
    8.3 is afg's HPA_TO_M); and where the row has fewer than 3 samples with both, such a sample, which steps 2 and
    3 drop, is now dropped here too, before the split, so the gap it leaves splits the flight at 45 s as in
    resample() (dropped after it, afg would bridge the gap, and a piece of nothing but such samples would keep an
    owner entry with no samples). finalize's other step, dropping samples with no height (v3.1 dropped them too)
    or no position after the split, is kept as it was."""
    from afg import adsb as aadsb
    from afg.common import FPM, FT, KT
    acc = aadsb._Acc()
    owner, hs = [], []
    for row, (t0, t1) in sorted(windows.items()):
        full = row_points(z, row)
        p = z["pts"][z["start"][row]: z["start"][row] + z["length"][row]]
        p = p[np.argsort(p[:, 0], kind="stable")]
        p = p[(p[:, 0] >= t0) & (p[:, 0] <= t1)]
        p = p[np.concatenate([[True], np.diff(p[:, 0]) > 0.05])] if len(p) else p
        if len(p) < 3:
            continue
        h = heights(p, ref=full, msl=True)
        flags = p[:, 8].astype(int)
        brk = ((flags & 2) > 0) | ((flags & 1) > 0)
        keep = np.isfinite(h) | ~np.isfinite(p[:, 3])     # all but the baro-only samples heights() drops (4d)
        if not keep.all():                                # drop them before the split, as resample() does
            brk = np.r_[brk[keep][:1], np.diff(np.cumsum(brk)[keep]) > 0]   # a dropped sample's break -> next kept
            p, h = p[keep], h[keep]
            if len(p) < 3:
                continue
        seg = {"t": p[:, 0], "lat": p[:, 1], "lon": p[:, 2], "alt_baro": p[:, 3] * FT, "alt_geom": p[:, 4] * FT,
               "gs": p[:, 5] * KT, "trk": p[:, 6], "vr": p[:, 7] * FPM}
        meta = {"hex": str(z["icao"][row]), "type": str(z["type"][row]), "reg": str(z["reg"][row]),
                "category": str(z["cat"][row]), "desc": str(z["desc"][row]), "cls": str(cls[row]), "src": "flyloc"}
        for s, e in aadsb._segments(seg["t"], brk, 45.0):
            n0 = len(acc.flights)
            acc.add_segment(dict(meta), {k: v[s:e] for k, v in seg.items()})
            if len(acc.flights) > n0:
                owner.append((int(row), float(seg["t"][s]), float(seg["t"][e - 1])))
                hs.append(h[s:e])                # _Acc.finish concatenates the segments in this same order
    cols, flights = acc.finish()
    cols["h"] = np.concatenate(hs)
    ok = np.isfinite(cols["h"]) & np.isfinite(cols["lat"]) & np.isfinite(cols["lon"])     # as finalize
    cols = {k: v[ok] for k, v in cols.items()}
    aadsb.save_tracks(path, cols, flights, {"source": "flyloc cache", "geoid_n": GEOID_N})
    return dict(enumerate(owner))


# ---- terrain (AWS Terrarium tiles, ~250 m at zoom 9) ----------------------------------------------------

class Terrain:
    """Ground height above sea level; .sample(lat, lon) like afg's ElevationModel.
    v3.2 PR-3: tiles are cached once for every recording in DATA/terrain (v3.1: in each WORK/terrain, so every
    recording and search downloaded its own copies). A tile already in this WORK's terrain folder is read from there,
    so an old run reads the very files it read before; a missing tile is downloaded into DATA/terrain. A tile is
    the same file wherever it is cached, so the heights are the same.
    v3.1.1 (PLAN_v3.2 4c): .sample looks each tile up once for all its points (v3.1: one Python call per point), with
    the same pixel and the same height; keep=False (step 2, which samples a day of traffic across the US) reads a
    tile, uses it and drops it instead of holding every tile of the country in memory."""
    ZOOM = 9
    URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
    # downloads go through aria2c (flyloc.net), which retries a dropped connection itself; changes no height

    def __init__(self, shared=None, local=None):
        self.cache = {}
        self.shared = Path(shared) if shared else DATA / "terrain"      # where new tiles go
        self.local = Path(local) if local else WORK_A / "terrain"       # v3.1's folder: read when the tile is there
                                                                        # (v3.2: mode A's, also in a K/C run)
        self.shared.mkdir(parents=True, exist_ok=True)

    def path(self, key):
        """The tile's file: the WORK copy when it exists, else the shared cache's."""
        name = f"{self.ZOOM}_{key[0]}_{key[1]}.png"
        p = self.local / name
        return p if p.exists() else self.shared / name

    def _xy(self, lat, lon):
        n = 2 ** self.ZOOM
        x = (np.asarray(lon, float) + 180.0) / 360.0 * n
        lr = np.radians(np.asarray(lat, float))
        return x, (1.0 - np.log(np.tan(lr) + 1 / np.cos(lr)) / math.pi) / 2.0 * n

    def _fetch(self, key):
        """The tile's file, downloaded first (aria2c, which retries a dropped connection) when it is in neither
        folder. Tiles are written whole, so runs and the fine pass's threads (scorer.py) can share the cache."""
        p = self.path(key)
        if not p.exists():
            from flyloc import net
            net.download(self.URL.format(z=self.ZOOM, x=key[0], y=key[1]), p, connections=1)
        return p

    def _tile(self, key, keep=True):
        if key in self.cache:
            return self.cache[key]
        import matplotlib.image as mi
        a = np.round(mi.imread(self._fetch(key))[..., :3] * 255.0)
        t = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
        if keep:
            self.cache[key] = t
        return t

    def _pixels(self, lat, lon, chunk=1 << 21):
        """Each point's tile, as x << 16 | y, and its pixel in it, as row << 8 | column: 6 bytes a point, worked out a
        piece at a time, because step 2 asks for a day of traffic at once."""
        lat, lon = np.ravel(lat), np.ravel(lon)
        tile, pixel = np.empty(lat.size, np.int32), np.empty(lat.size, np.uint16)
        for i in range(0, lat.size, chunk):
            s = slice(i, i + chunk)
            x, y = self._xy(lat[s], lon[s])
            tx, ty = np.floor(x), np.floor(y)
            tile[s] = tx.astype(np.int32) << 16 | ty.astype(np.int32)
            px, py = (np.clip(((a - b) * 256).astype(int), 0, 255) for a, b in ((x, tx), (y, ty)))
            pixel[s] = py << 8 | px
        return tile, pixel

    def prefetch(self, lat, lon, keep=True):
        """Download the missing tiles in parallel; keep=True also reads them into memory (keep=False: on disk only).
        Returns the number of tiles under the points."""
        from flyloc import net
        keys = [(int(k) >> 16, int(k) & 0xffff) for k in np.unique(self._pixels(lat, lon)[0])]
        missing = [(self.URL.format(z=self.ZOOM, x=k[0], y=k[1]), self.path(k)) for k in keys
                   if not self.path(k).exists()]
        if missing:
            net.download_many(missing, connections=16)        # one aria2c run for all of them
        if keep:
            for k in keys:
                self._tile(k)
        return len(keys)

    def sample(self, lat, lon, keep=True):
        tile, pixel = self._pixels(lat, lon)
        out = np.empty(tile.size)
        if tile.size:                                # the points of each tile together, the tiles in sorted order
            order = np.argsort(tile, kind="stable")
            tile = tile[order]
            ends = np.flatnonzero(np.r_[True, tile[1:] != tile[:-1], True])
            for i0, i1 in pairwise(ends):
                i, k = order[i0:i1], int(tile[i0])
                out[i] = self._tile((k >> 16, k & 0xffff), keep).ravel()[pixel[i]]
        return np.maximum(out, 0.0, out=out).reshape(np.shape(lat))     # water -> sea level


def dist_m(lat1, lon1, lat2, lon2):
    from flyloc import geo
    return geo.dist_m(lat1, lon1, lat2, lon2)


def truth():
    """The answer key, or None while the test is blind. Read only after the ranking is final."""
    return json.load(open(KEY)) if KEY.exists() else None


def grade(lat, lon):
    """Distance (m) from the answer. Only for reporting, after the ranking is final."""
    t = truth()
    return float(dist_m(t["lat"], t["lon"], lat, lon))
