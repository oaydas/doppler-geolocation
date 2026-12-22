"""Golden hashes: has a change left every pipeline output as it was?

Every output of a run is hashed by its content, not its bytes, so the same numbers give the same hash whatever
wrote the file and wherever it sits:
  .npz    per array: its name, dtype.str, shape and C-order bytes; arrays sorted by name (zip time stamps, member
          order and compression do not count)
  .json   json.loads, then dumps(sort_keys=True); absolute paths (and strings holding the run's own folder) become
          "<path>", so a run in another folder hashes the same; relative paths such as "work/NAME.spec.npz" or a
          search's "NAME/S2" are values and are kept
  other   the file's bytes (the picker's trace CSVs)
Hashed: every npz/json of the run's work folder, and the picker's files of its recording folder (config.json,
E*/H* .json/.csv, S*/config.json; not answer_key.json or results/), plus the verdict lines of step 5's log (VERDICT
and finalist lines). Figures, reports, logs (they hold timings) and the terrain tiles are not hashed.
Diagnostics sidecars (v3.2 PR-2: *_diag.json, such as pairs_diag.json and holdout_diag.json) are hashed apart, under
"diag": they describe a run and no result depends on them, so 'compare' does not count them as a difference, and a
record made before they existed still compares equal. (The picker's work/NAME.candidates.json is outside the run's
work folder and is not hashed.)

'record' also writes the environment a run depends on: interpreter, numpy/scipy/matplotlib/pillow versions, the
BLAS build and thread variables, PYTHONHASHSEED, the scorer (STEP4_MODE, STEP4_WORKERS), KC_PASS_TEST when it is set
(v3.2 PR-5f: K's and C's heard/pass evidence; left out when unset, so a record made without it is the same as
before), the git commit, and SHA-256 of the aircraft type table, of the day's region npz (the ADS-B input) and of
each audio file and spectrogram. Two records whose environments differ can differ for that reason alone; 'compare'
prints both (two DEV_OUTs made with different KC_PASS_TEST values show an environment difference).

    python dev/golden.py record DEV_OUT [--out FILE]          every run dev/regress.py made under DEV_OUT/runs/
    python dev/golden.py record --name NAME --walk WALK_DATA --rec RECORDINGS/NAME --out FILE   one run.sh run
    ... record --name NAME ... --mode TAG     v3.2: that run's K/C outputs (WORK/TAG/, the log NAME.TAG.holdout.log)
    python dev/golden.py compare A.json B.json                 exit 1 if any output differs
    python dev/golden.py close DEV_OUT_A DEV_OUT_B [--rtol 1e-5]   PR #16: equal up to a tolerance (exit 1 if not),
                                                               K/C folders included; for STEP4_MODE=reference against
                                                               the compiled scorer (scores differ in about the 7th
                                                               digit): scores within rtol, coordinates within 1e-7 deg,
                                                               times within 1e-3 s, printed lines within one unit of
                                                               their last place, integers, strings and order exact

v3.2 (PR-5a): a K/C run's outputs sit in WORK/<mode>-<hash>/ (modes.work_dir). A mode A record leaves those folders
out, so a K/C run beside mode A changes no mode A hash (no such folder existed before v3.2); --mode TAG records them.
v3.2 stage 5e: a DEV_OUT record also hashes every K/C folder of a run (dev/regress.py's k3, k15 and c60 modes) under
the run's "kc", keyed "K-<tag>" or "C-<tag>" (kc_hashes): seeds_k.json, ranked_k.json, evidence_k.json,
result_k.json, measure/, a C run's steps 2-5 files, and the "VERDICT (K): ..." line of its kt_verdict.py log (v3.2.1:
no decoy folders; k3 and k15 make a C folder, or a K one when the pick stopped). The tag is the inputs' HMAC under
the DEV_CACHE's salt (modes.kc_salt), so it is normalised away,
and strings that name the tag folder count as paths; the salt's SHA-256 goes into the environment ("kc_salt"), so two
DEV_OUTs with different salts show an environment difference, not an output one. inputs.json is not hashed: it is
regress.py's own input, and an unsalted hash of a start time to the second could be brute-forced (PLAN_v3.2 PR-6).
A run without K/C folders gets no "kc" key and its record is the same as before; compare() reads "kc" when there.

Determinism: dev/determinism.sh runs the same matrix twice into two DEV_OUTs with different hash seeds and the
same DEV_CACHE (so the terrain tiles are the same files), then compares the two records.
The record holds verdict text and hashes of run outputs: keep it in DEV_OUT, outside git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
US = HERE.parent
REPO = US.parents[2]
sys.path.insert(0, str(US))
from settings import CONUS  # v3.2 PR-3: no I/O, unlike common.py, which reads a config at import

SKIP_DIRS = {"terrain", "report", "tiles", "__pycache__"}
KC_DIR = re.compile(r"^[KC]-[0-9a-f]{12}$")   # v3.2: a K/C run's folder in WORK (modes.work_dir, modes.HASH_LEN)
SCORER_ENV = ("STEP4_MODE", "STEP4_WORKERS")   # PR #16: which step 4 / kt_score scorer ran (with numba's version:
                                               # without numba "fast" falls back to "reference")
KC_ENV = ("KC_PASS_TEST",)               # v3.2 PR-5f: K's and C's heard/pass evidence; recorded only when set, so a
                                         # record made without it is the same as before 5f
KC_SKIP = ("inputs.json",)               # v3.2 5e: not hashed in a K/C folder (the docstring: low-entropy input)
DIAG_FILES = ("*_diag.json",)            # v3.2 PR-2 diagnostics sidecars: hashed under "diag", never compared
BLAS_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "MKL_CBWR", "OPENBLAS_CORETYPE")


def _h():
    return hashlib.sha256()


def sha256_file(path, chunk=1 << 22):
    h = _h()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _array_hash(name, a):
    h = _h()
    h.update(name.encode())
    if a.dtype.hasobject:                               # pickled object arrays: their values, not their pointers
        h.update(b"object")
        h.update(repr(a.shape).encode())
        h.update(json.dumps(a.tolist(), sort_keys=True, default=repr).encode())
    else:
        h.update(a.dtype.str.encode())
        h.update(repr(tuple(a.shape)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def canon_npz(path):
    """{'sha256': hash of the whole file's arrays, 'arrays': {name: hash}}: content only, sorted by array name."""
    def read(pickle):
        with np.load(path, allow_pickle=pickle) as z:
            return {k: _array_hash(k, z[k]) for k in sorted(z.files)}
    try:
        arrays = read(False)
    except ValueError:                                  # an object array (the pipeline writes none today)
        arrays = read(True)
    names = sorted(arrays)
    h = _h()
    for k in names:
        h.update(f"{k}\0{arrays[k]}\n".encode())
    return {"sha256": h.hexdigest(), "arrays": arrays}


def is_abs_path(s):
    """A POSIX absolute path, or a Windows one (C:\\... or C:/..., or \\\\server\\...)."""
    return s.startswith(("/", "\\\\")) or (len(s) > 2 and s[0].isalpha() and s[1] == ":" and s[2] in "/\\")


def strip_paths(obj, roots=()):
    """Replace every absolute path, and every string holding one of the run's folders, by "<path>"."""
    if isinstance(obj, dict):
        return {k: strip_paths(v, roots) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strip_paths(v, roots) for v in obj]
    if isinstance(obj, str) and (is_abs_path(obj) or any(r and r in obj for r in roots)):
        return "<path>"
    return obj


def canon_json_text(text, roots=()):
    return json.dumps(strip_paths(json.loads(text), roots), sort_keys=True)


def canon_json(path, roots=()):
    with open(path, encoding="utf-8") as f:
        return _h_text(canon_json_text(f.read(), roots))


def _h_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def file_hash(path, roots=()):
    path = Path(path)
    if path.suffix == ".npz":
        return canon_npz(path)
    if path.suffix == ".json":
        return {"sha256": canon_json(path, roots)}
    return {"sha256": sha256_file(path)}


def _files(root, patterns):
    out = []
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not SKIP_DIRS & set(rel.parts) and any(p.match(x) for x in patterns) and \
                not (len(rel.parts) > 1 and KC_DIR.match(rel.parts[0])):      # v3.2: K/C outputs are their own
            out.append(p)
    return out


def verdict_lines(log):
    """Step 5's VERDICT line and finalist lines, as printed (run.sh shows the same lines)."""
    log = Path(log)
    if not log.exists():
        return []
    with open(log, errors="replace") as f:
        return [ln.rstrip("\n") for ln in f if ln.startswith(("VERDICT", "  finalist"))]


def rec_files(rec):
    """The picker's files of a recording folder: config.json, E*/H* .json/.csv, S*/config.json (not the answer key,
    old results or anything else a person left there, so an in-tree recording hashes like its copy)."""
    rec = Path(rec)
    out = [rec / "config.json"] if (rec / "config.json").is_file() else []
    out += [p for p in rec.glob("[EH]*") if p.is_file() and p.suffix in (".json", ".csv")]
    out += [p for p in rec.glob("S*/config.json") if p.is_file()]
    return sorted(out)


def run_hashes(name, work, rec, holdout_log, roots=(), skip=()):
    """Hashes of one run: every npz/json under its work folder, the picker's files in its recording folder,
    and the verdict lines. (name: the run's NAME, kept for the callers; paths are stripped by root.) v3.2: rec None
    (a K/C folder has no recording of its own), skip: file names not hashed (KC_SKIP)."""
    roots = tuple(str(r) for r in roots if r)
    files, diag = {}, {}
    if Path(work).is_dir():
        for p in _files(work, ("*.npz", "*.json")):
            if p.name in skip:
                continue
            to = diag if any(p.match(x) for x in DIAG_FILES) else files
            to["work/" + p.relative_to(work).as_posix()] = file_hash(p, roots)
    if rec is not None and Path(rec).is_dir():
        for p in rec_files(rec):
            files["rec/" + p.relative_to(rec).as_posix()] = file_hash(p, roots)
    lines = verdict_lines(holdout_log)
    return {"files": files, "diag": diag, "verdict": next((ln for ln in lines if ln.startswith("VERDICT")), None),
            "verdict_lines_sha256": _h_text("\n".join(lines))}


def kc_hashes(name, work, walk, roots=()):
    """v3.2 stage 5e: run_hashes of each K/C folder WORK/<K|C>-<hash>/ of one run, keyed by its mode and "<tag>"
    ("K-<tag>"; a second folder of one mode "K-<tag>#2", in folder-name order): the tag is salted per DEV_CACHE, and a
    string holding the folder's name counts as a path. Verdict lines: the "VERDICT (K): ..." line of kt_verdict.py's
    log (WALK/NAME.<tag>.verdict.log). inputs.json is skipped (KC_SKIP). {} when the run has no K/C folder."""
    work, walk = Path(work), Path(walk)
    out, seen = {}, {}
    dirs = sorted(p for p in work.iterdir() if p.is_dir() and KC_DIR.match(p.name)) if work.is_dir() else []
    for d in dirs:
        key = f"{d.name[0]}-<tag>"
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key += f"#{seen[key]}"
        out[key] = run_hashes(name, d, None, walk / f"{name}.{d.name}.verdict.log", roots=(*roots, d.name),
                              skip=KC_SKIP)
    return out


# ---- environment --------------------------------------------------------------------------------------------

def _version(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "?")
    except ImportError:
        return None


def _blas():
    try:
        cfg = np.show_config(mode="dicts")
        deps = cfg.get("Build Dependencies", {})
        return {k: {x: deps[k].get(x) for x in ("name", "version", "openblas configuration") if x in deps[k]}
                for k in ("blas", "lapack") if k in deps}
    except Exception as e:                              # older numpy: no dict mode
        return {"error": f"{type(e).__name__}: {e}"}


def _terrain(walk, name):
    """One run's terrain tile folders, in common.Terrain.path's lookup order: v3.1's WORK/terrain first (a tile there
    is read from there), then v3.2 PR-3's shared WALK_DATA/terrain. Both are given when both exist, since a re-run
    over an old WORK reads tiles from both (common.Terrain always creates the shared one)."""
    return [d for d in (Path(walk) / "us" / name / "terrain", Path(walk) / "terrain") if d.is_dir()]


def _git(where=REPO):
    """The commit of the checkout that holds `where` (this file's, or for one run.sh run, its recording's)."""
    try:
        head = subprocess.run(["git", "-C", str(where), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(where), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": head, "dirty": bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_top(where):
    try:
        return subprocess.run(["git", "-C", str(where), "rev-parse", "--show-toplevel"], capture_output=True,
                              text=True, check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _maybe_sha(path):
    path = Path(path)
    return {"path_name": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size} if path.is_file() \
        else {"path_name": path.name, "missing": True}


def data_files(data, dates):
    """The aircraft type table and each date's region npz in flyloc's data folder (the pipeline's ADS-B input)."""
    if not data:
        return {}
    os.environ["FLYLOC_DATA"] = str(data)               # flyloc reads it when asked for a path
    sys.path.insert(0, str(REPO / "flyover-locate"))
    from flyloc import adsb, data_root
    out = {"type_table": _maybe_sha(data_root() / "icao_aircraft_types2.json")}
    for d in sorted(set(dates)):
        out[f"region_{d}"] = _maybe_sha(adsb.cache_path(d, CONUS))
    return out


def environment(data=None, dates=(), audio=(), specs=(), terrain=None, git_at=REPO, salts=()):
    env = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
           "machine": platform.machine(), "cpus": os.cpu_count(),
           "versions": {m: _version(m) for m in ("numpy", "scipy", "matplotlib", "PIL", "numba")},
           "blas": _blas(), "env": {**{k: os.environ.get(k) for k in (*BLAS_ENV, "PYTHONHASHSEED", *SCORER_ENV)},
                                    **{k: os.environ[k] for k in KC_ENV if k in os.environ}},
           "git": _git(git_at),
           "inputs": data_files(data, dates)}
    for p in sorted(set(map(str, audio))):
        env["inputs"]["audio:" + Path(p).name] = _maybe_sha(p)
    for p in sorted(set(map(str, specs))):
        env["inputs"]["spec:" + Path(p).name] = file_hash(p)["sha256"] if Path(p).is_file() else "missing"
    dirs = [Path(d) for d in ([terrain] if isinstance(terrain, (str, Path)) else terrain or ()) if Path(d).is_dir()]
    if dirs:                                             # the tile cache: which tiles, with which content
        tiles = {}                                       # name -> the file read: the first folder that has it
        for d in dirs:
            for t in d.glob("*.png"):
                tiles.setdefault(t.name, t)
        h = _h()
        for k in sorted(tiles):
            h.update(f"{k}\0{sha256_file(tiles[k])}\n".encode())
        env["inputs"]["terrain_cache"] = {"tiles": len(tiles), "sha256": h.hexdigest()}
    salts = sorted({sha256_file(p) for p in salts if Path(p).is_file()})
    if salts:                                            # v3.2 5e: the K/C tags' salt (only when a run has K/C)
        env["inputs"]["kc_salt"] = {"sha256": salts[0] if len(salts) == 1 else salts}
    return env


# ---- record / compare ---------------------------------------------------------------------------------------

def record_dev_out(dev_out):
    """Hashes of every run dev/regress.py made (one run.json per run under DEV_OUT/runs/)."""
    dev_out = Path(dev_out).resolve()
    runs, dates, audio, specs, data, cache, salts = {}, [], [], [], None, None, []
    for m in sorted((dev_out / "runs").glob("*/*/run.json")):
        man = json.loads(m.read_text())
        if man.get("status") in ("skipped", "refused"):    # v3.2 5e: refused (modes.day_check): nothing ran
            continue
        rd = m.parent
        runs[f"{man['clip']}/{man['mode']}"] = dict(
            run_hashes(man["name"], rd / "walk" / "us" / man["name"], rd / "rec" / man["name"],
                       rd / "walk" / f"{man['name']}.holdout.log", roots=(dev_out, rd)),
            status=man.get("status"))
        kc = kc_hashes(man["name"], rd / "walk" / "us" / man["name"], rd / "walk", roots=(dev_out, rd))
        if kc:                                          # v3.2 5e: K/C folders only; a mode A record is unchanged
            runs[f"{man['clip']}/{man['mode']}"]["kc"] = kc
            salts.append(rd / "walk" / ".kc_salt")
        dates.append(man["date"])
        audio.append(man["audio"])
        if man.get("spec"):
            specs.append(man["spec"])
        data, cache = data or man.get("data"), cache or man.get("cache")
    terrain = Path(cache or dev_out / "cache") / "terrain"
    return {"env": environment(data, dates, audio, specs, terrain, salts=salts), "runs": runs}


def compare(a, b):
    """Differences between two records, as lines; [] when every output is the same."""
    out = []
    ra, rb = a["runs"], b["runs"]
    for k in sorted(set(ra) | set(rb)):
        if k not in ra or k not in rb:
            out.append(f"{k}: only in {'B' if k not in ra else 'A'}")
            continue
        _compare_run(k, ra[k], rb[k], out)
        ka, kb = ra[k].get("kc") or {}, rb[k].get("kc") or {}   # v3.2 5e: the run's K/C folders
        for t in sorted(set(ka) | set(kb)):
            if t not in ka or t not in kb:
                out.append(f"{k} {t}: only in {'B' if t not in ka else 'A'}")
            else:
                _compare_run(f"{k} {t}", ka[t], kb[t], out)
    return out


def _compare_run(k, x, y, out):
    """compare()'s lines for one run's hashes (or one K/C folder's), appended to out."""
    if x.get("verdict") != y.get("verdict"):
        out.append(f"{k}: verdict {x.get('verdict')!r} -> {y.get('verdict')!r}")
    elif x.get("verdict_lines_sha256") != y.get("verdict_lines_sha256"):
        out.append(f"{k}: finalist lines differ")
    fx, fy = x["files"], y["files"]
    for f in sorted(set(fx) | set(fy)):
        if f not in fx or f not in fy:
            out.append(f"{k}: {f} only in {'B' if f not in fx else 'A'}")
        elif fx[f]["sha256"] != fy[f]["sha256"]:
            ax, ay = fx[f].get("arrays", {}), fy[f].get("arrays", {})
            arr = sorted(n for n in set(ax) | set(ay) if ax.get(n) != ay.get(n))
            out.append(f"{k}: {f} differs" + (f" (arrays {', '.join(arr)})" if arr else ""))


def env_diff(a, b):
    ea, eb = a.get("env", {}), b.get("env", {})
    out = []

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                walk(x.get(k), y.get(k), f"{path}.{k}" if path else k)
        elif x != y:
            out.append(f"{path}: {x!r} -> {y!r}")
    walk(ea, eb, "")
    return out



# ---- close: same outputs up to a tolerance (PR #16's compiled scorer) ----------------------------------------------

NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
COORD_ATOL = 1e-7     # deg (about 1 cm): latitudes and longitudes, absolutely (choice; the compiled scorer computes no
                      # coordinate, so a site on the same node is bit for bit the same)
TIME_ATOL = 1e-3      # s: times and offsets in seconds, absolutely (choice: an epoch near 1.8e9 s times a relative
                      # 1e-5 would allow hours)


def kind(name):
    """How a value named name (a JSON key or npz array name) is compared: "coord" (lat, lon, ..._lat, ..._lon),
    "time" (t, t_..., ..._t, ..._utc, ..._s, anything with "start"), else "value" (scores, totals, evidence:
    relative)."""
    n = (name or "").lower()
    if n in ("lat", "lon") or n.endswith(("_lat", "_lon")):
        return "coord"
    if n == "t" or n.startswith("t_") or n.endswith(("_t", "_utc", "_s")) or "start" in n:
        return "time"
    return "value"


def _close_num(x, y, rtol, atol, how="value"):
    if isinstance(x, bool) or isinstance(y, bool) or (isinstance(x, int) and isinstance(y, int)):
        return x == y                                  # counts, ranks, indices, flags: exact
    x, y = float(x), float(y)
    if x == y or (np.isnan(x) and np.isnan(y)):
        return True
    if not (np.isfinite(x) and np.isfinite(y)):
        return False
    tol = COORD_ATOL if how == "coord" else TIME_ATOL if how == "time" else atol + rtol * max(abs(x), abs(y))
    return bool(abs(x - y) <= tol)


def close_values(x, y, rtol, atol, path="", key=""):
    """Differences between two JSON values: same structure, list order and keys; strings and integers equal; floats
    by kind (kind(): coordinates within COORD_ATOL, times within TIME_ATOL, other values within atol + rtol *
    max(|x|, |y|)). Returns [path: what], [] when close."""
    if isinstance(x, dict) and isinstance(y, dict):
        if x.keys() != y.keys():
            return [f"{path}: keys {sorted(set(x) ^ set(y))} in one only"]
        return [d for k in sorted(x) for d in close_values(x[k], y[k], rtol, atol, f"{path}.{k}", str(k))]
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            return [f"{path}: length {len(x)} -> {len(y)}"]
        return [d for i, (a, b) in enumerate(zip(x, y)) for d in close_values(a, b, rtol, atol, f"{path}[{i}]", key)]
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return [] if _close_num(x, y, rtol, atol, kind(key)) else [f"{path}: {x!r} -> {y!r}"]
    return [] if x == y else [f"{path}: {x!r} -> {y!r}"]


def close_text(a, b, rtol=None, atol=None):
    """Two printed lines (VERDICT and finalist lines): the text equal and each printed number within one unit of
    its last printed place (a value that crosses a rounding edge moves one unit); whole numbers exactly. Printed
    lines carry coordinates and times, so no relative tolerance applies here (rtol, atol: unused)."""
    if NUM.sub("#", a) != NUM.sub("#", b):
        return False
    xa, xb = NUM.findall(a), NUM.findall(b)
    if len(xa) != len(xb):
        return False
    for u, v in zip(xa, xb):
        if "e" in (u + v).lower():
            if not _close_num(float(u), float(v), 1e-9, 0.0):
                return False
            continue
        dec = max(len(w.split(".")[1]) if "." in w else 0 for w in (u, v))
        if dec == 0:
            if u != v:
                return False
        elif abs(float(u) - float(v)) > 10.0 ** -dec * (1 + 1e-9):
            return False
    return True


def close_npz(pa, pb, rtol, atol):
    with np.load(pa, allow_pickle=False) as A, np.load(pb, allow_pickle=False) as B:
        if sorted(A.files) != sorted(B.files):
            return [f"arrays {sorted(set(A.files) ^ set(B.files))} in one only"]
        out = []
        for k in sorted(A.files):
            x, y = A[k], B[k]
            if x.dtype != y.dtype or x.shape != y.shape:
                out.append(f"{k}: {x.dtype}{x.shape} -> {y.dtype}{y.shape}")
            elif x.dtype.kind == "f":
                how = kind(k)
                r, t = (0.0, COORD_ATOL) if how == "coord" else (0.0, TIME_ATOL) if how == "time" else (rtol, atol)
                same_nan = np.array_equal(np.isnan(x), np.isnan(y))
                ok = np.isclose(x, y, rtol=r, atol=t, equal_nan=True) | (x == y)
                if not (same_nan and ok.all()):
                    out.append(f"{k}: {int((~ok).sum())} value(s) beyond the tolerance")
            elif not np.array_equal(x, y):
                out.append(f"{k}: differs (exact array)")
        return out


def run_files(work, rec, skip=()):
    """The files run_hashes hashes (diagnostics sidecars and skip names left out, as compare does): {key: path}."""
    files = {}
    if Path(work).is_dir():
        for p in _files(work, ("*.npz", "*.json")):
            if p.name not in skip and not any(p.match(x) for x in DIAG_FILES):
                files["work/" + p.relative_to(work).as_posix()] = p
    if rec is not None and Path(rec).is_dir():
        for p in rec_files(rec):
            files["rec/" + p.relative_to(rec).as_posix()] = p
    return files


def close_runs(wa, ra, la, wb, rb, lb, rtol, atol, roots=(), skip=()):
    """Differences between two runs (work folder, recording folder or None, verdict log each) up to the tolerance."""
    roots = tuple(str(r) for r in roots if r)
    fa, fb = run_files(wa, ra, skip), run_files(wb, rb, skip)
    out = [f"{f} only in {'B' if f not in fa else 'A'}" for f in sorted(set(fa) ^ set(fb))]
    for f in sorted(set(fa) & set(fb)):
        pa, pb = fa[f], fb[f]
        if pa.suffix == ".npz":
            out += [f"{f}: {d}" for d in close_npz(pa, pb, rtol, atol)]
        elif pa.suffix == ".json":
            ja = strip_paths(json.loads(pa.read_text(encoding="utf-8")), roots)
            jb = strip_paths(json.loads(pb.read_text(encoding="utf-8")), roots)
            d = close_values(ja, jb, rtol, atol)
            out += [f"{f}{x}" for x in d[:5]] + ([f"{f}: ... {len(d) - 5} more"] if len(d) > 5 else [])
        elif sha256_file(pa) != sha256_file(pb):
            out.append(f"{f}: bytes differ")
    va, vb = verdict_lines(la), verdict_lines(lb)
    if len(va) != len(vb) or not all(close_text(x, y) for x, y in zip(va, vb)):
        out.append("verdict or finalist lines differ beyond the tolerance")
    return out


def kc_folders(work):
    """A run's K/C folders keyed as kc_hashes keys them ("K-<tag>", "K-<tag>#2", ...: the tag is salted)."""
    work = Path(work)
    out, seen = {}, {}
    for d in sorted(p for p in work.iterdir() if p.is_dir() and KC_DIR.match(p.name)) if work.is_dir() else []:
        key = f"{d.name[0]}-<tag>"
        seen[key] = seen.get(key, 0) + 1
        out[key + (f"#{seen[key]}" if seen[key] > 1 else "")] = d
    return out


def close_dev_outs(a, b, rtol, atol):
    """close_runs over every run the two DEV_OUTs share (and the runs only one has): mode A's work folder, recording
    and step 5 lines, and each K/C folder (kt_score runs through the compiled scorer too; inputs.json skipped as
    record does, the VERDICT (K|C) line of its verdict log)."""
    def runs(d):
        d = Path(d).resolve()
        out = {}
        for m in sorted((d / "runs").glob("*/*/run.json")):
            man = json.loads(m.read_text())
            if man.get("status") not in ("skipped", "refused"):
                rd, n = m.parent, man["name"]
                out[f"{man['clip']}/{man['mode']}"] = (rd / "walk", n, rd / "rec" / n, (str(d), str(rd)))
        return out
    A, B = runs(a), runs(b)
    out = [f"{k}: only in {'B' if k not in A else 'A'}" for k in sorted(set(A) ^ set(B))]
    for k in sorted(set(A) & set(B)):
        (wa, n, ra, ta), (wb, _, rb, tb) = A[k], B[k]
        work_a, work_b = wa / "us" / n, wb / "us" / n
        out += [f"{k}: {d}" for d in close_runs(work_a, ra, wa / f"{n}.holdout.log", work_b, rb,
                                                wb / f"{n}.holdout.log", rtol, atol, ta + tb)]
        ka, kb = kc_folders(work_a), kc_folders(work_b)
        out += [f"{k} {x}: only in {'B' if x not in ka else 'A'}" for x in sorted(set(ka) ^ set(kb))]
        for x in sorted(set(ka) & set(kb)):
            da, db = ka[x], kb[x]
            out += [f"{k} {x}: {d}" for d in close_runs(
                da, None, wa / f"{n}.{da.name}.verdict.log", db, None, wb / f"{n}.{db.name}.verdict.log", rtol, atol,
                ta + tb + (da.name, db.name), skip=KC_SKIP)]
    return out, len(set(A) & set(B))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="hash every output of the runs under DEV_OUT (or of one run.sh run)")
    r.add_argument("dev_out", nargs="?", help="DEV_OUT of dev/regress.py")
    r.add_argument("--out", help="output file (default DEV_OUT/golden.json)")
    r.add_argument("--name", help="one run: its NAME")
    r.add_argument("--walk", help="one run: its WALK_DATA")
    r.add_argument("--rec", help="one run: its recordings/NAME folder")
    r.add_argument("--data", help="one run: flyloc's data folder (default FLYLOC_DATA, else WALK_DATA)")
    r.add_argument("--mode", help="one run: v3.2, hash its K/C folder WORK/TAG (e.g. C-0123456789ab) instead")
    c = sub.add_parser("compare", help="compare two records; exit 1 if any output differs")
    c.add_argument("a")
    c.add_argument("b")
    k = sub.add_parser("close", help="PR #16: two DEV_OUTs' outputs equal up to a relative tolerance (exit 1 if not)")
    k.add_argument("a", help="DEV_OUT A (e.g. STEP4_MODE=reference)")
    k.add_argument("b", help="DEV_OUT B (e.g. the compiled default)")
    k.add_argument("--rtol", type=float, default=1e-5, help="relative tolerance on scores, totals and other values "
                   "(default 1e-5, choice: PR #16 measured totals within 2e-6 of about 20, about 1e-7 relative; "
                   "coordinates and times are compared absolutely, COORD_ATOL and TIME_ATOL)")
    k.add_argument("--atol", type=float, default=1e-9, help="absolute tolerance added on those values (default 1e-9)")
    a = ap.parse_args(argv)
    if a.cmd == "close":
        diffs, n = close_dev_outs(a.a, a.b, a.rtol, a.atol)
        if diffs:
            print(f"{len(diffs)} difference(s) beyond rtol {a.rtol:g}, atol {a.atol:g}:")
            for ln in diffs:
                print("  " + ln)
            return 1
        print(f"close: {n} run(s), every output equal within rtol {a.rtol:g} (integers, strings and order exact)")
        return 0
    if a.cmd == "record":
        if a.name:
            if not (a.walk and a.rec and a.out):
                ap.error("one run needs --name, --walk, --rec and --out")
            walk = Path(a.walk).resolve()
            rec = Path(a.rec).resolve()
            cfg = json.loads((rec / "config.json").read_text())
            spec = Path(_git_top(rec) or REPO) / cfg["spec"] if cfg.get("spec") else None
            data = a.data or os.environ.get("FLYLOC_DATA") or str(walk)
            res = {"env": environment(data, [cfg["date"]], [], [spec] if spec else [],
                                      _terrain(walk, a.name), git_at=rec),
                   "runs": {a.name: run_hashes(a.name, walk / "us" / a.name / (a.mode or ""), rec,
                                               walk / (f"{a.name}.{a.mode}.holdout.log" if a.mode else
                                                       f"{a.name}.holdout.log"), roots=(walk,))}}
            out = Path(a.out)
        else:
            if not a.dev_out:
                ap.error("give DEV_OUT, or --name/--walk/--rec for one run")
            res = record_dev_out(a.dev_out)
            out = Path(a.out) if a.out else Path(a.dev_out) / "golden.json"
        out.write_text(json.dumps(res, indent=1, sort_keys=True))
        print(f"{len(res['runs'])} run(s) hashed -> {out}")
        return 0
    A, B = (json.loads(Path(p).read_text()) for p in (a.a, a.b))
    diffs = compare(A, B)
    envd = env_diff(A, B)
    if envd:
        print("environment differs (outputs may differ for that reason):")
        for ln in envd:
            print("  " + ln)
    if diffs:
        print(f"{len(diffs)} difference(s):")
        for ln in diffs:
            print("  " + ln)
        return 1
    print(f"identical: {len(A['runs'])} run(s), every output hashed the same")
    return 0


if __name__ == "__main__":
    sys.exit(main())
