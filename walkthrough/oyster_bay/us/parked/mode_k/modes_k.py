"""PARKED (v3.3 PR-A, PARKED_MODE_K.md): mode K's base config, moved verbatim out of modes.py. Nothing runs it.

Until v3.3, when the picker stopped short of two fly-overs and a start within K_MAX_TOL (15 s) was given, run.sh ran
`modes.py kbase` (write_k_base) and common.py read this base config (k_base) in place of the missing config.json.
modes.select_run now refuses mode K, so k_base below cannot get a K run; reviving K means restoring the fallback in
modes.plan/select_run, the `kbase` command in modes.main, common.py's k_base branch and run.sh's K branch
(parked/mode_k/run_k.sh.txt).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the walkthrough's modules (us/)

from modes import InputsError, kc_salt, load, select_run, work_dir
from settings import KC_VERSION

K_BASE = "k_base.json"                   # in the K folder: mode K's stand-in for a config.json the picker never wrote


def k_base(rec, data, environ=None):
    """v3.2 mode K (PR-5b), when the recording has no config.json (the picker stopped: fewer than two usable
    fly-overs; PLAN_v3.2 §1.2: "the picker's 'needs two' stop doesn't apply in K"): the base config `modes.py kbase`
    wrote into the K run's folder (name, date, rec_len, spec, detections; no events or hold-outs: kt_seed.py reads the
    fits from the picker's candidates.json). Only mode K reaches it (common.py, with INPUTS set): without INPUTS_MODE
    it is the K fallback (v3.2.1: no config.json means the picker stopped); mode C searches pairs, which need the
    picker's config. SystemExit when there is none."""
    env = os.environ if environ is None else environ
    try:
        run = select_run(load(env["INPUTS"]), env.get("INPUTS_MODE", "").strip() or "K", salt=kc_salt(data))
    except (InputsError, OSError) as e:
        raise SystemExit(f"INPUTS: {e}") from None
    if run["mode"] != "K":
        raise SystemExit(f"{Path(rec) / 'config.json'} is missing: mode {run['mode']} searches pairs of the picker's "
                         f"fly-overs and needs it (only mode K runs without it)")
    p = work_dir(data, Path(rec).name, run["tag"]) / K_BASE
    if not p.exists():
        raise SystemExit(f"{Path(rec) / 'config.json'} is missing and there is no mode K base {p}: run modes.py "
                         f"kbase (run.sh does)")
    return json.loads(p.read_text())


def write_k_base(path, name, date, spec, boxes=None, repo=None):
    """The mode K base (k_base's file): the recording's name and date, rec_len from the spectrogram's duration and the
    detection boxes as the picker writes them into config.json (rounded to 0.1 s), spec relative to the repository
    as the picker writes it. events and holdouts are empty: the picker kept fewer than two fly-overs."""
    import numpy as np
    spec = Path(spec)
    with np.load(spec) as z:
        dur = float(z["duration"])
    dets = []
    if boxes is not None and Path(boxes).exists():
        dets = [[round(b["core_t0"], 1), round(b["core_t1"], 1)] for b in json.loads(Path(boxes).read_text())]
    try:
        rel = os.path.relpath(spec, repo) if repo else str(spec)
    except ValueError:                               # another drive (Windows)
        rel = str(spec)
    base = {"name": name, "date": date, "rec_len": round(dur, 1), "spec": rel, "events": [], "holdouts": [],
            "holdout_s": [], "detections": dets,
            "note": "mode K base (v3.2 PR-5b, modes.py kbase): the picker wrote no config.json (fewer than two usable "
                    "fly-overs); kt_seed.py reads the fits from its candidates.json"}
    folder = Path(path).parent
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "VERSION").exists():            # as common.check_version stamps a new folder: the K run's own
        (folder / "VERSION").write_text(f"{KC_VERSION} (modes.py kbase)\n")   # version, before its first output
    Path(path).write_text(json.dumps(base, indent=1) + "\n")
    return base
