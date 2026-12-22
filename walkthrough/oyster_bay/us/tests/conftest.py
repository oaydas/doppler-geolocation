"""Setup for the walkthrough's unit tests (no ADS-B day, no spectrogram, no network).

common.py reads its recording's config.json and makes WALK_DATA/us/<name>/ when it is imported, so a small fixture
recording (two search fly-overs and one hold-out, with traces) and a temporary WALK_DATA are set here, before any
test module imports it. Downloads are blocked (flyloc.net, which runs aria2c for every download, and
urllib.request.urlopen): a test that reaches for terrain tiles, the type table or the ADS-B archive fails instead of
downloading.
"""
import atexit
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

US = Path(__file__).resolve().parents[1]
REPO = US.parents[2]
_TMP = Path(tempfile.mkdtemp(prefix="us-tests-"))
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)

# fixture fly-overs: (name, heard closest s, speed m/s, f0 Hz, fit rms Hz)
FIXTURE = [("E1", 600.0, 60.0, 120.0, 0.3), ("E2", 1500.0, 70.0, 140.0, 0.4), ("H1", 1000.0, 50.0, 100.0, 0.2)]


def write_event(rec, name, t, v, f0, rms, half=60.0):
    """An afg event file and its trace CSV, in the shape pick_events.py writes them."""
    tt = np.arange(t - 80.0, t + 80.0, 0.5)
    ff = f0 * (1 - 0.1 * np.tanh((tt - t) / 10.0))
    with open(rec / f"{name}.csv", "w") as fh:
        fh.write("# afg trace\nt,f\n" + "".join(f"{a:.2f},{b:.4f}\n" for a, b in zip(tt, ff)))
    e = {"name": name, "trace_csv": f"{name}.csv", "half_span_s": half,
         "constraints": {"t_rec": t, "t_tol": 5.0, "v_min": v * 0.8, "v_max": v * 1.2, "k_min": 1.0, "k_max": 3.0,
                         "d_min": 200.0, "d_max": 3000.0, "f0": f0},
         "fit": {"t_cpa_rx": t, "v": v, "d": 1000.0, "f0": f0, "rms_hz": rms}}
    (rec / f"{name}.json").write_text(json.dumps(e, indent=1))


def write_recording(root, name="fixture", form="v3", date="2024-04-06"):
    """A recording folder. form 'v3': the picker's config (holdouts with fits, flyovers, searches, detections);
    'v2': events and hold-outs only; 'v2-times': hold-out times only (holdout_s, no fits). date: its UTC date (the
    v3.2 mode tests use 2024-01-01, their synthetic start's day)."""
    rec = Path(root) / name
    rec.mkdir(parents=True, exist_ok=True)
    for f in FIXTURE:
        write_event(rec, *f)
    cfg = {"name": name, "date": date, "rec_len": 2400.0, "spec": f"work/{name}.spec.npz",
           "events": ["E1.json", "E2.json"]}
    if form == "v2-times":
        cfg["holdout_s"] = [1000.0]
    else:
        cfg["holdouts"] = [{"t": 1000.0, "fit": "H1.json"}]
        cfg["holdout_s"] = [1000.0]
    if form == "v3":
        cfg["flyovers"] = [{"name": n, "fit": f"{n}.json", "t": t, "z": 10.0} for n, t, *_ in
                           sorted(FIXTURE, key=lambda f: f[1])]
        cfg["searches"] = [{"dir": "", "events": ["E1", "E2"]}]
        cfg["detections"] = [[560.0, 640.0], [1460.0, 1540.0], [980.0, 1020.0], [1800.0, 1810.0]]
    (rec / "config.json").write_text(json.dumps(cfg, indent=1))
    return rec


os.environ["RECORDING"] = str(write_recording(_TMP / "recordings"))
os.environ["WALK_DATA"] = str(_TMP / "walk")
os.environ["FLYLOC_DATA"] = str(_TMP / "flyloc")
for _k in ("ANSWER_KEY", "SPEC", "SCORE_STEADY", "DEV_TRUTH", "DEV_OUT", "REC_ROOT", "FROZEN", "KC_PASS_TEST"):
    os.environ.pop(_k, None)
for _k in [k for k in os.environ if k.startswith(("QUIET_", "HEARD_")) or k == "EVENT_EXEMPT_S"]:
    os.environ.pop(_k)                       # the quiet check's experiment overrides: tests run on the defaults
sys.path[:0] = [str(US), str(US / "dev")]


def _no_network(*args, **kwargs):
    raise RuntimeError("unit tests must not use the network (terrain tiles, type table, ADS-B archive)")


urllib.request.urlopen = _no_network
sys.path.insert(0, str(REPO / "flyover-locate"))
from flyloc import net as _net

REAL_NET = {_f: getattr(_net, _f) for _f in ("download", "download_many", "read", "exists")}   # for tests of net
for _f in REAL_NET:
    setattr(_net, _f, _no_network)
