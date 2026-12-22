"""v3.2 PR-5d on an afg simulate recording (us/dev/sim_e2e.py's scenario: afg simulate --seed 7, two passes, picked by
pick_events.py into a temporary REC_ROOT; its work files REPO/work/<name>.* are removed afterwards). About a minute:
  - the plain re-trace (afg trace --plain-corridor) recovers asymptote points the steady view removed;
  - a pass split in two boxes across closest approach is merged by K's physical check, and its fit is the pass's;
  - kt_measure.py (mode K) leaves every file the picker wrote unchanged, and afg trace without the new option still
    gives the picker's trace byte for byte."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import kt_measure
import numpy as np
import pick_events
import pytest
from conftest import REPO, US

import kt_fits

CLI = REPO / "audio-flyover-geolocation/skills/en/audio-flyover-geolocation/scripts/afg_cli.py"
STRIP = ("START_UTC", "CLOCK_TOL", "SPEC", "RECORDING", "INPUTS", "INPUTS_MODE", "KC_DECOY", "REC_ROOT", "ANSWER_KEY")


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ktm_sim")
    name = f"_ktm_sim_s7_{os.getpid()}"
    env = {k: v for k, v in os.environ.items() if k not in STRIP}
    try:
        subprocess.run([sys.executable, str(CLI), "simulate", "--out", str(tmp / "sim"), "--seed", "7"], check=True,
                       capture_output=True)
        truth = json.loads((tmp / "sim" / "truth.json").read_text())
        r = subprocess.run([sys.executable, "-u", str(US / "pick_events.py"), str(tmp / "sim" / "recording.wav"),
                            "--name", name, "--date", truth["rec_start_utc"][:10]], cwd=US,
                           env={**env, "REC_ROOT": str(tmp / "rec")}, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        boxes = json.loads((REPO / "work" / f"{name}.boxes.json").read_text())
        yield {"tmp": tmp, "name": name, "truth": truth, "rec": tmp / "rec" / name, "env": env, "boxes": boxes,
               "spec": REPO / "work" / f"{name}.spec.npz"}
    finally:
        for p in (REPO / "work").glob(f"{name}.*"):
            p.unlink()


def pass_of(truth, t):
    """The simulated pass heard closest nearest t: (t_cpa, v, d)."""
    e = min(truth["events"], key=lambda e: abs(e["t_cpa_rec_s"] - t))
    return e["t_cpa_rec_s"], e["speed_ms"], e["d_cpa_m"]


def far_points(csv, true, u_min=2.0):
    t = np.loadtxt(csv, delimiter=",", skiprows=2, usecols=0, ndmin=1)
    tc, v, d = true
    return int((np.abs(v * (t - tc) / d) > u_min).sum()), int(t.size)


def test_the_plain_retrace_recovers_asymptote_points(sim, tmp_path):
    """Each simulated pass's box, traced by the picker (steady view) and by kt_measure (pass 2 on the plain
    spectrogram): the plain re-trace keeps more points on the flat approach and departure (|u| > 2)."""
    falling = kt_measure.falling_boxes(sim["boxes"])
    assert len(falling) == 2
    for b in falling:
        row = kt_measure.measure_box(b, tmp_path, sim["name"], sim["spec"])
        assert row["status"] == "measured", row
        true = pass_of(sim["truth"], row["fit"]["t_cpa_rx"])
        far_p, n_p = far_points(row["trace_csv"], true)
        far_s, n_s = far_points(REPO / "work" / f"{sim['name']}.{b['tag']}.csv", true)
        assert far_p > far_s and n_p > n_s, (b["tag"], far_p, far_s, n_p, n_s)
        assert abs(row["fit"]["t_cpa_rx"] - true[0]) < 3.0 and abs(row["fit"]["v"] / true[1] - 1) < 0.1


def _split(sim, gap=12.0):
    """The box of the first simulated pass cut in two across its closest approach, each part's frequency range
    from the picker's own trace of that part (detect's padding, max(4 Hz, 6 %)), plus the other pass's box."""
    falling = kt_measure.falling_boxes(sim["boxes"])
    tc = sim["truth"]["events"][0]["t_cpa_rec_s"]
    b = next(x for x in falling if x["t0"] < tc < x["t1"])
    t, f = np.loadtxt(REPO / "work" / f"{sim['name']}.{b['tag']}.csv", delimiter=",", skiprows=2, usecols=(0, 1)).T

    def rng(sel):
        lo, hi = np.percentile(f[sel], 2), np.percentile(f[sel], 98)
        pad = max(4.0, 0.06 * hi)
        return lo - pad, hi + pad

    lo, hi = rng(t < tc - gap / 2)
    a = dict(b, t1=tc - gap / 2 + 3, core_t1=tc - gap / 2, fmin=lo, fmax=hi)
    lo, hi = rng(t > tc + gap / 2)
    c = dict(b, t0=tc + gap / 2 - 3, core_t0=tc + gap / 2, fmin=lo, fmax=hi, score_z=b["score_z"] - 1)
    other = next(x for x in sim["boxes"] if not x["t0"] < tc < x["t1"])
    return kt_measure.falling_boxes([a, c, other])


def test_a_pass_split_in_two_boxes_is_merged(sim, tmp_path):
    fall = _split(sim)
    halves = [b["tag"] for b in fall if b["t1"] < 1000]
    rows, joins, merges = kt_measure.measure(fall, tmp_path, sim["name"], sim["spec"],
                                             spec_obj=pick_events._load_cached(sim["spec"]))
    tag = "+".join(sorted(halves, key=lambda g: next(b["t0"] for b in fall if b["tag"] == g)))
    by = {r["tag"]: r for r in rows}
    assert merges == [{"tag": tag, "parts": tag.split("+"), "used": True, "why": []}]
    assert by[tag]["status"] == "merged" and not by[tag]["admit"] and not by[tag]["seed_why"]
    assert all(by[h]["status"] == "replaced" and by[h]["replaced_by"] == tag for h in halves)
    assert any(by[h]["admit"] for h in halves)                     # a half alone is no usable fly-over
    j = next(j for j in joins if j["piece"] in halves and j["joined"])
    assert abs(j["u_end"]) <= 1 and abs(j["u_start"]) <= 1 and j["gap_s"] > 5
    assert not [j for j in joins if j["joined"] and j["piece"] not in halves]   # the other pass stays apart
    tc, v, d = pass_of(sim["truth"], by[tag]["fit"]["t_cpa_rx"])
    f = by[tag]["fit"]
    assert abs(f["t_cpa_rx"] - tc) < 2.0 and abs(f["v"] / v - 1) < 0.1 and abs(f["d"] / d - 1) < 0.15
    fits, dropped = kt_fits.load_fits({"events": []}, tmp_path, tmp_path / "nowork", sim["name"],
                                      measured={"rows": rows})          # what kt_seed then reads
    assert sorted(x["tag"] for x in fits) == sorted([tag] + [b["tag"] for b in fall if b["tag"] not in halves])
    assert {x["tag"] for x in dropped} == set(halves)


def _hashes(paths):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths) if p.is_file()}


def test_kt_measure_leaves_the_pickers_output_unchanged(sim, tmp_path):
    name, rec = sim["name"], sim["rec"]
    picker = lambda: _hashes(list(rec.rglob("*")) + list((REPO / "work").glob(f"{name}.*")))
    before = picker()
    walk = tmp_path / "walk"
    inp = tmp_path / "inputs.json"
    inp.write_text(json.dumps({"start_utc": sim["truth"]["rec_start_unix"] + 2.0, "tol_s": 3.0}))
    r = subprocess.run([sys.executable, "kt_measure.py"], cwd=US, capture_output=True, text=True,
                       env={**sim["env"], "RECORDING": str(rec), "WALK_DATA": str(walk), "INPUTS": str(inp),
                            "INPUTS_MODE": "K"})                   # v3.2.1: with a config.json, K only when asked
    assert r.returncode == 0, r.stdout + r.stderr
    assert picker() == before                                       # config, E/H files, traces, boxes, candidates
    (doc_p,) = (walk / "us" / name).glob("K-*/measure/measure_k.json")
    doc = json.loads(doc_p.read_text())
    assert [x["tag"] for x in doc["rows"]] == ["c1", "c2"] and all(x["status"] == "measured" for x in doc["rows"])
    cfg = json.loads((rec / "config.json").read_text())
    kept = {f["name"] for f in cfg["flyovers"]}
    assert {n for x in doc["rows"] for n in x["picker_kept"]} == kept
    assert all(x["picker_status"] == "kept" for x in doc["rows"])
    assert sorted(p.name for p in doc_p.parent.glob("*.csv")) == [f"{name}.c1.csv", f"{name}.c2.csv"]
    for x in doc["rows"]:                                           # K's traces are its own (plain re-trace)
        assert x["points"] > pick_events_points(REPO / "work" / f"{name}.{x['tag']}.csv")
    fits, _ = kt_fits.load_fits(cfg, rec, REPO / "work", name, measured=doc)
    assert sorted(f["name"] for f in fits) == sorted(kept) and all(f["measured"] for f in fits)
    assert "mode K" in subprocess.run([sys.executable, "kt_measure.py"], cwd=US, capture_output=True, text=True,
                                      env={**sim["env"], "RECORDING": str(rec), "WALK_DATA": str(walk)}).stderr


def pick_events_points(csv):
    with open(csv) as fh:
        return sum(1 for ln in fh if ln[:1] not in "#t" and ln.strip())


def test_afg_trace_without_the_option_is_the_pickers_trace(sim, tmp_path):
    """The afg edit is opt-in: afg trace --steady 20 on the picker's box writes the picker's trace byte for byte."""
    b = kt_measure.falling_boxes(sim["boxes"])[0]
    out = tmp_path / "again.csv"
    pick_events.afg("trace", sim["spec"], "--steady", 20, "--out", out, "--t0", b["t0"], "--t1", b["t1"], "--fmin",
                    b["fmin"], "--fmax", b["fmax"])
    mine = out.read_text().splitlines()[1:]                        # the first line names the spectrogram's path
    theirs = (REPO / "work" / f"{sim['name']}.{b['tag']}.csv").read_text().splitlines()[1:]
    assert mine == theirs
    shutil.rmtree(tmp_path, ignore_errors=True)
