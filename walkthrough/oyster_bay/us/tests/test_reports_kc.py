"""v3.2 PR-5e: the K/C section of the trace report and the slide deck (trace_report.py, slides.py --kc).

A synthetic world (nothing real: made-up planes "syn001"/"SYN0", kt_world's made-up site and day 2024-01-01):
a mode-A run's files (config, fits, a spectrogram, step 2-5 outputs, a track file) and a K and a C run's folders, whose
evidence and verdict files are made by kt_evidence's and kt_verdict's own functions, so the "by hand" arithmetic is
checked against values the pipeline's code computed. The reports run in a fresh interpreter (common.py reads its
recording at import) with the network blocked (MathJax falls back to its web address; map tiles are drawn blank).

Checked:
  - without --kc the trace report and the deck are byte-identical to the code before this change (the commit before
    the one that added --kc, from git; skipped without that history);
  - with --kc each is mode A's content, unchanged, followed by the K/C section; the by-hand slide reproduces the
    saved p_luck; the given start never appears; v3.2.1: no decoy step, figure or slide;
  - a K run that stopped partway (files missing), a C run, mode A stopped at the picker (K only, INPUTS set) and
    mode A not run (v3.2.1, no WITH_A: no holdout.json) still build.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import kt_evidence as ke
import kt_verdict as kv
import kt_world
import numpy as np
import pytest
from conftest import US

import by_hand
import trace_report as tr

import settings

REPO = US.parents[2]
REC0 = kt_world.REC0                              # 2024-01-01T12:00:00, the synthetic start
C = 343.0
GIVEN_ISO = "2024-01-01T12:00:00"

DRIVER = r'''
import importlib, os, sys, types, urllib.request
import numpy as np
us, which, old = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, us)
def _offline(*a, **k):
    raise OSError("offline test")
urllib.request.urlopen = _offline
import common  # noqa: F401
from flyloc import net
for _f in ("download", "download_many", "read"):
    setattr(net, _f, _offline)                    # every download goes through aria2c (flyloc.net): offline too
net.exists = lambda *a, **k: False
if old:
    for name in ("by_hand", "trace_report", "slides"):
        if name == "slides" and which != "slides":
            continue
        path = os.path.join(us, name + ".py")
        mod = types.ModuleType(name)
        mod.__file__ = path
        sys.modules[name] = mod
        exec(compile(open(os.path.join(old, name + ".py")).read(), path, "exec"), mod.__dict__)
    m = sys.modules[which]
else:
    m = importlib.import_module(which)
if which == "slides":
    m.tile = lambda style, z, x, y: np.full((256, 256, 3), 0.9)
    m.prefetch_tiles = lambda *a, **k: None
sys.argv = [m.__file__] + sys.argv[4:]
m.main()
'''


# ---------------------------------------------------------------- the synthetic world

def _flights(path, planes):
    """An afg tracks.npz (Flights) for [(hex, reg, (t, lat, lon, h, gs, trk)), ...]."""
    cols = {k: [] for k in ("fid", "t", "lat", "lon", "h", "gs", "trk", "vr")}
    for fid, (_, _, (t, la, lo, hh, gs, trk)) in enumerate(planes):
        for k, v in zip(("t", "lat", "lon", "h", "gs", "trk"), (t, la, lo, hh, gs, trk)):
            cols[k].append(np.asarray(v, float))
        cols["fid"].append(np.full(len(t), fid, np.int32))
        cols["vr"].append(np.zeros(len(t)))
    z = {k: np.concatenate(v) for k, v in cols.items()}
    np.savez(path, **z, f_hex=np.array([p[0] for p in planes]), f_type=np.array(["C172"] * len(planes)),
             f_reg=np.array([p[1] for p in planes]), f_cls=np.array(["prop"] * len(planes)),
             f_desc=np.array([""] * len(planes)), meta=json.dumps({"synthetic": True}))


def _event(rec, name, t, v, d, f0, rms):
    """An event file in the picker's shape, with the fit fields the reports read."""
    tt = np.arange(t - 80.0, t + 80.0, 0.5)
    tau = tt - t
    r = np.sqrt(d ** 2 + (v * tau) ** 2)
    ff = f0 / (1 + v ** 2 * tau / r / C)
    (rec / f"{name}.csv").write_text("# afg trace\nt,f\n" + "".join(f"{a:.2f},{b:.4f}\n" for a, b in zip(tt, ff)))
    e = {"name": name, "trace_csv": f"{name}.csv", "half_span_s": 60.0,
         "constraints": {"t_rec": t, "t_tol": 4.0, "v_min": v * 0.76, "v_max": v * 1.24, "k_min": v * v / d * 0.88,
                         "k_max": v * v / d * 1.12, "d_min": 150.0, "d_max": 10000.0, "f0": f0},
         "fit": {"t_cpa_rx": t, "v": v, "d": d, "f0": f0, "rms_hz": rms, "f_hi_asym": f0 * C / (C - v),
                 "f_lo_asym": f0 * C / (C + v), "cpa_slope_hz_s": -f0 / C * v * v / d, "n_eff": 30.0}}
    (rec / f"{name}.json").write_text(json.dumps(e, indent=1))
    return e


def _spec(path, rng):
    t = np.arange(0.0, 2400.0, 1.0)
    f = np.arange(18.0, 600.0, 1.0)
    W = rng.normal(0, 1.5, (f.size, t.size)).astype(np.float32)
    np.savez(path, t=t, f=f, W=W, Pdb=W - 60.0, duration=np.float64(2400.0), fs=np.int64(8000),
             win_s=np.float64(1.0), hop_s=np.float64(1.0))


def _candidate(k, lat, lon, total, t1, t2, fid1=0, fid2=1):
    return {"lat": lat, "lon": lon, "elev": 0.0, "fid1": fid1, "fid2": fid2, "t1_cpa": t1, "t2_cpa": t2,
            "hex1": "syn001", "hex2": "syn002", "flight1": f"syn001/C172/SYN{k}#{fid1}",
            "flight2": f"syn002/C172/SYN{k + 1}#{fid2}", "rec_start_utc": REC0, "scales": [1.0, 1.0], "delta": 0.0,
            "events": [5.0, 4.0], "total": total, "coarse": total - 1.0,
            "trace_check": {"events": [{"rms_hz": 0.4, "ref_hz": 0.3, "ok": True},
                                       {"rms_hz": 0.5, "ref_hz": 0.4, "ok": True}]},
            "holdout_confirmed": 1 if k == 0 else 0, "holdout_evidence": 3.9 if k == 0 else 0.0}


def _evidence(groups, window="given"):
    """evidence_k.json from kt_evidence's own functions: answer 0 is two seed groups' finalists on one site (two
    sub-answers), answer 1 a lone finalist elsewhere that confirms nothing."""
    hyps = [{"lat": 40.0, "lon": -100.0, "rec_start_utc": REC0 + 0.4, "total": 9.0, "group": 0},
            {"lat": 40.001, "lon": -100.0, "rec_start_utc": REC0 + 0.6, "total": 8.0, "group": 1},
            {"lat": 41.0, "lon": -101.0, "rec_start_utc": REC0 - 1.0, "total": 7.0, "group": 0}]
    held = [[1, 2], [0, 2], [1, 2]]
    lucky_sets = [{1: {1}, 2: {3, 4}}, {0: {2}, 2: {5}}, {1: {5, 6, 7}}]
    n_sh = [52, 52, 50]
    q_used, q_own, q_pool = ke.luck_q([{g: len(x) for g, x in d.items()} for d in lucky_sets], n_sh, held)
    det_conf = {(0, 1), (0, 2), (1, 0)}
    heard_h = [[{"row": 5, "piece": 0, "t": 2000.0, "q": 1 / 41, "conf": True, "verdict": "heard", "z": 4.0,
                 "r": 1500.0}], [], []]
    times = {0: [600.0], 1: [1000.0], 2: [1500.0]}
    keys = [0, 1, 0]
    totals = [r["total"] for r in hyps]
    fins = []
    for i, r in enumerate(hyps):
        det = {g: (q_used[(i, g)], (i, g) in det_conf) for g in held[i]}
        e, p, _, _ = ke.score_items(ke.combine(det, heard_h[i], times))
        fins.append({"index": i, "lat": r["lat"], "lon": r["lon"], "rec_start_utc": r["rec_start_utc"],
                     "window": window, "seed": groups[r["group"]][0], "key": keys[i], "held": held[i],
                     "confirmed": sorted(g for g in held[i] if (i, g) in det_conf),
                     "q_own": {g: q_own[(i, g)] for g in held[i]}, "q": {g: q_used[(i, g)] for g in held[i]},
                     "heard": heard_h[i], "unheard": [], "evidence": e, "p_luck": p, "in_region": True})
    answers = []
    for a, mem in enumerate([[0, 1], [2]]):
        subs = ke.answer_subs(mem, keys, held, lucky_sets, n_sh, q_pool, det_conf, heard_h, times, totals)
        b, p = ke.answer_p(subs)
        sb = subs[b]
        answers.append({"answer": a, "members": mem, "rep": sb["rep"], "lat": hyps[sb["rep"]]["lat"],
                        "lon": hyps[sb["rep"]]["lon"], "rec_start_utc": hyps[sb["rep"]]["rec_start_utc"],
                        "window": window, "in_region": True, "items": sb["items"], "evidence": sb["evidence"],
                        "p_luck": p, "p_luck_best_sub": sb["p_luck"], "best_sub": b, "subs": subs,
                        "diameter_m": 111.0 if a == 0 else 0.0,
                        "confirmed_groups": sorted(x["group"] for x in sb["items"] if x["conf"] and x["group"]
                                                   is not None),
                        "heard_confirmed": sum(x["conf"] for x in sb["items"] if x["kind"] == "heard"),
                        "unheard": []})
    ev = {"run": None, "pipeline_version": "v3.2", "groups": groups, "group_shifts": n_sh,
          "q_pool": dict(q_pool), "finalists": fins, "answers": answers, "region": None}
    ev.update(ke.verdict_of(answers))
    ev["audio_margin"] = {"by_search": {}, "top": 0.12, "best": 0.12}
    offs = np.arange(-63.0, 64.0)
    score = np.where(np.abs(offs) <= 2, ev["best_evidence"], 1.0)
    ev["scan"] = {"offsets": offs.tolist(), "score": score.tolist(), "best_offset": 0.0,
                  "best_in": float(ev["best_evidence"]), "best_out": 1.0, "out_minus_in": 1.0 - ev["best_evidence"],
                  "flagged": False, "tau": 3.0, "inside": 7.0, "pad": 60.0, "groups": 3, "heard_passes": 1}
    return json.loads(json.dumps(ev, default=float))        # as written: int keys become strings


def _kc_folder(folder, mode, hold_a, windows):
    """A finished K (or C) run's folder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "VERSION").write_text("v3.2.1\n")
    inp = {"start_utc": REC0, "tol_s": 3.0 if mode == "K" else 60.0,
           "alternatives": [{"offset_s": -3600.0, "why": "DST"}], "region": None, "source": "synthetic test"}
    (folder / "inputs.json").write_text(json.dumps(inp, indent=1, sort_keys=True) + "\n")
    run = {"mode": mode, "pipeline_version": "v3.2.1", "windows": windows}
    groups = [["E1"], ["H1"], ["E2"]]
    if mode == "K":
        fit = lambda t, v, d: {"t_cpa_rx": t, "v": v, "d": d, "rms_hz": 0.4, "f0": 120.0, "n_eff": 30.0}
        (folder / "measure").mkdir(exist_ok=True)
        (folder / "measure" / "measure_k.json").write_text(json.dumps({
            "rows": [{"tag": "c1", "parts": ["c1"], "status": "measured", "fit": fit(600.0, 60.0, 1000.0),
                      "points": 160, "picker_status": "kept"},
                     {"tag": "c2", "parts": ["c2"], "status": "replaced", "replaced_by": "c2+c3",
                      "fit": fit(995.0, 50.0, 900.0), "points": 70},
                     {"tag": "c3", "parts": ["c3"], "status": "replaced", "replaced_by": "c2+c3",
                      "fit": fit(1004.0, 50.0, 900.0), "points": 60},
                     {"tag": "c2+c3", "parts": ["c2", "c3"], "status": "merged", "fit": fit(1000.0, 50.0, 900.0),
                      "points": 130},
                     {"tag": "c4", "parts": ["c4"], "status": "failed", "error": "afg trace failed"}],
            "joins": [{"after": "c2", "piece": "c3", "joined": True, "why": [], "gap_s": 2.0, "rise_hz": 0.5,
                       "rise_tol_hz": 3.0, "jump_hz": 1.0, "jump_max_hz": 6.0, "u_end": -0.1, "u_start": 0.05,
                       "fall": 0.25, "fall_max": 0.4}],
            "merges": [{"tag": "c2+c3", "parts": ["c2", "c3"], "used": True, "why": []}]}, indent=1))
        fits = [{"name": "E1", "source": "kept", "fit": fit(600.0, 60.0, 1000.0), "seed": True, "seed_why": [],
                 "group": 0},
                {"name": "H1", "source": "admitted", "fit": fit(1000.0, 50.0, 900.0), "seed": True, "seed_why": [],
                 "group": 1},
                {"name": "E2", "source": "kept", "fit": fit(1500.0, 70.0, 1100.0), "seed": False,
                 "seed_why": ["v above 150 m/s"], "group": 2}]
        seeds = [{"seed": s, "group": g, "window": w["label"], "pieces": 900, "planes": 600, "patches": 1200,
                  "spots": 48000, "spots_outside_region": 0, "half_along_m": [300.0, 500.0], "t_tol_s": 4.0}
                 for s, g in (("E1", 0), ("H1", 1)) for w in windows]
        (folder / "seeds_k.json").write_text(json.dumps({"run": run, "region": None, "base": "config.json",
                                                         "fits": fits, "dropped": [{"tag": "c4", "why": ["no fit"]}],
                                                         "groups": groups, "seeds": seeds, "spots": 192000}))
        fin = [{"lat": 40.0, "lon": -100.0, "total": 9.0, "flight": "syn001/C172/SYN0#0", "seed": "E1",
                "window": "given", "clock_offset_s": 0.4, "scales": [1.002], "in_region": True,
                "rec_start_utc": REC0 + 0.4, "seed_index": 0},
               {"lat": 41.0, "lon": -101.0, "total": 7.0, "flight": "syn003/C172/SYN2#2", "seed": "E1",
                "window": "given", "clock_offset_s": -1.0, "scales": [0.99], "in_region": True,
                "rec_start_utc": REC0 - 1.0, "seed_index": 0}]
        st = [{"seed": "E1", "group": 0, "spots": 96000, "coarse_scored": 90000, "fine_planes": 50, "hypotheses": 400,
               "finalists": 2, "not_trace_consistent": 30, "windows": []},
              {"seed": "E2", "group": 2, "seed_refused": ["v above 150 m/s"], "spots": 0, "finalists": 0}]
        (folder / "ranked_k.json").write_text(json.dumps({"run": run, "seeds": st, "finalists": fin}))
    else:
        h = dict(hold_a, verdict="ambiguous: the evidence could be luck (unchecked)")
        (folder / "holdout.json").write_text(json.dumps(h))
    ev = _evidence(groups)
    ev["run"] = run
    (folder / "evidence_k.json").write_text(json.dumps(ev, indent=1))
    res = kv.decide(mode, ev, hold_a, 3.0)
    res["run"] = run
    (folder / "result_k.json").write_text(json.dumps(res, indent=1, default=float))
    return ev, res


def build(root, name):
    """The whole world under root (WALK_DATA root/walk, the recording root/rec/<name>). The picker's boxes file is in
    the repository's work/ folder (where the reports read it): removed by the fixture."""
    rng = np.random.default_rng(3)
    walk, rec = root / "walk", root / "rec" / name
    rec.mkdir(parents=True)
    w = walk / "us" / name
    w.mkdir(parents=True)
    (w / "VERSION").write_text(settings.PIPELINE_VERSION + "\n")
    (walk / "vendor").mkdir()
    _spec(root / "spec.npz", rng)
    evs = [_event(rec, "E1", 600.0, 60.0, 1000.0, 120.0, 0.4), _event(rec, "E2", 1500.0, 70.0, 1100.0, 140.0, 0.5),
           _event(rec, "H1", 1000.0, 50.0, 900.0, 100.0, 0.3)]
    cfg = {"name": name, "date": "2024-01-01", "rec_len": 2400.0, "spec": str(root / "spec.npz"),
           "events": ["E1.json", "E2.json"], "holdouts": [{"t": 1000.0, "fit": "H1.json"}], "holdout_s": [1000.0],
           "detections": [[560.0, 640.0], [1460.0, 1540.0], [980.0, 1020.0]]}
    (rec / "config.json").write_text(json.dumps(cfg, indent=1))
    (REPO / "work").mkdir(exist_ok=True)
    (REPO / "work" / f"{name}.boxes.json").write_text(json.dumps(
        [{"core_t0": e["fit"]["t_cpa_rx"] - 40, "core_t1": e["fit"]["t_cpa_rx"] + 40, "fmin": 80.0, "fmax": 180.0}
         for e in evs]))
    a = kt_world.straight(600.0, 60.0, 90.0, 900.0, 400.0)
    b = kt_world.straight(1500.0, 70.0, 200.0, -1000.0, 500.0, t_span=700.0)
    _flights(w / "tracks_pairs.npz", [("syn001", "SYN0", a), ("syn002", "SYN1", b)])
    t1 = float(REC0 + 600.0 - np.hypot(900.0, 430.0) / C)
    t2 = float(REC0 + 1500.0 - np.hypot(1000.0, 530.0) / C)
    cands = [_candidate(0, 40.0, -100.0, 9.0, t1, t2), _candidate(2, 40.2, -100.3, 8.0, t1, t2)]
    hold_a = {"verdict": "located", "finalists": [0], "candidates": cands, "margin": 0.11,
              "luck": {"per_holdout": [0.05], "shifts": 20}}
    (w / "holdout.json").write_text(json.dumps(hold_a, indent=1))
    lat = 40.0 + rng.normal(0, 2, 50)
    lon = -100.0 + rng.normal(0, 4, 50)
    np.savez(w / "pairs.npz", lat=lat, lon=lon, strip=(np.arange(50) % 5 == 0).astype(float))
    np.savez(w / "pairs_quiet.npz", lat=lat[:30], lon=lon[:30])
    np.savez(w / "coarse.npz", pair_score=rng.normal(3, 1, 30), order=np.arange(30))
    for step in ("pick", "pairs", "quiet", "score", "holdout"):
        (walk / f"{name}.{step}.log").write_text("VERDICT: located\n" if step == "holdout" else "")
    wins = [{"label": "given", "offset_s": 0.0, "tol_s": 3.0, "searched": True},
            {"label": "-3600 s (DST)", "offset_s": -3600.0, "tol_s": 3.0, "searched": True}]
    k_ev, k_res = _kc_folder(w / "K-0123456789ab", "K", hold_a, wins)
    _kc_folder(w / "C-0123456789ab", "C", hold_a, [dict(x, tol_s=60.0) for x in wins])
    return {"walk": walk, "rec": rec, "work": w, "k": w / "K-0123456789ab", "c": w / "C-0123456789ab",
            "k_ev": k_ev, "k_res": k_res, "boxes": REPO / "work" / f"{name}.boxes.json"}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("kcrep")
    name = f"_kc_report_test_{os.getpid()}"
    made_work = not (REPO / "work").exists()
    w = build(root, name)
    w["root"], w["name"] = root, name
    (root / "driver.py").write_text(DRIVER)
    yield w
    w["boxes"].unlink(missing_ok=True)
    if made_work and not any((REPO / "work").iterdir()):
        (REPO / "work").rmdir()


def report(w, which, out, extra=(), old=None, env_extra=None):
    """Run trace_report.py or slides.py (which: "trace_report" or "slides") on the world in a fresh interpreter;
    old: a folder with the pre-change by_hand.py, trace_report.py, slides.py. Returns out/index.html's text."""
    env = {k: v for k, v in os.environ.items() if k not in ("INPUTS", "INPUTS_MODE", "KC_DECOY", "ANSWER_KEY")}
    env.update(RECORDING=str(w["rec"]), WALK_DATA=str(w["walk"]), FLYLOC_DATA=str(w["root"] / "flyloc"),
               **(env_extra or {}))
    r = subprocess.run([sys.executable, str(w["root"] / "driver.py"), str(US), which, str(old or ""), "--logs",
                        str(w["walk"] / w["name"]), "--out", str(out), *extra], cwd=US, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (which, extra, r.stdout[-3000:], r.stderr[-3000:])
    return (Path(out) / "index.html").read_text()


def base_commit():
    """The commit before the one that added --kc to trace_report.py (HEAD when it is not committed yet), or None
    without git or that history (a shallow checkout)."""
    rel = "walkthrough/oyster_bay/us/trace_report.py"
    try:
        r = subprocess.run(["git", "-C", str(REPO), "log", "--reverse", "--format=%H", "-S", '"--kc"', "--", rel],
                           capture_output=True, text=True, timeout=60)
        if r.returncode:
            return None
        first = r.stdout.split()
        base = f"{first[0]}^" if first else "HEAD"
        ok = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{base}:{rel}"], capture_output=True)
        return base if ok.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def sections(text, cls):
    """The <section class="cls" ...>...</section> blocks of a page, in order."""
    return re.findall(rf'<section class="{cls}[^"]*".*?</section>', text, re.S)


# ---------------------------------------------------------------- mode A's reports are unchanged

def test_without_kc_the_reports_are_byte_identical_to_the_code_before(world, tmp_path):
    """The no---kc path: the trace report and the deck from the pre-change code (git) and from this code, on the same
    synthetic run, into the same folder: the same HTML, byte for byte."""
    base = base_commit()
    if base is None:
        pytest.skip("no git history with the commit before --kc")
    old = tmp_path / "old"
    old.mkdir()
    for f in ("by_hand.py", "trace_report.py", "slides.py"):
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{base}:walkthrough/oyster_bay/us/{f}"],
                             capture_output=True, text=True, check=True).stdout
        (old / f).write_text(src)
    assert '"--kc"' not in (old / "trace_report.py").read_text()
    for which in ("trace_report", "slides"):
        out = tmp_path / which
        before = report(world, which, out, old=old)
        shutil.rmtree(out)
        after = report(world, which, out)
        bar = lambda s: s.replace("0.05", "0.5")       # v3.3's bar for "located", written where v3.1's 0.5 was
        assert bar(before) == bar(after), which
        assert "K/C" not in after and "Mode K" not in after and "mode K" not in after


# ---------------------------------------------------------------- the K/C section

@pytest.fixture(scope="module")
def k_reports(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("kout")
    a = {w: report(world, w, out / f"{w}_a") for w in ("trace_report", "slides")}
    k = {w: report(world, w, out / f"{w}_k", ["--kc", str(world["k"])]) for w in ("trace_report", "slides")}
    return a, k, out


def _no_given_start(text):
    """The given start, absolute, is nowhere in a K/C section's HTML (epoch seconds, ISO or clock time)."""
    for s in (str(int(REC0)), f"{REC0:.1f}", GIVEN_ISO, GIVEN_ISO.replace("T", " "), "12:00:00"):
        assert s not in text, s


def test_the_kc_trace_is_mode_as_steps_unchanged_then_the_kc_steps(world, k_reports):
    a, k, _ = k_reports
    sa, sk = sections(a["trace_report"], "step"), sections(k["trace_report"], "step")
    assert len(sk) > len(sa) >= 8 and sk[:len(sa)] == sa          # mode A's steps, byte for byte, first
    kc = "\n".join(sk[len(sa):])
    for t in ("Mode K: what was given", "Mode K: measure every falling detection again", "Mode K: seeds and patches",
              "Mode K: score the patches against the audio", "Mode K: hold-out evidence and luck",
              "Mode K: offset scan", "Mode K: verdict, with mode A alongside"):
        assert t in kc, t
    assert "decoy" not in kc.lower()                               # v3.2.1: no decoys
    res = world["k_res"]
    assert "given, ± 3 s (τ)" in kc and "join c2 → c3" in kc and "merged c2+c3" in kc
    assert res["verdict"] in kc.replace("&#x27;", "'") and res["row"] == 1
    assert f"row {res['row']} ←" in kc and "SYN0" in kc            # finalists named as mode A names its finalists
    assert 'src="fig/kc_scan.png"' in kc
    _no_given_start(kc)
    assert "+0.4 s from the given start" in kc


def test_the_kc_deck_is_mode_as_slides_then_kc_slides_with_by_hand_numbers(world, k_reports):
    a, k, _ = k_reports
    num = lambda s: re.sub(r'<span class="no">\d+ / \d+</span>', "", s)
    sa, sk = sections(a["slides"], "slide"), sections(k["slides"], "slide")
    assert len(sk) > len(sa) and [num(s) for s in sk[:len(sa)]] == [num(s) for s in sa]
    kc = "\n".join(sk[len(sa):])
    _no_given_start(kc)
    hand = [s for s in sk[len(sa):] if 'class="slide worked"' in s]
    assert len(hand) == 1 and "decoy" not in kc.lower()            # v3.2.1: the luck slide only, no decoys
    ev = world["k_ev"]
    w = by_hand.kc_luck(ev)
    a0 = ev["answers"][ev["best"]]
    assert w["p_sub"] == pytest.approx(a0["p_luck_best_sub"], rel=1e-9)
    assert w["p_answer"] == pytest.approx(a0["p_luck"], rel=1e-9)
    assert any("Luck rates and p_luck" in s and f"={by_hand.tex_g(w['p_sub'])}\\quad(\\text{{saved: }}"
               f"{by_hand.tex_g(a0['p_luck_best_sub'])})" in s for s in hand)
    assert by_hand.tex_g(6.832e-05) == r"6.832\times10^{-5}" and by_hand.tex_g(0.25) == "0.25"
    assert "kc_decoys.png" not in kc


def test_the_kc_reports_land_beside_mode_as(world, k_reports):
    """Figures go to the K/C report's own fig/ folder; mode A's report folder is not touched."""
    _, _, out = k_reports
    assert (out / "trace_report_k" / "fig" / "kc_scan.png").exists()
    assert not (out / "trace_report_a" / "fig" / "kc_scan.png").exists()


def test_a_c_run_and_a_k_run_that_stopped_partway_still_build(world, tmp_path):
    c = report(world, "trace_report", tmp_path / "c", ["--kc", str(world["c"])])
    assert "Mode C: the pair search over the clock windows" in c and "Mode C: verdict, with mode A alongside" in c
    assert "Mode K: seeds" not in c
    part = world["work"] / "K-ffffffffffff"
    shutil.copytree(world["k"], part)
    for f in ("result_k.json", "evidence_k.json", "ranked_k.json"):
        (part / f).unlink()
    for which in ("trace_report", "slides"):
        t = report(world, which, tmp_path / which, ["--kc", str(part)])
        assert "not written (kt_score.py did not run or did not finish)" in t
        assert "not written (kt_verdict.py did not run or did not finish)" in t
        assert "no verdict (result_k.json missing)" in t
    shutil.rmtree(part)


def test_mode_a_without_holdout_json_gives_its_verdict_then_the_kc_part(world, tmp_path):
    """Mode A's step 5 stopped before holdout.json (no candidate reproduces the traced curves): its own report is a
    one-page note, and the K/C report is that verdict followed by the K/C section."""
    walk = tmp_path / "walk"
    shutil.copytree(world["walk"], walk)
    (walk / "us" / world["name"] / "holdout.json").unlink()
    v = "VERDICT: not located: no candidate reproduces the traced curves"
    (walk / f"{world['name']}.holdout.log").write_text(v + "\n")
    w = dict(world, walk=walk)
    t = report(w, "trace_report", tmp_path / "t", ["--kc", str(walk / "us" / world["name"] / "K-0123456789ab")])
    assert v in t and "Mode K: verdict, with mode A alongside" in t and "Score against the audio" not in t
    assert "no holdout.json" in report(w, "trace_report", tmp_path / "a")      # mode A's own: the note, as before


def test_mode_a_not_run_gives_the_not_run_verdict_then_the_kc_part(world, tmp_path):
    """v3.2.1: with INPUTS and no WITH_A, run.sh skips mode A's steps 2-5 (no holdout.json, no step 5 log), and the
    verdict says mode A did not run (kt_verdict.A_NOT_RUN). Both reports are that verdict, then the K/C section, with
    no decoy anywhere."""
    walk = tmp_path / "walk"
    shutil.copytree(world["walk"], walk)
    (walk / "us" / world["name"] / "holdout.json").unlink()
    for step in ("pairs", "quiet", "score", "holdout"):
        (walk / f"{world['name']}.{step}.log").unlink()
    c = walk / "us" / world["name"] / "C-0123456789ab"
    ev = json.loads((c / "evidence_k.json").read_text())
    res = kv.decide("C", ev, None, 60.0)
    assert res["mode_a"] == {"ran": False, "verdict": kv.A_NOT_RUN, "answer": None}
    assert res["verdict"].endswith(kv.A_NOT_RUN) and res["row"] == 1
    res["run"] = json.loads((world["c"] / "result_k.json").read_text())["run"]
    (c / "result_k.json").write_text(json.dumps(res, indent=1, default=float))
    w = dict(world, walk=walk)
    for which in ("trace_report", "slides"):
        t = report(w, which, tmp_path / which, ["--kc", str(c)])
        assert kv.A_NOT_RUN in t.replace("&#x27;", "'"), which
        assert "Mode C: verdict, with mode A alongside" in t and "Score against the audio" not in t
        assert "decoy" not in t.lower()
        _no_given_start(t)


# ---------------------------------------------------------------- by hand, in process

def test_kc_luck_one_item_is_its_q():
    """The simplest case: one confirmed hold-out group and nothing else, p_luck = q (and the DP's value)."""
    items = [{"kind": "detection", "group": 0, "rows": [], "passes": [], "t": 600.0, "q": 3 / 53, "conf": True}]
    e, p, _, _ = ke.score_items(items)
    ev = {"best": 0, "groups": [["E1"]], "group_shifts": [52], "q_pool": {"0": 3 / 53},
          "finalists": [{"q_own": {"0": 3 / 53}}],
          "answers": [{"members": [0], "items": items, "subs": [{"members": [0], "rep": 0, "items": items,
                                                                  "p_luck": p, "evidence": e}],
                       "best_sub": 0, "p_luck": p, "evidence": e}]}
    w = by_hand.kc_luck(ev)
    assert w["p_sub"] == pytest.approx(3 / 53) == pytest.approx(p) and w["p_answer"] == pytest.approx(p)
    assert any("one item: " in x for x in w["eqs"])
    assert any("q_own = (2+1)/(52+1)" in v for _, v in w["rows"])


def test_kc_luck_enumeration_equals_the_dp_for_mixed_items():
    rng = np.random.default_rng(4)
    for n in (2, 5, 9):
        q = rng.uniform(0.01, 0.4, n)
        items = [{"kind": "detection", "group": j, "rows": [], "passes": [], "t": 0.0, "q": float(q[j]),
                  "conf": bool(j % 2 == 0)} for j in range(n)]
        e, p, _, _ = ke.score_items(items)
        sub = {"members": [0, 1], "rep": 0, "items": items, "p_luck": p, "evidence": e}
        w = by_hand.kc_luck({"best": 0, "groups": [[f"F{j}"] for j in range(n)], "finalists": [{}],
                             "answers": [{"members": [0, 1], "items": items, "subs": [sub], "best_sub": 0,
                                          "p_luck": p, "evidence": e}]})
        assert w["p_sub"] == pytest.approx(p, rel=1e-9) and w["evidence"] == pytest.approx(e)


def test_kc_luck_of_no_answer_is_none():
    assert by_hand.kc_luck({"best": None, "answers": []}) is None
    assert not hasattr(by_hand, "decoy_p") and not hasattr(tr, "fig_kc_decoys")   # v3.2.1: no decoys


def test_kc_steps_on_an_empty_folder_say_what_is_missing(tmp_path):
    """A K folder with nothing in it (the run failed at once): every step is there and says what is missing."""
    k = tmp_path / "K-000000000000"
    k.mkdir()
    kc = tr.kc_read(k)
    (tmp_path / "fig").mkdir()
    steps = tr.kc_steps(kc, tmp_path)
    assert kc["mode"] == "K" and len(steps) == 7 and set(kc["missing"]) == set(tr.KC_FILES.values()) - {"holdout.json"}
    rows = [v for s in steps for _, v in s["numbers"]]
    assert sum("not written" in str(v) for v in rows) >= 5
    assert tr.kc_meta(kc, {"title": "T", "query": ""}, "located")["verdict"].startswith("mode K: no verdict")


def test_kc_luck_one_unconfirmed_item_is_not_q():
    """One item that luck could confirm but the answer did not: E = 0 and p_luck = 1 (score_items), never q."""
    items = [{"kind": "detection", "group": 0, "rows": [], "passes": [], "t": 600.0, "q": 3 / 53, "conf": False}]
    e, p, _, _ = ke.score_items(items)
    ev = {"best": 0, "groups": [["E1"]], "group_shifts": [52], "q_pool": {"0": 3 / 53}, "finalists": [{}],
          "answers": [{"members": [0], "items": items, "subs": [{"members": [0], "rep": 0, "items": items,
                                                                  "p_luck": p, "evidence": e}],
                       "best_sub": 0, "p_luck": p, "evidence": e}]}
    w = by_hand.kc_luck(ev)
    assert p == 1.0 and w["p_sub"] == 1.0
    assert not any("one item: " in x for x in w["eqs"]) and any("nothing confirmed" in x for x in w["eqs"])


def test_reach_enumeration_equals_the_dp_with_a_worthless_item():
    """by_hand._reach against kt_evidence.p_reach_dp, with an item of q = 1 (worth 0: a set of it alone has
    p_luck 1, as the DP has it)."""
    for q in ([0.1, 1.0], [0.05, 0.3, 1.0], [0.2, 0.2, 0.4]):
        w = list(ke._w(q))
        for p_star in (0.05, 0.2, 0.5, 0.99, 1.0):
            assert by_hand._reach(q, w, p_star) == pytest.approx(ke.p_reach_dp(q, w, p_star), abs=1e-12), (q, p_star)


def test_free_text_from_the_inputs_never_shows_a_digit(tmp_path):
    """inputs.json's "source" and an alternative's "why" are the user's words and may hold the start time: the K/C
    section shows them with every digit masked; offsets (computed) stay."""
    assert tr.kc_text("phone clock said 14:03:22") == "phone clock said ##:##:##"
    assert tr.kc_label("-3600 s (DST, set 2024-03-10)") == "-3600 s (DST, set ####-##-##)"
    assert tr.kc_label("given") == "given"
    k = tmp_path / "K-000000000000"
    k.mkdir()
    (k / "inputs.json").write_text(json.dumps({"start_utc": REC0, "tol_s": 3.0, "source": "file stamp 12:00:00",
                                               "alternatives": [{"offset_s": 3600.0, "why": "UTC-1 at 12:00"}]}))
    (tmp_path / "fig").mkdir()
    text = json.dumps([s["numbers"] for s in tr.kc_steps(tr.kc_read(k), tmp_path)])
    assert "12:00" not in text and "file stamp ##:##:##" in text and "+3600 s (UTC-# at ##:##)" in text


def test_the_evidence_step_names_the_runs_heard_or_pass_evidence(tmp_path):
    """v3.2 PR-5f review: the K/C evidence step (trace report and deck) and the by-hand luck slide say which evidence
    the run used, from evidence_k.json's "pass_test": the heard test's words exactly as before (also for a file with
    no such key), the pass test's, or neither."""
    items = [{"kind": "detection", "group": 0, "rows": [], "passes": [], "t": 600.0, "q": 3 / 53, "conf": True},
             {"kind": "heard", "group": None, "rows": [7], "passes": [[7, 900.0]], "t": 900.0, "q": 0.0189,
              "conf": True}]
    e, p, _, _ = ke.score_items(items)
    ans = {"answer": 0, "members": [0], "rep": 0, "lat": 40.0, "lon": -100.0, "rec_start_utc": None, "window": None,
           "items": items, "subs": [{"members": [0], "rep": 0, "items": items, "p_luck": p, "evidence": e}],
           "best_sub": 0, "p_luck": p, "evidence": e, "heard_confirmed": 1, "unheard": []}
    base = {"best": 0, "groups": [["E1"]], "group_shifts": [52], "q_pool": {"0": 3 / 53},
            "finalists": [{"q_own": {"0": 3 / 53}}], "answers": [ans], "best_p_luck": p, "e_others": 0.0,
            "verdict": "located"}
    (tmp_path / "fig").mkdir()
    got = {}
    for mode in (None, "heard", "pass", "off"):
        k = tmp_path / f"K-{'0' * 11}{len(got)}"
        k.mkdir()
        (k / "evidence_k.json").write_text(json.dumps(base if mode is None else dict(base, pass_test=mode)))
        st = next(s for s in tr.kc_steps(tr.kc_read(k), tmp_path) if s["kc"] == "evidence")
        hand = by_hand.kc_luck(tr.kc_read(k)["evidence"])
        got[mode] = (st["plain"], st["numbers"], hand["rows"], hand["text"])
    assert got[None] == got["heard"]                                 # a file from before 5f reads as the heard test
    plain, rows, hrows, htext = got["heard"]
    assert "Planes the heard test finds in the recording count as tests too." in plain
    assert ("  item 2: heard, airframe row 7" in [r for r, _ in rows]
            and ("heard passes confirmed / unheard aircraft", "1 / 0") in rows)
    assert any(r.startswith("#2 heard row 7") and "1/(blocks+1)" in v for r, v in hrows) and "heard passes" in htext[0]
    plain, rows, hrows, htext = got["pass"]
    assert "Planes the pass test finds in the recording count as tests too." in plain and "heard test" not in plain
    assert ("  item 2: pass test, airframe row 7" in [r for r, _ in rows]
            and ("found passes confirmed / unheard aircraft (pass test)", "1 / 0") in rows)
    assert any(r.startswith("#2 pass test row 7") and "share of placements" in v for r, v in hrows)
    assert "passes the pass test found" in htext[0] and "heard test" not in " ".join(v for _, v in hrows)
    plain = got["off"][0]
    assert "This run used no heard or pass evidence." in plain and "heard test" not in plain
