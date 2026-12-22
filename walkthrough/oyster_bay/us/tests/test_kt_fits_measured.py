"""v3.2 PR-5d: kt_fits' reading of mode K's measured list (seed_reasons, read_measured, load_fits(measured=)), split
out of test_kt_measure.py in v3.3 PR-A: kt_fits stays active (mode C's evidence reads its fits through load_fits),
so these stay collected though the list's writer, kt_measure.py, is parked. Synthetic fit files only."""
import inspect
import json
import os

import pick_events
import pytest
from conftest import write_recording

from afg import physics

import kt_fits
import settings

TRUE = (120.0, 60.0, 600.0, 300.0)                     # f0 Hz, v m/s, d m, t_cpa s: d / v = 10 s


def test_seed_guard_reads_afgs_floored_windows():
    """5d review: refused only when afg's whole window (nsig 3 with its 20 % + 4 % speed floor, its d window) lies
    beyond the picker's cuts. 160 m/s with sigma 2: afg's window starts at 160 - (max(6, 32) + 6.4) = 121.6 m/s,
    so a 150 m/s plane fits it: a seed."""
    f = lambda v, d, sv, sd: {"v": v, "d": d, "sigma": {"v": sv, "d": sd}}
    assert kt_fits.seed_reasons(f(160, 1000, 2.0, 50)) == []
    w = physics.search_constraints({"v": 160.0, "d": 1000.0, "t_cpa_rx": 0.0, "f0": 100.0,
                                    "sigma": {"v": 2.0, "d": 50.0, "t_cpa_rx": 0.5, "f0": 0.1}})
    assert w["v_min"] == pytest.approx(121.6)
    assert kt_fits.seed_reasons(f(187, 1000, 2.0, 50)) == []             # 187 - (37.4 + 7.5) = 142.1 <= 150
    assert kt_fits.seed_reasons(f(200, 1000, 2.0, 50))[0].startswith("speed")   # 200 - (40 + 8) = 152 > 150
    assert kt_fits.seed_reasons(f(170, 100, float("nan"), None)) == []   # afg's fallbacks for a missing sigma
    assert kt_fits.seed_reasons(f(300, 1000, float("nan"), None))[0].startswith("speed")
    # the distance window reaches v_max^2 / k_min, far beyond d: the d cut binds only for a slow, near, tight fit
    w = physics.search_constraints({"v": 10.0, "d": 20.0, "t_cpa_rx": 0.0, "f0": 100.0,
                                    "sigma": {"v": 0.1, "d": 0.5, "t_cpa_rx": 0.5, "f0": 0.1}})
    want = ["distance"] if w["d_max"] < settings.D_MIN else []
    assert [x.split()[0] for x in kt_fits.seed_reasons(f(10.0, 20.0, 0.1, 0.5))] == want


def test_seed_nsig_is_afgs():
    assert not hasattr(settings, "K_SEED_NSIG")            # the seed guard reads afg's windows (5d review)
    assert (settings.K_MERGE_RISE_HZ, settings.K_MERGE_RISE_REL) == (3.0, 0.03)
    src = inspect.getsource(__import__("afg.audio", fromlist=["x"]))
    assert "max(3.0, 0.03 * float(np.median(sm)))" in src and "max_jump_hz = max(10.0 * hop, 2 * df)" in src
    assert settings.K_MERGE_JUMP_HZ_S == 10.0 and settings.K_TRACE_STEADY == 20.0
    assert '"--steady", 20,' in inspect.getsource(pick_events.measure)


# ---- load_fits with kt_measure's list ------------------------------------------------------------------------------

def _row(work, tag, t, status="measured", parts=None, kept=(), n_eff=40.0, v=60.0, **kw):
    f = {"t_cpa_rx": t, "v": v, "d": 1500.0, "f0": 100.0, "rms_hz": 0.2, "n_eff": n_eff,
         "sigma": {"t_cpa_rx": 0.5, "v": 1.0, "d": 30.0, "f0": 0.05}}
    cons = {"t_rec": t, "t_tol": 4.0, "v_min": 45.0, "v_max": 75.0, "k_min": 1.5, "k_max": 3.1, "d_min": 600.0,
            "d_max": 3700.0, "f0": 100.0}
    js, csv = work / f"syn.{tag}.json", work / f"syn.{tag}.csv"
    js.write_text(json.dumps({"name": tag, "fit": f, "constraints": cons}))
    csv.write_text("t,f\n" + "".join(f"{t + k:.1f},100\n" for k in range(60)))
    return {"tag": tag, "parts": parts or [tag], "status": status, "fit": f, "fit_json": str(js), "trace_csv": str(csv),
            "points": 60, "picker_kept": list(kept), **kw}


def test_load_fits_reads_the_measured_list(tmp_path):
    """Rows standing for a picker's kept fit come first under its name, then the config's kept fits no row stands for
    (here H1: its box was not measured), then the other rows; replaced and failed rows are dropped; same_pass and K's
    admission apply as before."""
    rec = write_recording(tmp_path / "recs", "syn")
    for n in ("E1", "E2", "H1"):
        e = json.loads((rec / f"{n}.json").read_text())
        e["fit"]["n_eff"] = 30.0
        (rec / f"{n}.json").write_text(json.dumps(e))
    work = tmp_path / "m"
    work.mkdir()
    rows = [_row(work, "c1+c4", 600.0, "merged", ["c1", "c4"], kept=["E1"]),
            _row(work, "c1", 598.0, "replaced", replaced_by="c1+c4", kept=["E1"]),
            _row(work, "c2", 1500.0, kept=["E2"]),
            _row(work, "c3", 2000.0),
            _row(work, "c4", 604.0, "replaced", replaced_by="c1+c4", kept=["E1"]),
            {"tag": "c5", "parts": ["c5"], "status": "failed", "error": "afg trace failed: x", "picker_kept": []},
            _row(work, "c6", 2100.0, n_eff=5.0),
            _row(work, "c7", 2003.0)]                           # the same pass as c3
    cfg = json.loads((rec / "config.json").read_text())
    fits, dropped = kt_fits.load_fits(cfg, rec, tmp_path / "nowork", "syn", measured={"rows": rows})
    assert [(f["name"], f["source"], f["tag"]) for f in fits] == [
        ("E1", "kept", "c1+c4"), ("E2", "kept", "c2"), ("H1", "kept", None), ("c3", "admitted", "c3")]
    assert fits[0]["trace_csv"] == str(work / "syn.c1+c4.csv")
    assert fits[0]["measured"] == {"tag": "c1+c4", "parts": ["c1", "c4"], "status": "merged"}
    assert "measured" not in fits[2] and fits[2]["trace_csv"] == str(rec / "H1.csv")
    why = {d["tag"]: d["why"][0] for d in dropped}
    assert why == {"c1": "replaced by c1+c4", "c4": "replaced by c1+c4", "c5": "no fit (afg trace failed: x)",
                   "c6": "n_eff 5.0 < 8", "c7": "same pass as one already taken"}


def test_without_a_config_the_measured_rows_stand_for_the_pickers_kept_tags(tmp_path):
    work = tmp_path / "m"
    work.mkdir()
    rows = [_row(work, "c1", 600.0, kept=["c1"]), _row(work, "c2", 1500.0)]
    fits, _ = kt_fits.load_fits({"events": []}, tmp_path, tmp_path / "nowork", "syn", measured={"rows": rows})
    assert [(f["name"], f["source"]) for f in fits] == [("c1", "kept"), ("c2", "admitted")]


def test_read_measured(tmp_path):
    d = tmp_path / "measure"
    assert kt_fits.read_measured(d) is None
    d.mkdir()
    (d / kt_fits.MEASURE_FILE).write_text(json.dumps({"rows": None, "note": "no boxes"}))
    assert kt_fits.read_measured(d) is None
    (d / kt_fits.MEASURE_FILE).write_text(json.dumps({"rows": []}))
    boxes = tmp_path / "syn.boxes.json"
    boxes.write_text("[]")
    os.utime(boxes, ns=(1, 1))
    assert kt_fits.read_measured(d, boxes) == {"rows": []}
    os.utime(boxes, ns=(2 * 10 ** 19, 2 * 10 ** 19))                 # boxes picked again after the measurement
    with pytest.raises(SystemExit, match="older than"):
        kt_fits.read_measured(d, boxes)
    assert kt_fits.measure_dir("/w", "rec/S2", "K-abc") == kt_fits.Path("/w/us/rec/K-abc/measure")


def test_mode_c_never_reads_the_measured_list():
    import kt_evidence
    src = inspect.getsource(kt_evidence)
    assert "measured" not in src and "load_fits(CFG, REC, PICK_WORK, NAME)" in src


# ---- 5d review fixes -----------------------------------------------------------------------------------------------

def test_a_refused_remeasure_gives_way_to_the_pickers_kept_fit(tmp_path):
    """5d review: a row standing for kept fit E2 that K's admission refuses (n_eff 5) no longer drops E2: the
    picker's own E2 stands in, marked; a row refused as the same pass as a fit already taken does not."""
    rec = write_recording(tmp_path / "recs", "syn")
    for n in ("E1", "E2", "H1"):
        e = json.loads((rec / f"{n}.json").read_text())
        e["fit"]["n_eff"] = 30.0
        (rec / f"{n}.json").write_text(json.dumps(e))
    cfg = json.loads((rec / "config.json").read_text())
    t_e2 = json.loads((rec / "E2.json").read_text())["fit"]["t_cpa_rx"]
    work = tmp_path / "m"
    work.mkdir()
    rows = [_row(work, "c2", t_e2, kept=["E2"], n_eff=5.0)]
    fits, dropped = kt_fits.load_fits(cfg, rec, tmp_path / "nowork", "syn", measured={"rows": rows})
    names = [f["name"] for f in fits]
    assert "E2" in names and names.index("E2") == 0
    e2 = fits[0]
    assert e2["measured"]["used"] == "picker" and e2["measured"]["status"] == "refused"
    assert e2["trace_csv"] == str(rec / "E2.csv")
    assert any(d["tag"] == "c2" and d["why"] == ["n_eff 5.0 < 8"] for d in dropped)


