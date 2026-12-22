"""v3.3: dev/pick_metric.py, the picker's metric and each picker PR's pass/fail rule, on hand-made picker files and a
hand-made truth (no clip, no DEV_TRUTH: every number here is made up)."""
import json
import subprocess
import sys

import pick_metric as pm
import pytest
from conftest import US, write_recording


def _rec(tmp_path, name="R", sig=True):
    """The fixture recording (kept E1 600 s, H1 1000 s, E2 1500 s), E1's fit with sigmas."""
    rec = write_recording(tmp_path / "recs", name)
    if sig:
        e = json.loads((rec / "E1.json").read_text())
        e["fit"].update(sigma={"v": 1.0, "d": 50.0, "t_cpa_rx": 2.0}, n_eff=20.0)
        (rec / "E1.json").write_text(json.dumps(e))
    return rec


TRUTH = {"lat": 0.0, "lon": 0.0, "rec_start_utc": 0.0,
         "heard": [{"t": 605.0, "type": "XA", "v": 62.0, "d": 1100.0}, {"t": 1010.0, "type": "XB", "v": 50.0,
                                                                        "d": 900.0},
                   {"t": 2000.0, "type": "XC", "v": 70.0, "d": 800.0}]}


def test_match_is_one_to_one_nearest_first():
    pairs, false, dup = pm.match([100.0, 108.0, 300.0, 500.0], [104.0, 110.0, 505.0], tol=15.0)
    assert pairs == [(0, 0), (1, 1), (3, 2)] and false == [2] and dup == []
    pairs, false, dup = pm.match([100.0, 103.0], [101.0], tol=15.0)          # one pass kept twice
    assert pairs == [(0, 0)] and false == [] and dup == [1]
    assert pm.match([], [1.0]) == ([], [], []) and pm.match([1.0], []) == ([], [0], [])
    assert pm.match([0.0], [15.0], tol=15.0)[0] == [(0, 0)] and pm.match([0.0], [15.01], tol=15.0)[1] == [0]


def test_a_graded_clip_counts_recall_false_keeps_and_pulls(tmp_path):
    m = pm.grade_clip("TS02", _rec(tmp_path), TRUTH)
    assert (m["kept"], m["heard"], m["matched"], m["false"], m["duplicate"]) == (3, 3, 2, 1, 0)
    assert m["recall"] == pytest.approx(2 / 3) and pm.TOL == 15.0
    assert [r["fit"] for r in m["rows"]["pulls"]] == ["E1", "H1"]
    e1 = m["rows"]["pulls"][0]
    assert e1["v"] == pytest.approx(-2.0) and e1["d"] == pytest.approx(-2.0) and e1["t"] == pytest.approx(-2.5)
    assert m["rows"]["pulls"][1]["v"] is None                                 # H1's fit has no sigma
    assert m["pull_summary"]["v"]["n"] == 1 and m["pull_summary"]["v"]["median_abs"] == pytest.approx(2.0)
    assert [k["false"] for k in m["rows"]["kept"]] == [False, False, True]   # E2 at 1500 s: no heard pass
    assert m["funnel"] == {"detected": None, "falling": None, "tried": None, "fitted": None, "kept": 2}


def test_the_funnel_says_where_a_pass_is_lost(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "R.boxes.json").write_text(json.dumps([{"t0": 580.0, "t1": 640.0, "trend": "descending"},
                                                   {"t0": 1980.0, "t1": 2010.0, "trend": "flat"},
                                                   {"t0": 3000.0, "t1": 3050.0, "trend": "descending"}]))
    (work / "R.candidates.json").write_text(json.dumps({"candidates": [
        {"box": {"t0": 580.0, "t1": 640.0}, "fit": {"t_cpa_rx": 601.0}, "status": "kept"},
        {"box": {"t0": 990.0, "t1": 1030.0}, "fit": None, "status": "failed"}]}))
    m = pm.grade_clip("TS02", _rec(tmp_path), TRUTH, work)
    assert (m["boxes"], m["falling"], m["tried"], m["fitted"]) == (3, 2, 2, 1)
    st = [{k: r[k] for k in pm.STAGES} for r in m["rows"]["heard"]]
    assert st[0] == dict.fromkeys(pm.STAGES, True)
    assert st[1] == {"detected": False, "falling": False, "tried": True, "fitted": False, "kept": True}
    assert st[2] == {"detected": True, "falling": False, "tried": False, "fitted": False, "kept": False}
    assert m["funnel"] == {"detected": 2, "falling": 1, "tried": 2, "fitted": 1, "kept": 2}


def test_without_truth_a_clip_gets_counts_only_and_the_table_holds_no_time_or_type(tmp_path):
    doc = pm.grade([("cabin", _rec(tmp_path, "C")), ("TS02", _rec(tmp_path))], {"TS02": TRUTH})
    assert doc["clips"][0] == {"clip": "cabin", "kept": 3, "stopped": False, "graded": False, "boxes": None,
                               "falling": None, "tried": None, "fitted": None}
    text = "\n".join(pm.table_lines(doc))
    assert "(not graded: counts only)" in text and "0.67" in text
    for secret in ("605", "1010", "2000", "XA", "XB", "XC", "1500", "600"):
        assert secret not in text, secret


def _doc(**clips):
    """A graded file with clips {name: (heard, matched, false, duplicate)}."""
    ps = {hk: {"n": 0, "median_abs": None, "share_beyond_3": None} for _, hk in pm.PULL_KEYS}
    return {"hold_tol_s": pm.TOL, "clips": [
        {"clip": c, "kept": mt + f + d, "graded": True, "heard": h, "matched": mt, "false": f, "duplicate": d,
         "pull_summary": ps} for c, (h, mt, f, d) in clips.items()]}


def test_the_rule_passes_an_honest_gain_and_fails_each_loss():
    base = _doc(A=(5, 2, 1, 0), B=(4, 2, 0, 0), C=(6, 3, 2, 0))
    ok = pm.compare(base, _doc(A=(5, 3, 1, 0), B=(4, 3, 1, 0), C=(6, 4, 2, 0)))
    assert ok["pass"] and ok["fails"] == [] and ok["flags"] == []
    res = pm.compare(base, _doc(A=(5, 1, 1, 0), B=(4, 2, 0, 0), C=(6, 3, 2, 0)))
    assert not res["pass"] and res["fails"] == ["R1 A: kept 1 heard pass(es) fewer"]
    res = pm.compare(base, _doc(A=(5, 2, 3, 0), B=(4, 2, 0, 0), C=(6, 3, 2, 0)))
    assert res["fails"] == ["R2 A: 2 more false keeps (at most 1)"]
    res = pm.compare(base, _doc(A=(5, 2, 2, 0), B=(4, 2, 1, 0), C=(6, 3, 3, 0)))
    assert res["fails"] == ["R2 all clips: 3 more false keeps (at most 2)"]
    res = pm.compare(base, _doc(A=(5, 2, 1, 1), B=(4, 2, 0, 0), C=(6, 3, 2, 0)))
    assert res["fails"] == ["R3 A: 1 more duplicate keeps"]
    res = pm.compare(base, _doc(A=(5, 4, 1, 0), B=(4, 2, 0, 0), C=(6, 3, 2, 0)))
    assert res["pass"] and res["flags"] == ["recall gain carried by 1 clip(s) (A): PLAN_v3.3 §2.4"]
    assert "not the same clips" in pm.compare(base, _doc(A=(5, 2, 1, 0)))["fails"][0]
    assert pm.compare(base, _doc(A=(6, 2, 1, 0), B=(4, 2, 0, 0), C=(6, 3, 2, 0)))["fails"] == [
        "A: not the same truth (5 vs 6 heard passes)"]
    lines = pm.compare_lines(res)
    assert lines[-1] == "PASS" and any(ln.startswith("A ") and "2 -> 4" in ln for ln in lines)


def test_worse_pulls_are_flagged_not_failed():
    base, new = _doc(A=(5, 2, 0, 0)), _doc(A=(5, 2, 0, 0))
    ps = lambda med, share: {hk: {"n": 2, "median_abs": med, "share_beyond_3": share} for _, hk in pm.PULL_KEYS}
    base["clips"][0]["pull_summary"], new["clips"][0]["pull_summary"] = ps(1.0, 0.0), ps(2.0, 0.5)
    res = pm.compare(base, new)
    assert res["pass"] and res["flags"] == ["pulls A v: median_abs, share_beyond_3 larger",
                                            "pulls A d: median_abs, share_beyond_3 larger"]


def test_r4_reads_regress_metrics_for_the_located_verdict_and_the_true_pair(tmp_path):
    def dev_out(name, runs):
        d = tmp_path / name
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({"runs": runs}))
        return d
    run = lambda clip, verdict, wrong, rank, mode="none": {"clip": clip, "mode": mode, "verdict": verdict,
                                                           "located_wrong": wrong, "true_pair": {"fine_rank": rank}}
    b = dev_out("b", [run("A", "located", False, 1), run("B", "ambiguous", False, 3), run("C", "located", False, 2),
                      run("A", "located", True, 9, mode="tau3")])
    n = dev_out("n", [run("A", "ambiguous", False, 1), run("B", "located", True, 3), run("C", "located", False, None)])
    base = _doc(A=(5, 2, 0, 0), B=(4, 2, 0, 0), C=(6, 3, 0, 0))
    res = pm.compare(base, base, b, n)
    assert res["fails"] == ["R4 A: no longer located within 5 km", "R4 B: located wrong (more than 5 km off)",
                            "R4 C: the true pair's fine rank got worse (2 -> inf)"]
    assert pm.compare(base, base, b, b)["pass"]
    assert pm.compare(base, base, b, None)["fails"] == ["R4: give dev/regress.py's DEV_OUT for both sides or neither"]


def test_cli_grade_keeps_the_graded_file_out_of_the_repository(tmp_path):
    rec = _rec(tmp_path)
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"TS02": TRUTH}))
    run = lambda *a: subprocess.run([sys.executable, "dev/pick_metric.py", *a], cwd=US, capture_output=True,
                                    text=True)
    r = run("grade", "--out", str(US / "dev" / "x.json"), "--truth", str(truth), f"TS02={rec}")
    assert r.returncode != 0 and "inside the repository" in r.stderr and not (US / "dev" / "x.json").exists()
    out = tmp_path / "graded.json"
    r = run("grade", "--out", str(out), "--truth", str(truth), f"TS02={rec}")
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text())["clips"][0]["matched"] == 2 and "1010" not in r.stdout
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"TS99": TRUTH}))
    r = run("grade", "--out", str(out), "--truth", str(bad), f"TS02={rec}")
    assert r.returncode != 0 and "outside the dev set" in r.stderr
    r = run("compare", str(out), str(out))
    assert r.returncode == 0 and r.stdout.strip().endswith("PASS")
    worse = json.loads(out.read_text())
    worse["clips"][0]["matched"] = 1
    (tmp_path / "worse.json").write_text(json.dumps(worse))
    r = run("compare", str(out), str(tmp_path / "worse.json"))
    assert r.returncode == 1 and "FAIL R1 TS02" in r.stdout
    r = run("grade", "--out", str(out), f"cabin={tmp_path}")
    assert r.returncode != 0 and "no config.json" in r.stderr


def test_a_stopped_pick_is_graded_from_its_candidates(tmp_path):
    """No config.json (the picker kept fewer than two): the fits candidates.json marks "kept" are the kept ones."""
    rec = tmp_path / "picks" / "S"
    rec.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    (work / "S.candidates.json").write_text(json.dumps({"candidates": [
        {"tag": "c1", "box": {"t0": 590.0, "t1": 640.0}, "fit": {"t_cpa_rx": 607.0, "v": 61.0, "d": 1000.0,
                                                               "sigma": {"v": 0.5}}, "status": "kept"},
        {"tag": "c2", "box": {"t0": 1990.0, "t1": 2030.0}, "fit": {"t_cpa_rx": 2003.0}, "status": "dropped"}]}))
    m = pm.grade_clip("TS02", rec, TRUTH, work)
    assert m["stopped"] and (m["kept"], m["matched"], m["false"]) == (1, 1, 0)
    assert m["rows"]["pulls"][0]["v"] == pytest.approx(-2.0)
    assert m["funnel"]["fitted"] == 2 and m["funnel"]["kept"] == 1
    assert " 1s |" in pm.table_lines({"clips": [m]})[1]
    with pytest.raises(SystemExit, match=r"no config\.json"):
        pm.grade_clip("TS02", rec, TRUTH, tmp_path / "nowork")
