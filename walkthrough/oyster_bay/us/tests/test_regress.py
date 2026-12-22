"""dev/regress.py: custody rules, the copies it runs on, and its grading, on synthetic run folders."""
import json
import re

import golden
import numpy as np
import pytest
import regress
from conftest import write_recording

import common

import modes as modes_py  # v3.2 modes.py (regress.load_clips() returns clips.json's modes)

IDS = list(regress.load_clips()[0])
needs_dev_picks = pytest.mark.skipif(not (regress.US / "recordings" / "TS02_v31ks").exists(),
                                     reason="the public copy has no test-clip picks")


def test_constants_match_the_pipeline():
    assert regress.HOLD_TOL == common.HOLD_TOL
    assert regress.CONUS == golden.CONUS == common.CONUS


@needs_dev_picks
def test_clips_json_is_the_dev_set_and_truth_free():
    clips, modes = regress.load_clips()
    assert set(clips) == {"oyster_bay", "oyster_bay_auto", "TS01", "TS02", "TS03", "TS04", "TS05", "TS06"}
    assert {m["tol_s"] for m in modes.values()} == {None, 3, 15, 60}
    assert {k: m.get("start") for k, m in modes.items()} == {
        "none": None, "tau3": "exact", "tau15": "offset", "tau60": "floor_minute",          # v3.1's clock modes
        "k3": "exact", "k15": "offset", "c60": "floor_minute"}                             # v3.2 K/C (inputs.json)
    for k in ("none", "tau3", "tau15", "tau60"):                       # the v3.1 clock modes, exactly as they were
        assert "inputs" not in modes[k]
    assert {k for k, m in modes.items() if m.get("inputs")} == {"k3", "k15", "c60"}   # v3.2.1: no wrong-time modes
    assert not any({"wrong", "days", "offset"} & set(m) for m in modes.values())
    for c in clips.values():
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", c["date"])
        if c["recording"]:
            assert (regress.US / "recordings" / c["recording"] / "config.json").is_file()
        else:
            assert c["pick"] and c["audio"].startswith("test-suite/clips/TS0")
    text = (regress.HERE / "clips.json").read_text()
    for word in ("lat", "lon", "rec_start_utc", "pair", "heard", "start_utc"):
        assert f'"{word}"' not in text
    assert not re.search(r"TS(0[7-9]|1\d|20)", text)                  # never a blind clip


# ---- custody ------------------------------------------------------------------------------------------------

def test_refuses_paths_inside_the_repository(tmp_path):
    with pytest.raises(SystemExit, match="inside the repository"):
        regress.refuse_inside(regress.REPO / "x" / "truth.json", "DEV_TRUTH")
    with pytest.raises(SystemExit, match="inside the repository"):
        regress.refuse_inside(regress.US / ".." / "us" / "out", "DEV_OUT")
    assert regress.refuse_inside(tmp_path / "out", "DEV_OUT") == (tmp_path / "out").resolve()


def test_refuses_a_symlink_into_the_repository(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(regress.US, target_is_directory=True)
    with pytest.raises(SystemExit):
        regress.refuse_inside(link / "truth.json", "DEV_TRUTH")


def test_truth_inside_the_repository_is_refused_before_reading():
    with pytest.raises(SystemExit, match="inside the repository"):
        regress.load_truth(regress.US / "no-such-truth.json", IDS)


def _truth(tmp_path, d):
    p = tmp_path / "truth.json"
    p.write_text(json.dumps(d))
    return p


def test_truth_with_a_clip_outside_the_dev_set_is_refused(tmp_path):
    p = _truth(tmp_path, {"TS02": {"lat": 1, "lon": 2, "rec_start_utc": 3}, "TS09": {"lat": 1, "lon": 2,
                                                                                       "rec_start_utc": 3}})
    with pytest.raises(SystemExit, match="outside the dev set"):
        regress.load_truth(p, IDS)


def test_truth_is_parsed(tmp_path):
    p = _truth(tmp_path, {"TS02": {"lat": 40, "lon": -80, "rec_start_utc": "2000-01-01T12:00:00.5Z",
                                   "pair": ["aa", "bb"], "heard": [{"t": 100, "type": "C172", "v": 50, "d": 900}]},
                          "oyster_bay": {"lat": 41, "lon": -73, "rec_start_utc": 1.0}})
    t = regress.load_truth(p, IDS)
    assert t["TS02"]["rec_start_utc"] == np.datetime64("2000-01-01T12:00:00.5", "ms").astype("int64") / 1000
    assert t["oyster_bay"]["pair"] == [] and t["oyster_bay"]["heard"] == []
    with pytest.raises(SystemExit, match="lacks"):
        regress.load_truth(_truth(tmp_path, {"TS03": {"lat": 1}}), IDS)


def test_runs_never_see_the_truth_or_overrides(monkeypatch):
    names = ("DEV_TRUTH", "ANSWER_KEY_FILE", "ANSWER_KEY", "START_UTC", "SPEC", "QUIET_MODE", "HEARD_X",
             "EVENT_EXEMPT_S")
    for k in names:
        monkeypatch.setenv(k, "x")
    env = regress.clean_env({"WALK_DATA": "/w"})
    assert not set(names) & set(env)
    assert env["WALK_DATA"] == "/w"


# ---- copies and clock ---------------------------------------------------------------------------------------

def test_copy_drops_the_answer_key_and_old_results(tmp_path):
    src = write_recording(tmp_path / "src", "R")
    (src / "answer_key.json").write_text("{}")
    (src / "results").mkdir()
    (src / "results" / "holdout.json").write_text("{}")
    dst = regress.copy_recording(src, tmp_path / "dst" / "R")
    assert (dst / "config.json").is_file() and (dst / "E1.csv").is_file()
    assert not (dst / "answer_key.json").exists() and not (dst / "results").exists()


def test_clock_goes_into_every_search_config(tmp_path):
    rec = write_recording(tmp_path, "R")
    (rec / "S2").mkdir()
    (rec / "S2" / "config.json").write_text(json.dumps({"name": "R/S2", "events": ["../E1.json", "../H1.json"]}))
    regress.set_clock(rec, 946728000.5, 15)
    for p in (rec / "config.json", rec / "S2" / "config.json"):
        assert json.loads(p.read_text())["clock"] == {"rec_start_utc": 946728000.5, "tol_s": 15.0}
    regress.set_clock(rec)                                              # mode A: no clock anywhere
    for p in (rec / "config.json", rec / "S2" / "config.json"):
        assert "clock" not in json.loads(p.read_text())


def test_given_start_by_mode():
    _, modes = regress.load_clips()
    t = 946728047.4                                                     # 47.4 s past a minute
    assert regress.given_start(t, modes["tau3"]) == (t, 0.0)
    g, off = regress.given_start(t, modes["tau15"])
    assert g == pytest.approx(t + 10) and off == pytest.approx(10.0)
    g, off = regress.given_start(t, modes["tau60"])
    assert g == 946728000.0 and g % 60 == 0 and off == pytest.approx(-47.4)
    with pytest.raises(SystemExit, match="outside tol_s"):
        regress.given_start(t, {"tol_s": 3, "start": "offset", "offset_s": 5})
    with pytest.raises(SystemExit, match="not one of"):
        regress.given_start(t, {"tol_s": 3, "start": "random"})


def test_kept_fits_both_config_forms(tmp_path):
    assert regress.kept_fits(write_recording(tmp_path, "a", "v3")) == [("E1", 600.0), ("H1", 1000.0), ("E2", 1500.0)]
    assert regress.kept_fits(write_recording(tmp_path, "b", "v2")) == [("E1", 600.0), ("E2", 1500.0), ("H1", 1000.0)]
    assert regress.kept_fits(write_recording(tmp_path, "c", "v2-times"))[-1] == ("H1", 1000.0)


# ---- grading ------------------------------------------------------------------------------------------------

def test_picker_recall_and_precision():
    s = regress.picker_scores([600.0, 1000.0, 1500.0, 2000.0], [590.0, 1016.0, 1500.0])
    assert s["recall"] == pytest.approx(2 / 3) and s["precision"] == pytest.approx(2 / 4)
    assert s["missed_t"] == [1016.0] and s["unmatched_kept_t"] == [1000.0, 2000.0]
    s = regress.picker_scores([600.0], [585.0])                        # exactly HOLD_TOL apart: matched
    assert s["recall"] == 1.0 and s["precision"] == 1.0
    assert regress.picker_scores([], [])["recall"] is None


def test_haversine():
    assert regress.haversine_km(0, 0, 0, 1) == pytest.approx(111.195, abs=1e-3)
    assert regress.haversine_km(40, -73, 40, -73) == 0.0


ICAO = np.array(["a1", "b2", "c3", "d4", "e5"])


def _work(root, pair_rows=((0, 1), (2, 3)), quiet=(0, 1), order=(1, 0), finalists=(1,)):
    work = root / "walk" / "us" / "R"
    work.mkdir(parents=True)
    ra, rb = np.array([p[0] for p in pair_rows]), np.array([p[1] for p in pair_rows])
    np.savez(work / "pairs.npz", row_a=ra, row_b=rb)
    q = np.array(quiet, int)
    np.savez(work / "pairs_quiet.npz", row_a=ra[q], row_b=rb[q])
    np.savez(work / "coarse.npz", order=np.array(order), pair_score=np.zeros(len(order)))
    cand = [{"hex1": "c3", "hex2": "d4", "lat": 40.0, "lon": -80.0, "rec_start_utc": 1000.0,
             "trace_check": {"consistent": True}},
            {"hex1": "e5", "hex2": "e5", "lat": 0.0, "lon": 0.0, "rec_start_utc": 0.0,
             "trace_check": {"consistent": False}},
            {"hex1": "a1", "hex2": "b2", "lat": 40.01, "lon": -80.0, "rec_start_utc": 1002.0,
             "trace_check": {"consistent": None}}]
    (work / "ranked.json").write_text(json.dumps(cand))
    hold = [cand[0], cand[2]]
    (work / "holdout.json").write_text(json.dumps({"verdict": "located", "finalists": list(finalists),
                                                   "expected_chance_others": 0.2, "best_p_luck": 0.01,
                                                   "candidates": hold}))
    return work


def test_pair_stage(tmp_path):
    work = _work(tmp_path)
    s = regress.pair_stage(work, ICAO, ["a1", "b2"])
    assert s == {"step2": True, "step3": True, "coarse_rank": 2, "n_scored": 2, "fine_rank": 2,
                 "step5_candidate": True, "finalist": True, "order": "as given"}
    s = regress.pair_stage(work, ICAO, ["b2", "a1"])                    # key lists E2's plane first
    assert s["order"] == "reversed" and s["fine_rank"] == 2
    s = regress.pair_stage(work, ICAO, ["a1", "e5"])                    # never paired
    assert s["step2"] is False and s["step3"] is False and s["coarse_rank"] is None and s["finalist"] is False


def test_pair_stage_ignores_case(tmp_path):
    work = _work(tmp_path)
    s = regress.pair_stage(work, np.char.upper(ICAO), ["A1", "b2"])
    assert s["step2"] is True and s["fine_rank"] == 2 and s["finalist"] is True


def test_pair_stage_dropped_by_the_quiet_check(tmp_path):
    s = regress.pair_stage(_work(tmp_path, quiet=(1,), order=(0,)), ICAO, ["a1", "b2"])
    assert s["step2"] is True and s["step3"] is False and s["coarse_rank"] is None


def test_grade_run(tmp_path):
    _work(tmp_path)
    write_recording(tmp_path / "rec", "R")
    man = {"dir": str(tmp_path), "name": "R", "clip": "TS02", "mode": "tau3", "tol_s": 3, "status": "done",
           "verdict": "located", "seconds": 60.0, "reports_ok": True}
    truth = {"lat": 40.0, "lon": -80.0, "rec_start_utc": 1000.5, "pair": ["a1", "b2"],
             "heard": [{"t": 610.0, "type": "C172", "v": 50, "d": 900}, {"t": 2000.0, "type": "PA28"}]}
    m = regress.grade_run(man, truth, ICAO)
    assert m["n_finalists"] == 1 and m["e_others"] == 0.2
    assert m["error_km"] == pytest.approx(regress.haversine_km(40.0, -80.0, 40.01, -80.0))
    assert m["clock_err_s"] == pytest.approx(1.5) and m["located_wrong"] is False
    assert m["top_audio_error_km"] == 0.0
    assert m["picker"]["recall"] == 0.5 and m["picker"]["precision"] == pytest.approx(1 / 3)
    assert m["true_pair"]["finalist"] is True
    assert "lat" not in json.dumps(m) and "a1" not in json.dumps(m)      # no site or aircraft in the metrics
    blind = regress.grade_run(man, None, None)
    assert blind["verdict"] == "located" and "error_km" not in blind and "picker" not in blind


def test_summary_is_redacted(tmp_path):
    _work(tmp_path)
    write_recording(tmp_path / "rec", "R")
    man = {"dir": str(tmp_path), "name": "R", "clip": "TS02", "mode": "tau3", "status": "done", "verdict": "located"}
    m = regress.grade_run(man, {"lat": 40.0, "lon": -80.0, "rec_start_utc": 1000.5, "pair": ["a1", "b2"],
                                "heard": []}, ICAO)
    text = "\n".join(regress.summary_lines([m]))
    assert "TS02" in text and "located" in text and "40.0" not in text and "a1" not in text


def test_pr_summary_has_only_the_plans_columns(tmp_path):
    _work(tmp_path)
    write_recording(tmp_path / "rec", "R")
    man = {"dir": str(tmp_path), "name": "R", "clip": "TS02", "mode": "tau3", "status": "done", "verdict": "located"}
    m = regress.grade_run(man, {"lat": 40.0, "lon": -80.0, "rec_start_utc": 1000.5, "pair": ["a1", "b2"],
                                "heard": [{"t": 610.0}]}, ICAO)
    head, _, row = regress.summary_pr_lines([m])
    assert head.split() == ["clip", "mode", "fin", "E[oth]", "err", "km", "verdict"]
    assert row.split()[:5] == ["TS02", "tau3", "1", "0.200", f"{m['error_km']:.2f}"] and row.endswith("located")
    full = regress.summary_lines([m])[0]
    assert "clk" in full and "clk" not in head and "rec" not in head


def test_list_without_truth_skips_clock_modes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEV_OUT", str(tmp_path / "out"))
    monkeypatch.delenv("DEV_TRUTH", raising=False)
    assert regress.main(["--list", "--clips", "TS02", "--modes", "none,tau3"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "skipped" not in out[0] and "skipped" in out[1]


def test_main_refuses_dev_out_inside_the_repository(monkeypatch):
    monkeypatch.setenv("DEV_OUT", str(regress.US / "dev-out"))
    with pytest.raises(SystemExit, match="inside the repository"):
        regress.main(["--list"])


# ---- one run, with run.sh stood in for -----------------------------------------------------------------------

def test_run_one_runs_blind_on_a_copy(tmp_path, monkeypatch):
    src = write_recording(tmp_path / "committed", "R")
    (src / "answer_key.json").write_text(json.dumps({"lat": 1.0}))
    monkeypatch.setenv("DEV_TRUTH", str(tmp_path / "truth.json"))
    monkeypatch.setenv("SPEC", "/somewhere/else.spec.npz")
    seen = {}

    def fake_run(cmd, cwd, env, stdout, stderr):
        seen.update(cmd=cmd, env=env)
        rec = regress.Path(env["REC_ROOT"]) / "R"
        seen["cfg"] = json.loads((rec / "config.json").read_text())
        seen["files"] = sorted(p.name for p in rec.iterdir())
        work = regress.Path(env["WALK_DATA"]) / "us" / "R"
        seen["terrain"] = (work / "terrain").resolve()
        seen["shared_terrain"] = (regress.Path(env["WALK_DATA"]) / "terrain").resolve()   # v3.2 PR-3: DATA/terrain
        seen["vendor"] = (regress.Path(env["WALK_DATA"]) / "vendor").resolve()
        (work / "holdout.json").write_text(json.dumps({"verdict": "located", "finalists": [0], "candidates": [
            {"lat": 1.0, "lon": 2.0, "rec_start_utc": 3.0}], "expected_chance_others": 0.1}))
        stdout.write("===== extract\n")
        return regress.subprocess.CompletedProcess(cmd, 1)          # reports failed after step 5: still done

    monkeypatch.setattr(regress.subprocess, "run", fake_run)
    c = {"recording": "R", "audio": "test-suite/clips/TS02.flac", "date": "2024-04-06"}
    dev_out, cache = tmp_path / "out", tmp_path / "out" / "cache"
    man = regress.run_one("TS02", "tau3", c, 3, src, None, 946728000.5, dev_out, tmp_path / "data", cache,
                          "/usr/bin/python3", False, 0.5)
    env = seen["env"]
    assert "DEV_TRUTH" not in env and "SPEC" not in env
    assert env["ANSWER_KEY"].endswith("no-answer-key.json") and not regress.Path(env["ANSWER_KEY"]).exists()
    assert env["PYTHON"] == "/usr/bin/python3" and env["FLYLOC_DATA"] == str(tmp_path / "data")
    assert seen["cmd"][:3] == ["bash", str(regress.US / "run.sh"), "R"]
    assert seen["cfg"]["clock"] == {"rec_start_utc": 946728000.5, "tol_s": 3.0}
    assert "answer_key.json" not in seen["files"]
    assert seen["terrain"] == seen["shared_terrain"] == (cache / "terrain").resolve()
    assert seen["vendor"] == (cache / "vendor").resolve()
    assert man["given_offset_s"] == 0.5
    assert man["status"] == "done" and man["verdict"] == "located" and man["reports_ok"] is False
    assert json.loads((dev_out / "runs" / "TS02" / "tau3" / "run.json").read_text())["status"] == "done"
    # a finished run is not repeated
    monkeypatch.setattr(regress.subprocess, "run", lambda *a, **k: pytest.fail("ran again"))
    assert regress.run_one("TS02", "tau3", c, 3, src, None, 946728000.5, dev_out, tmp_path / "data", cache,
                           "/usr/bin/python3", False)["status"] == "done"


def test_run_one_skips_and_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(regress.subprocess, "run", lambda *a, **k: pytest.fail("must not run"))
    c = {"recording": None, "pick": "TS04_v31", "audio": "test-suite/clips/TS04.flac", "date": "2024-04-06"}
    man = regress.run_one("TS04", "none", c, None, None, "only 1 usable fly-over(s): the search needs two", None,
                          tmp_path, tmp_path, tmp_path / "cache", "py", False)
    assert man["status"] == "stopped" and "only 1 usable" in man["verdict"]
    src = write_recording(tmp_path / "c", "R")
    man = regress.run_one("TS02", "tau15", {"recording": "R", "audio": "a", "date": "2024-04-06"}, 15, src, None,
                          None, tmp_path, tmp_path, tmp_path / "cache", "py", False)
    assert man["status"] == "skipped"


def test_run_one_failed_step(tmp_path, monkeypatch):
    def fake_run(cmd, cwd, env, stdout, stderr):
        stdout.write("===== extract 10:00:00\n===== pairs 10:01:00\nTraceback ...\n")
        return regress.subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(regress.subprocess, "run", fake_run)
    src = write_recording(tmp_path / "c", "R")
    man = regress.run_one("TS02", "none", {"recording": "R", "audio": "a", "date": "2024-04-06"}, None, src, None,
                          None, tmp_path, tmp_path, tmp_path / "cache", "py", False)
    assert man["status"] == "failed" and man["verdict"] == "failed at pairs (exit 1)"
    # a failed run is not "finished": the next invocation runs it again (a fetch may have failed in passing)
    assert regress.finished(tmp_path, "TS02", "none") is None
    calls = []
    monkeypatch.setattr(regress.subprocess, "run", lambda cmd, **k: calls.append(cmd) or fake_run(cmd, **k))
    regress.run_one("TS02", "none", {"recording": "R", "audio": "a", "date": "2024-04-06"}, None, src, None,
                    None, tmp_path, tmp_path, tmp_path / "cache", "py", False)
    assert len(calls) == 1


def test_run_one_no_finalist_is_a_verdict(tmp_path, monkeypatch):
    """Step 5 with no finalist prints its VERDICT and writes no holdout.json: done, not failed."""
    def fake_run(cmd, cwd, env, stdout, stderr):
        stdout.write("===== extract 10:00:00\n===== holdout 10:05:00\n===== trace 10:06:00\n===== done 10:07:00\n")
        (regress.Path(env["WALK_DATA"]) / "R.holdout.log").write_text(
            "  search 1 (E1 + E2): 0 finalists\n" + regress.NO_FINALIST + "\n")
        return regress.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(regress.subprocess, "run", fake_run)
    src = write_recording(tmp_path / "c", "R")
    man = regress.run_one("TS02", "none", {"recording": "R", "audio": "a", "date": "2024-04-06"}, None, src, None,
                          None, tmp_path, tmp_path, tmp_path / "cache", "py", False)
    assert man["status"] == "done" and man["verdict"].startswith("not located: no candidate")
    m = regress.grade_run(man, {"lat": 1.0, "lon": 2.0, "rec_start_utc": 3.0, "heard": []}, None)
    assert m["n_finalists"] == 0 and "error_km" not in m
    assert regress.summary_pr_lines([m])[2].split()[2] == "0"
    # the same line followed by a crash is a failure
    log = tmp_path / "x.log"
    log.write_text(regress.NO_FINALIST + "\nTraceback (most recent call last):\n")
    assert regress.outcome(tmp_path / "nowork", log) is None


def test_force_repicks(tmp_path, monkeypatch):
    rec = write_recording(tmp_path / "picks", "TS04_v31")
    (rec / "stale.txt").write_text("old")
    c = {"recording": None, "pick": "TS04_v31", "audio": "test-suite/clips/TS04.flac", "date": "2024-04-06"}
    monkeypatch.setattr(regress.subprocess, "run", lambda *a, **k: pytest.fail("must not re-pick"))
    assert regress.repick("TS04", c, tmp_path, "py") == (rec, None)
    calls = []

    def fake_pick(cmd, cwd, env, stdout, stderr):
        calls.append(cmd)
        write_recording(regress.Path(env["REC_ROOT"]), "TS04_v31")
        return regress.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(regress.subprocess, "run", fake_pick)
    assert regress.repick("TS04", c, tmp_path, "py", force=True) == (rec, None)
    assert len(calls) == 1 and not (rec / "stale.txt").exists()


@needs_dev_picks
def test_main_end_to_end_with_run_sh_stood_in(tmp_path, monkeypatch):
    """The whole harness on the committed TS02 pick: prepare and run.sh stood in, grading from a made-up truth."""
    real_run = regress.subprocess.run

    def fake_run(cmd, cwd=None, env=None, stdout=None, stderr=None, **kw):
        if cmd[0] != "bash":                                            # golden.py's git calls
            return real_run(cmd, cwd=cwd, env=env, stdout=stdout, stderr=stderr, **kw)
        work = regress.Path(env["WALK_DATA"]) / "us" / cmd[2]
        cfg = json.loads((regress.Path(env["REC_ROOT"]) / cmd[2] / "config.json").read_text())
        verdict = "located" if "clock" in cfg else "ambiguous: 2 candidates have the same hold-out evidence"
        (work / "holdout.json").write_text(json.dumps({"verdict": verdict, "finalists": [0], "candidates": [
            {"hex1": "a1", "hex2": "b2", "lat": 40.0, "lon": -80.0, "rec_start_utc": 1000.0}],
            "expected_chance_others": 0.25}))
        (regress.Path(env["WALK_DATA"]) / f"{cmd[2]}.holdout.log").write_text(f"VERDICT: {verdict}\n")
        return regress.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(regress, "prepare_clip", lambda *a: (True, tmp_path / "prep.log"))
    monkeypatch.setattr(regress.subprocess, "run", fake_run)
    monkeypatch.setattr(regress, "region_icao", lambda data, date: ICAO)
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"TS02": {"lat": 40.0, "lon": -80.1, "rec_start_utc": 1001.0, "pair": ["a1", "b2"],
                                          "heard": [{"t": 1965.0, "type": "x", "v": 1, "d": 1}]}}))
    monkeypatch.setenv("DEV_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("DEV_TRUTH", str(truth))
    monkeypatch.setenv("WALK_DATA", str(tmp_path / "data"))
    assert regress.main(["--clips", "TS02", "--modes", "none,tau3"]) == 0
    out = tmp_path / "out"
    m = json.loads((out / "metrics.json").read_text())
    assert m["graded"] and [r["mode"] for r in m["runs"]] == ["none", "tau3"]
    assert m["runs"][1]["verdict"] == "located" and m["runs"][1]["error_km"] == pytest.approx(8.5, abs=0.1)
    assert m["runs"][1]["clock_err_s"] == -1.0 and m["runs"][1]["picker"]["recall"] == 1.0
    g = json.loads((out / "golden.json").read_text())
    assert sorted(g["runs"]) == ["TS02/none", "TS02/tau3"]
    assert g["runs"]["TS02/tau3"]["verdict"] == "VERDICT: located"
    s = (out / "summary.txt").read_text()
    assert "TS02" in s and "a1" not in s and "-80" not in s


@needs_dev_picks
def test_without_truth_a_finished_clip_is_not_prepared_again(tmp_path, monkeypatch):
    """Clock modes stay skipped without DEV_TRUTH: they count as finished, so prepare.py does not run again."""
    real_run = regress.subprocess.run

    def fake_run(cmd, cwd=None, env=None, stdout=None, stderr=None, **kw):
        if cmd[0] != "bash":
            return real_run(cmd, cwd=cwd, env=env, stdout=stdout, stderr=stderr, **kw)
        (regress.Path(env["WALK_DATA"]) / "us" / cmd[2] / "holdout.json").write_text(json.dumps(
            {"verdict": "located", "finalists": [0], "candidates": [{"lat": 1.0, "lon": 2.0, "rec_start_utc": 3}]}))
        return regress.subprocess.CompletedProcess(cmd, 0)

    preps = []
    monkeypatch.setattr(regress, "prepare_clip", lambda *a: preps.append(a) or (True, tmp_path / "p.log"))
    monkeypatch.setattr(regress.subprocess, "run", fake_run)
    monkeypatch.setenv("DEV_OUT", str(tmp_path / "out"))
    monkeypatch.delenv("DEV_TRUTH", raising=False)
    monkeypatch.setenv("WALK_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("FLYLOC_DATA", raising=False)
    for _ in range(2):
        assert regress.main(["--clips", "TS02", "--modes", "none,tau3", "--no-golden"]) == 0
    assert len(preps) == 1
    assert "FLYLOC_DATA" not in regress.os.environ                    # the type-table check leaves it as it was
    assert (tmp_path / "out" / "summary_pr.txt").read_text().splitlines()[2].split()[:3] == ["TS02", "none", "1"]


# ---- v3.2 stage 5e: K/C runs from an inputs.json -----------------------------------------------------------------

T0 = 946728047.4                         # synthetic true start (2000-01-01, 47.4 s past a minute), never a clip's
DAY = "2000-01-01"


def _clip(date=DAY):
    return {"recording": "R", "audio": "test-suite/clips/TS02.flac", "date": date}


def _mode(name):
    return regress.load_clips()[1][name]


def _tag(env, mode=None):
    """The K/C tag folder name run.sh would use: modes.select_run over INPUTS with WALK_DATA's salt (mode None: the
    C run)."""
    return modes_py.select_run(modes_py.load(env["INPUTS"]), mode, salt=modes_py.kc_salt(env["WALK_DATA"]))["tag"]


def _result_k(folder, located=True, mode="C", verdict=None, lat=40.0, lon=-80.0, start=T0, row=None):
    """A result_k.json and evidence_k.json as kt_verdict.py and kt_evidence.py write them (the keys regress reads)."""
    folder.mkdir(parents=True, exist_ok=True)
    ans = {"lat": lat, "lon": lon, "rec_start_utc": start, "window": 0, "p_luck": 0.001, "evidence": 3.0,
           "members": 1}
    v = verdict or ("located (given time); mode A: located" if located else
                    "ambiguous: x (mode A's verdict); the given time is not supported (the offset scan peaks at "
                    "+3597 s, outside +-63 s); best offset +3597 s (offset scan)")
    res = {"mode": mode, "verdict": v, "row": row or (1 if located else 4), "located": ans if located else None,
           "kc_answer": ans, "kc_verdict": "located", "best_p_luck": 0.001, "e_others": 0.04,
           "scan": {"flagged": not located, "best_offset": 0.0 if located else 3597.0},
           "mode_a": {"ran": True, "verdict": "located", "answer": None}}
    (folder / "result_k.json").write_text(json.dumps(res))
    (folder / "evidence_k.json").write_text(json.dumps({"answers": [{"answer": 0}, {"answer": 1}]}))
    return res


def _fake_run_sh(seen, located=True, at=(40.0, -80.0), clock=0.0, refuse=False, fail=False):
    """run.sh stood in for a K/C run: records what it was given, then writes a K/C folder's result."""
    def fake_run(cmd, cwd, env, stdout, stderr):
        rec = regress.Path(env["REC_ROOT"]) / cmd[2]
        seen.update(cmd=cmd, env=env, inputs=json.loads(regress.Path(env["INPUTS"]).read_text()),
                    cfgs={p.relative_to(rec).as_posix(): json.loads(p.read_text()) for p in regress.configs(rec)
                          if p.exists()},
                    salt=(regress.Path(env["WALK_DATA"]) / ".kc_salt").read_text())
        work = regress.Path(env["WALK_DATA"]) / "us" / cmd[2]
        seen["seeded"] = (work / "holdout.json").exists()
        if refuse:
            stdout.write("===== C-0123456789ab.pairs 10:00:00\nINPUTS: start_utc 946700000 (+- 3 s) is not on the "
                         "recording's ADS-B day 2000-01-01 (UTC): another date, or an epoch in ms?\n")
            return regress.subprocess.CompletedProcess(cmd, 1)
        mode = "C"                                                       # v3.3 PR-A: no K fallback
        if fail:
            stdout.write(f"===== {_tag(env, mode)}.pairs 10:00:00\nTraceback ...\n")
            return regress.subprocess.CompletedProcess(cmd, 1)
        work.mkdir(parents=True, exist_ok=True)
        (work / "holdout.json").write_text(json.dumps({"verdict": "located", "finalists": [0], "candidates": [
            {"lat": 1.0, "lon": 2.0, "rec_start_utc": 3.0}]}))                  # mode A (rewritten, as run.sh may)
        _result_k(work / _tag(env, mode), located=located, mode=mode, lat=at[0], lon=at[1], start=T0 + clock)
        stdout.write(f"===== mode {mode} done\n")
        return regress.subprocess.CompletedProcess(cmd, 0)
    return fake_run


def _kc(tmp_path, monkeypatch, mode, seen, src=None, c=None, start=None, dev_out=None, **kw):
    src = src or write_recording(tmp_path / "committed", "R", date=DAY)
    ms = _mode(mode)
    if start is None:
        start, off = regress.given_start(T0, ms)
    else:
        off = start - T0
    monkeypatch.setattr(regress.subprocess, "run", _fake_run_sh(seen, **kw))
    return regress.run_one("TS02", mode, c or _clip(), ms["tol_s"], src, None, start, dev_out or tmp_path / "out",
                           tmp_path / "data", tmp_path / "cache", "py", False, off, mspec=ms)


@pytest.mark.parametrize(("mode", "tol", "off", "kind"), [("k3", 3, 0.0, "C"), ("k15", 15, 10.0, "C"),
                                                          ("c60", 60, -47.4, "C")])   # v3.2.1: exact times by C
def test_inputs_json_for_k_and_c_never_in_config(tmp_path, monkeypatch, mode, tol, off, kind):
    seen = {}
    man = _kc(tmp_path, monkeypatch, mode, seen)
    rd = tmp_path / "out" / "runs" / "TS02" / mode
    assert seen["env"]["INPUTS"] == str(rd / "inputs.json")
    inp = modes_py.load(rd / "inputs.json")                             # modes.py's schema, as run.sh reads it
    assert inp["start_utc"] == pytest.approx(T0 + off) and inp["tol_s"] == tol and inp["alternatives"] == []
    assert set(seen["inputs"]) == {"start_utc", "tol_s", "source"} and "TS02" not in seen["inputs"]["source"]
    assert modes_py.select_run(inp, salt=b"x" * 16)["mode"] == kind
    for cfg in seen["cfgs"].values():                                   # never into config.json, and no clock
        assert not {"clock", "start_utc", "tol_s", "inputs"} & set(cfg)
    assert seen["cmd"][4] == DAY and "DEV_TRUTH" not in seen["env"]
    assert man["status"] == "done" and man["kind"] == kind and man["inputs"] is True
    assert man["given_offset_s"] == pytest.approx(off) and man["mode_a_from"] is None
    k = man["kc"][0]
    assert k["mode"] == kind and k["located"] is True and k["row"] == 1 and k["n_answers"] == 2
    assert "decoys" not in k and k["scan_flagged"] is False and k["a_ran"] is True
    assert k["verdict_a"] == "located" and man["verdict"].startswith("located (given time)")


def test_one_salt_per_dev_cache(tmp_path, monkeypatch):
    seen_a, seen_b = {}, {}
    _kc(tmp_path, monkeypatch, "k3", seen_a, dev_out=tmp_path / "outA")
    _kc(tmp_path, monkeypatch, "k3", seen_b, dev_out=tmp_path / "outB")
    salt = (tmp_path / "cache" / modes_py.SALT_FILE).read_text()
    assert len(salt.strip()) == 2 * modes_py.SALT_BYTES and seen_a["salt"] == seen_b["salt"] == salt
    walk_a = tmp_path / "outA" / "runs" / "TS02" / "k3" / "walk"
    assert not (walk_a / modes_py.SALT_FILE).is_symlink()             # a copy: no run can change the cache's
    ka = [p.name for p in regress.kc_folders(walk_a / "us" / "R")]
    kb = [p.name for p in regress.kc_folders(tmp_path / "outB" / "runs" / "TS02" / "k3" / "walk" / "us" / "R")]
    assert ka == kb and len(ka) == 1                                   # the same inputs, the same tag
    for out in ("outA", "outB"):                                       # the salt is in no harness output
        text = (tmp_path / out / "runs" / "TS02" / "k3" / "run.json").read_text()
        assert salt.strip() not in text


def _none_run(tmp_path, dev_out):
    """A finished mode A ("none") run of R in dev_out, with a report, step logs and an S2 search."""
    rd = dev_out / "runs" / "TS02" / "none"
    work = rd / "walk" / "us" / "R"
    (work / "S2").mkdir(parents=True)
    (work / "report" / "trace").mkdir(parents=True)
    (work / "report" / "trace" / "index.html").write_text("<html>")
    (work / "pairs.npz").write_bytes(b"pairs")
    (work / "S2" / "ranked.json").write_text("[]")
    (work / "holdout.json").write_text(json.dumps({"verdict": "located", "finalists": []}))
    (rd / "walk" / "R.holdout.log").write_text("VERDICT: located\n")
    (rd / "walk" / "R.extract.log").write_text("cached\n")
    (rd / "run.json").write_text(json.dumps({"clip": "TS02", "mode": "none", "name": "R", "dir": str(rd),
                                             "status": "done", "verdict": "located"}))
    return work


def test_mode_a_seeded_by_a_copy_of_the_none_run(tmp_path, monkeypatch):
    dev_out = tmp_path / "out"
    none_work = _none_run(tmp_path, dev_out)
    before = {p: p.read_bytes() for p in none_work.parent.rglob("*") if p.is_file()}
    seen = {}
    man = _kc(tmp_path, monkeypatch, "k3", seen, dev_out=dev_out)
    assert seen["seeded"] and man["mode_a_from"] == "none"
    walk = dev_out / "runs" / "TS02" / "k3" / "walk"
    work = walk / "us" / "R"
    assert (work / "pairs.npz").read_bytes() == b"pairs" and (work / "S2" / "ranked.json").exists()
    assert (walk / "R.holdout.log").exists() and (walk / "R.extract.log").exists()   # the reports read A's logs
    assert not (work / "report").exists()                               # rebuilt by run.sh
    assert (work / "pairs.npz").stat().st_ino != (none_work / "pairs.npz").stat().st_ino   # a copy, not a link
    (work / "pairs.npz").write_bytes(b"changed")                         # a later write in the K run's copy ...
    (walk / "R.extract.log").write_text("rewritten\n")
    assert {p: p.read_bytes() for p in none_work.parent.rglob("*") if p.is_file()} == before   # ... changes no file
    assert json.loads((none_work / "holdout.json").read_text())["finalists"] == []           # of the none run


def test_no_seed_without_a_done_none_run(tmp_path, monkeypatch):
    seen = {}
    assert _kc(tmp_path, monkeypatch, "k3", seen)["mode_a_from"] is None and not seen["seeded"]
    assert "WITH_A" not in seen["env"]                                  # v3.2.1: mode A is never rerun here


def test_with_a_is_stripped(monkeypatch):
    """v3.2.1: a stray WITH_A would make run.sh rerun mode A's steps 2-5 beside every K/C run."""
    monkeypatch.setenv("WITH_A", "1")
    assert "WITH_A" not in regress.clean_env({})


def test_kc_outcome_parses_result_k(tmp_path):
    f = tmp_path / "C-0123456789ab"
    _result_k(f, located=False)
    (f / "holdout.json").write_text(json.dumps({"finalists": [0, 1, 2]}))
    o = regress.kc_outcome(f)
    assert o == {"folder": "C-0123456789ab", "mode": "C", "verdict": o["verdict"], "row": 4, "located": False,
                 "kc_verdict": "located", "scan_flagged": True, "e_others": 0.04, "best_p_luck": 0.001,
                 "a_ran": True, "verdict_a": "located", "n_answers": 2, "n_finalists": 3}
    assert "lat" not in json.dumps(o) and str(T0) not in json.dumps(o)
    assert regress.kc_outcome(tmp_path / "K-0123456789ab") is None       # no result_k.json: no outcome
    assert regress.kc_folders(tmp_path) == [f]
    (tmp_path / "C-notatag").mkdir()
    assert regress.kc_folders(tmp_path) == [f]


def test_failed_kc_run_names_its_step_without_the_tag(tmp_path, monkeypatch):
    man = _kc(tmp_path, monkeypatch, "k3", {}, fail=True)
    assert man["status"] == "failed" and man["verdict"] == "failed at C-<tag>.pairs (exit 1)"
    assert regress.finished(tmp_path / "out", "TS02", "k3") is None     # run again next time


def test_refused_window_is_not_a_failure(tmp_path, monkeypatch):
    """A given start off the recording's ADS-B day (k3, the truth a day before the clip's date, as a wrong DEV_TRUTH
    or clips.json date would give): modes.day_check refuses it before run.sh, and the run is "refused" with the
    reason, the start's epoch blanked."""
    monkeypatch.setattr(regress.subprocess, "run", lambda *a, **k: pytest.fail("must not run"))
    t = 946692000.0 - 86400.0                                           # 1999-12-31T02:00:00 (synthetic)
    ms = _mode("k3")
    g, off = regress.given_start(t, ms)
    man = regress.run_one("TS02", "k3", _clip(), 3, write_recording(tmp_path / "c", "R", date=DAY), None, g,
                          tmp_path / "out", tmp_path / "data", tmp_path / "cache", "py", False, off, mspec=ms)
    assert man["status"] == "refused" and man["verdict"].startswith("refused: modes.day_check")
    assert "ADS-B day" in man["refused_detail"] and str(int(g)) not in man["refused_detail"]
    assert "<given>" in man["refused_detail"]
    assert regress.finished(tmp_path / "out", "TS02", "k3") is not None   # final: not run again
    m = regress.grade_run(man, {"lat": 40.0, "lon": -80.0, "rec_start_utc": t, "pair": [], "heard": []}, None)
    assert m["status"] == "refused" and "located" not in m
    assert "refused: modes.day_check" in regress.summary_pr_lines([m])[-1]


def test_refused_by_run_sh_is_read_from_its_log(tmp_path, monkeypatch):
    """run.sh's own refusal (common.kc_run) is read back from its log when regress's own check let the run through.
    (Until v3.3 this was a stopped pick's K fallback, which had no rec_len to check before run.sh; v3.3 PR-A parks K,
    so here modes.day_check is stood in to pass.)"""
    monkeypatch.setattr(regress.modes, "day_check", lambda *a, **k: None)
    seen = {}
    man = _kc(tmp_path, monkeypatch, "k3", seen, refuse=True)
    assert seen["cfgs"] and man["status"] == "refused" and "946700000" not in man["refused_detail"]


def test_refused_by_run_sh_plan_check_is_read_from_its_log(tmp_path, monkeypatch):
    """run.sh's own early check (modes.py plan --date, before mode A) is a refusal too, not a failure."""
    monkeypatch.setattr(regress.modes, "day_check", lambda *a, **k: None)
    src = write_recording(tmp_path / "committed", "R", date=DAY)

    def fake_run(cmd, cwd, env, stdout, stderr):
        stdout.write("inputs: start_utc 946700000 is not near the recording's date 2000-01-01 (UTC): another date, "
                     "or an epoch in ms?\n")
        return regress.subprocess.CompletedProcess(cmd, 2)

    monkeypatch.setattr(regress.subprocess, "run", fake_run)
    man = regress.run_one("TS04", "k3", _clip(), 3, src, None, T0, tmp_path / "out", tmp_path / "data",
                          tmp_path / "cache", "py", False, 0.0, mspec=_mode("k3"))
    assert man["status"] == "refused" and "946700000" not in man["refused_detail"]


@pytest.mark.parametrize(("mode", "located", "flagged"), [("k3", False, True), ("k3", True, False),
                                                          ("c60", True, False)])
def test_given_flagged_is_rows_2_and_4(tmp_path, monkeypatch, mode, located, flagged):
    """given_flagged is row 2 or 4 of kt_verdict.decide's table (the fixture's not-located result is row 4, "the
    given time is not supported"), with or without DEV_TRUTH; summary.txt shows it, summary_pr.txt does not."""
    man = _kc(tmp_path, monkeypatch, mode, {}, located=located)
    for truth in (None, {"lat": 40.0, "lon": -80.0, "rec_start_utc": T0, "pair": [], "heard": []}):
        m = regress.grade_run(man, truth, None)
        assert m["given_flagged"] is flagged and m["kc"][0]["given_flagged"] is flagged
    assert "flag" in regress.summary_kc_lines([m])[0].split()
    assert "flag" not in regress.summary_pr_kc_lines([m])[0].split()


@pytest.mark.parametrize(("mode", "tol", "off"), [("k3", 3, 0.0), ("k15", 15, 10.0), ("c60", 60, -47.4)])
def test_a_stopped_pick_is_stopped_for_every_kc_mode(tmp_path, monkeypatch, mode, tol, off):
    """v3.3 PR-A: on a stopped pick every K/C mode is "stopped" and run.sh is never run: C needs the picker's two
    fly-overs, and mode K, which ran here for tol_s <= 15 s until v3.3, is parked (PARKED_MODE_K.md)."""
    c = {"recording": None, "pick": "R", "audio": "test-suite/clips/TS04.flac", "date": DAY}
    monkeypatch.setattr(regress.subprocess, "run", lambda *a, **k: pytest.fail("must not run"))
    man = regress.run_one("TS04", mode, c, tol, None, "only 1 usable fly-over(s)", T0 + off, tmp_path / "out",
                          tmp_path / "data", tmp_path / "cache", "py", False, off, mspec=_mode(mode))
    assert man["status"] == "stopped" and man["kind"] == "C" and man["kc"] == []
    assert "mode C needs the picker's two fly-overs" in man["verdict"] and "mode K is parked" in man["verdict"]


def test_kc_primary_follows_the_folder_that_ran():
    """The run's own K/C folder: of its kind, else the one with a result, C first."""
    c, k = {"mode": "C", "verdict": "c"}, {"mode": "K", "verdict": "k"}
    assert regress.kc_primary({"kind": "K", "kc": [c, k]}) is k
    assert regress.kc_primary({"kind": "C", "kc": [k]}) is k
    assert regress.kc_primary({"kind": "K", "kc": [k, c]}) is k and regress.kc_primary({"kind": "X", "kc": [k, c]}) is c
    assert regress.kc_primary({"kind": "C", "kc": []}) is None


def test_kc_run_skipped_without_truth(tmp_path, monkeypatch):
    monkeypatch.setattr(regress.subprocess, "run", lambda *a, **k: pytest.fail("must not run"))
    man = regress.run_one("TS02", "k3", _clip(), 3, write_recording(tmp_path / "c", "R"), None, None,
                          tmp_path / "out", tmp_path / "data", tmp_path / "cache", "py", False, mspec=_mode("k3"))
    assert man["status"] == "skipped" and "DEV_TRUTH" in man["verdict"]
    assert not (tmp_path / "cache" / modes_py.SALT_FILE).exists()      # no salt made for a run that never ran


def test_grade_kc_errors_and_redacted_summaries(tmp_path, monkeypatch):
    man = _kc(tmp_path, monkeypatch, "k15", {}, at=(40.1, -80.0), clock=12.0)
    truth = {"lat": 40.0, "lon": -80.0, "rec_start_utc": T0, "pair": ["a1", "b2"], "heard": []}
    m = regress.grade_run(man, truth, None)
    d = regress.haversine_km(40.0, -80.0, 40.1, -80.0)
    assert m["error_km"] == pytest.approx(d) and m["located_error_km"] == pytest.approx(d)
    assert m["located_wrong"] is True and m["answer_clock_err_s"] == pytest.approx(12.0)
    assert m["kind"] == "C" and "true_pair" not in m                     # no region icao: no pair grading
    assert "lat" not in json.dumps(m) and "a1" not in json.dumps(m) and str(T0) not in json.dumps(m)
    full = "\n".join(regress.summary_lines([m]))
    assert "+12.0" in full                                               # the clock error: summary.txt only
    pr = regress.summary_pr_lines([m])
    assert pr[:2] == regress.summary_pr_lines([])                        # the mode A table, as before
    assert pr[2] == "" and pr[3].split()[:5] == ["clip", "mode", "K/C", "ans", "E[oth]"]
    assert pr[5].split()[:6] == ["TS02", "k15", "C", "2", "0.040", f"{d:.2f}"]
    assert "12" not in pr[5].split(f"{d:.2f}")[1]
    # a verdict's offsets in seconds are blanked in summary_pr.txt
    m2 = dict(m, verdict="ambiguous (mode A's verdict); the given time is not supported; best offset +3597 s")
    assert "+3597" not in "\n".join(regress.summary_pr_lines([m2])) and "<n> s" in regress.summary_pr_lines([m2])[5]


def test_c_run_grades_the_true_pair_in_its_folder(tmp_path, monkeypatch):
    man = _kc(tmp_path, monkeypatch, "c60", {})
    work = tmp_path / "out" / "runs" / "TS02" / "c60" / "walk" / "us" / "R"
    cdir = regress.kc_folders(work)[0]
    assert cdir.name.startswith("C-")
    sub = _work(tmp_path / "tmpc")                                       # steps 2-5's files, in the C folder
    for p in sub.iterdir():
        regress.shutil.copy(p, cdir / p.name)
    m = regress.grade_run(man, {"lat": 40.0, "lon": -80.0, "rec_start_utc": T0, "pair": ["a1", "b2"],
                                "heard": []}, ICAO)
    assert m["kind"] == "C" and m["true_pair"]["finalist"] is True and m["true_pair"]["fine_rank"] == 2


def test_list_shows_why_kc_modes_are_skipped(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEV_OUT", str(tmp_path / "out"))
    monkeypatch.delenv("DEV_TRUTH", raising=False)
    assert regress.main(["--list", "--clips", "TS02"]) == 0
    out = dict(ln.split(None, 2)[1:] if len(ln.split()) > 2 else (ln.split()[1], "") for ln in
               capsys.readouterr().out.splitlines())
    assert out["none"] == "" and all("DEV_TRUTH" in out[m] for m in out if m != "none")
    assert {"k3", "k15", "c60"} <= set(out)
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"TS02": {"lat": 1.0, "lon": 2.0, "rec_start_utc": T0}}))
    monkeypatch.setenv("DEV_TRUTH", str(truth))
    monkeypatch.setenv("WALK_DATA", str(tmp_path / "data"))
    assert regress.main(["--list", "--clips", "TS02", "--modes", "k3,c60"]) == 0
    assert [ln.split() for ln in capsys.readouterr().out.splitlines()] == [["TS02", "k3"], ["TS02", "c60"]]
    for gone in ("--wrong-time", "--wrong-date", "--fetch-days"):          # v3.2.1: removed (PLAN_v3.2-exact §5.5)
        with pytest.raises(SystemExit):
            regress.main(["--list", gone])


def test_default_modes_are_every_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEV_OUT", str(tmp_path / "out"))
    monkeypatch.delenv("DEV_TRUTH", raising=False)
    assert regress.main(["--list", "--clips", "TS02"]) == 0
    assert [ln.split()[1] for ln in capsys.readouterr().out.splitlines()] == ["none", "tau3", "tau15", "tau60", "k3",
                                                                               "k15", "c60"]
    assert regress.main(["--list", "--clips", "TS02", "--modes", "k3,none"]) == 0   # K/C after the none run
    assert [ln.split()[1] for ln in capsys.readouterr().out.splitlines()] == ["none", "k3"]


@needs_dev_picks
def test_main_end_to_end_with_a_k_run(tmp_path, monkeypatch):
    """none, then k3 seeded from it, then k15, with run.sh stood in; graded, summarised, hashed. v3.2.1: both are
    the exact route, C runs."""
    real_run = regress.subprocess.run
    calls = []

    def fake_run(cmd, cwd=None, env=None, stdout=None, stderr=None, **kw):
        if cmd[0] != "bash":                                            # golden.py's git calls
            return real_run(cmd, cwd=cwd, env=env, stdout=stdout, stderr=stderr, **kw)
        calls.append((cmd, "INPUTS" in env))
        work = regress.Path(env["WALK_DATA"]) / "us" / cmd[2]
        if "INPUTS" not in env:                                         # mode A ("none")
            np.savez(work / "pairs.npz", row_a=np.array([0]), row_b=np.array([1]))
            (work / "holdout.json").write_text(json.dumps({"verdict": "located", "finalists": [0], "candidates": [
                {"hex1": "a1", "hex2": "b2", "lat": 40.0, "lon": -80.0, "rec_start_utc": 1000.0}],
                "expected_chance_others": 0.25}))
            (regress.Path(env["WALK_DATA"]) / f"{cmd[2]}.holdout.log").write_text("VERDICT: located\n")
            return regress.subprocess.CompletedProcess(cmd, 0)
        assert (work / "holdout.json").exists()                         # mode A seeded from the none run
        inp = json.loads(regress.Path(env["INPUTS"]).read_text())
        late = abs(inp["start_utc"] - T0) > 3
        tag = _tag(env)
        _result_k(work / tag, located=not late, lat=40.0, lon=-80.1)
        (regress.Path(env["WALK_DATA"]) / f"{cmd[2]}.{tag}.verdict.log").write_text(
            f"VERDICT (C): {'not' if late else ''} located\n")
        return regress.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(regress, "prepare_clip", lambda *a: (True, tmp_path / "prep.log"))
    monkeypatch.setattr(regress.subprocess, "run", fake_run)
    monkeypatch.setattr(regress, "region_icao", lambda data, date: ICAO)
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"TS02": {"lat": 40.0, "lon": -80.0, "rec_start_utc": T0, "pair": ["a1", "b2"],
                                          "heard": []}}))
    monkeypatch.setenv("DEV_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("DEV_TRUTH", str(truth))
    monkeypatch.setenv("WALK_DATA", str(tmp_path / "data"))
    # a committed TS02 pick, with its date: the synthetic truth's day (the run refuses a start off the clip's day)
    clips, mdefs = regress.load_clips()
    monkeypatch.setattr(regress, "load_clips", lambda: (dict(clips, TS02=dict(clips["TS02"], date=DAY)), mdefs))
    assert regress.main(["--clips", "TS02", "--modes", "k3,none,k15"]) == 0
    assert [has for _, has in calls] == [False, True, True]
    out = tmp_path / "out"
    m = json.loads((out / "metrics.json").read_text())
    assert [r["mode"] for r in m["runs"]] == ["none", "k3", "k15"]
    k3, k15 = m["runs"][1], m["runs"][2]
    assert k3["status"] == "done" and k3["located"] is True and k3["mode_a_from"] == "none" and k3["kind"] == "C"
    assert k3["error_km"] == pytest.approx(regress.haversine_km(40.0, -80.0, 40.0, -80.1))
    assert k15["located"] is False and k15["given_offset_s"] == 10.0 and k15["kind"] == "C"
    pr = (out / "summary_pr.txt").read_text()
    assert "false located" not in pr and "k3" in pr and "-80" not in pr and "a1" not in pr
    salt = (tmp_path / "out" / "cache" / modes_py.SALT_FILE).read_text().strip()
    for f in ("metrics.json", "summary.txt", "summary_pr.txt", "golden.json"):
        assert salt not in (out / f).read_text()
    g = json.loads((out / "golden.json").read_text())
    assert sorted(g["runs"]) == ["TS02/k15", "TS02/k3", "TS02/none"]
    assert list(g["runs"]["TS02/k3"]["kc"]) == ["C-<tag>"] and "kc" not in g["runs"]["TS02/none"]
    assert "kc_salt" in g["env"]["inputs"]
    assert g["runs"]["TS02/k3"]["files"] == g["runs"]["TS02/none"]["files"]   # the seeded mode A hashes alike



def test_mode_a_and_clock_runs_are_as_before(tmp_path, monkeypatch):
    """Stage 5e changes nothing of a run without INPUTS: run.json has v3.1's keys only, no INPUTS reaches run.sh, no
    salt is made, metrics and both summaries keep their one table."""
    seen = {}

    def fake_run(cmd, cwd, env, stdout, stderr):
        seen["env"] = env
        (regress.Path(env["WALK_DATA"]) / "us" / "R" / "holdout.json").write_text(json.dumps(
            {"verdict": "located", "finalists": [0], "candidates": [{"lat": 1.0, "lon": 2.0, "rec_start_utc": 3.0}]}))
        return regress.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(regress.subprocess, "run", fake_run)
    monkeypatch.setenv("INPUTS", "/somewhere/inputs.json")
    src = write_recording(tmp_path / "c", "R")
    mans = [regress.run_one("TS02", m, {"recording": "R", "audio": "a", "date": "2024-04-06"}, tol, src, None,
                            946728000.5 if tol else None, tmp_path, tmp_path, tmp_path / "cache", "py", False,
                            0.0 if tol else None, mspec=_mode(m)) for m, tol in (("none", None), ("tau3", 3))]
    for man in mans:
        assert set(man) == {"clip", "mode", "tol_s", "name", "dir", "date", "audio", "data", "cache", "python",
                            "spec", "status", "verdict", "seconds", "reports_ok", "given_offset_s"}
    assert "INPUTS" not in seen["env"] and not (tmp_path / "cache" / modes_py.SALT_FILE).exists()
    ms = [regress.grade_run(man, None, None) for man in mans]
    assert not any("inputs" in m or "kc" in m for m in ms)
    assert len(regress.summary_pr_lines(ms)) == 4 and len(regress.summary_lines(ms)) == 4


# ---- (fit - truth) / sigma (PLAN_v3.2 PR-5: a check, never a setting; 5d review) -----------------------------------

def test_fit_pulls_match_by_hold_tol_and_divide_by_sigma():
    fits = [("E1", {"t_cpa_rx": 100.0, "v": 62.0, "d": 1100.0, "n_eff": 30.0,
                    "sigma": {"t_cpa_rx": 0.5, "v": 1.0, "d": 50.0}}),
            ("E2", {"t_cpa_rx": 400.0, "v": 50.0, "d": 900.0, "sigma": {"t_cpa_rx": 0.5, "v": float("nan"), "d": 0.0}}),
            ("c9", {"t_cpa_rx": 900.0, "v": 50.0, "d": 900.0, "sigma": {"t_cpa_rx": 1, "v": 1, "d": 1}})]
    heard = [{"t": 101.0, "v": 60.0, "d": 1000.0}, {"t": 410.0, "v": 55.0}, {"t": 2000.0, "v": 1.0, "d": 1.0}]
    rows = regress.fit_pulls(fits, heard)
    assert [r["fit"] for r in rows] == ["E1", "E2"]                       # c9: no heard pass within HOLD_TOL
    assert rows[0]["v"] == pytest.approx(2.0) and rows[0]["d"] == pytest.approx(2.0)
    assert rows[0]["t"] == pytest.approx(-2.0)
    assert rows[1]["v"] is None and rows[1]["d"] is None                    # no finite sigma / no truth value
    sm = regress.pull_summary(rows)
    assert sm["v"] == {"n": 1, "median_abs": pytest.approx(2.0), "share_beyond_3": 0.0}
    assert sm["t"]["n"] == 2
    lines = regress.pull_lines([{"clip": "X", "mode": "none", "pulls": {"picker": {"summary": sm}}}])
    assert len(lines) == 3 and "picker" in lines[2] and "E1" not in "\n".join(lines)   # aggregates only


def test_measured_fit_dicts_read_ks_usable_rows(tmp_path):
    (tmp_path / "measure").mkdir()
    rows = [{"tag": "c1", "status": "measured", "fit": {"v": 1}}, {"tag": "c2", "status": "replaced", "fit": {"v": 2}},
            {"tag": "c2+c3", "status": "merged", "fit": {"v": 3}}, {"tag": "c4", "status": "failed"}]
    (tmp_path / "measure" / "measure_k.json").write_text(json.dumps({"rows": rows}))
    assert [t for t, _ in regress.measured_fit_dicts(tmp_path)] == ["c1", "c2+c3"]
    assert regress.measured_fit_dicts(tmp_path / "none") == []


def test_grading_refuses_a_kc_result_made_under_another_pass_test(tmp_path):
    """v3.2 PR-5f: regress does not repeat a finished run, so a DEV_OUT reused under another KC_PASS_TEST is refused
    at grading; a result_k.json without the key takes its evidence's mode (heard when that has none either)."""
    w = tmp_path / "C-abc"
    w.mkdir()
    res = w / "result_k.json"
    res.write_text(json.dumps({"verdict": "located", "pass_test": "pass"}))
    regress.kc_pass_test_of(res, {"verdict": "located"}, {"KC_PASS_TEST": "pass"})
    with pytest.raises(SystemExit, match="made with KC_PASS_TEST='pass', this run's is 'heard'"):
        regress.kc_pass_test_of(res, {"verdict": "located"}, {})
    res.write_text(json.dumps({"verdict": "located"}))
    regress.kc_pass_test_of(res, {"verdict": "located"}, {})
    (w / "evidence_k.json").write_text(json.dumps({"pass_test": "off"}))
    with pytest.raises(SystemExit, match="KC_PASS_TEST='off'"):
        regress.kc_pass_test_of(res, {"verdict": "located"}, {"KC_PASS_TEST": "heard"})
    regress.kc_pass_test_of(tmp_path / "none" / "result_k.json", {}, {"KC_PASS_TEST": "pass"})   # no result: no check
