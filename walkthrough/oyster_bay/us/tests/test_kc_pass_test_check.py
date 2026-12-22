"""v3.2 PR-5f: run.sh's check before each K/C run (modes.check_pass_test, `modes.py passtest FOLDER`). run.sh skips
kt_evidence.py where evidence_k.json exists, so a K/C folder made under another KC_PASS_TEST would keep its old
evidence, and a verdict and reports made from it: the check refuses it, naming the current mode, the recorded one(s)
and the files to delete. kt_verdict.py records the mode in result_k.json. v3.2.1: no decoy folders (a D<kk>/ is not
read). run.sh itself is tested with a stand-in interpreter in test_run_sh_modes.py."""
import json
import os
import subprocess
import sys

import kt_verdict as kv
import pytest
from conftest import US

import common

import modes


def _folder(root, given=None, decoys=(), result=None, report=False):
    """A K/C folder: given / result is a "pass_test" value, "" for a file without the key (before PR-5f), None for no
    file. decoys: D<kk>/evidence_k.json files as a v3.2 folder had them (v3.2.1 never reads them)."""
    root.mkdir(parents=True, exist_ok=True)

    def put(path, v):
        if v is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"verdict": "located", **({"pass_test": v} if v else {})}))
    put(root / "evidence_k.json", given)
    for k, v in enumerate(decoys, 1):
        put(root / f"D{k:02d}" / "evidence_k.json", v)
    put(root / "result_k.json", result)
    if report:
        (root / "report" / "slides").mkdir(parents=True)
    return root


def _refusal(work, mode):
    with pytest.raises(SystemExit) as e:
        modes.check_pass_test(work, mode)
    return str(e.value)


def test_a_heard_folder_passes_under_heard_with_and_without_the_key(tmp_path):
    for i, v in enumerate(("heard", "")):                       # "": a folder from before PR-5f, made by the heard test
        w = _folder(tmp_path / f"K{i}", given=v, result=v, report=True)
        assert modes.check_pass_test(w, "heard") is None
        assert modes.check_pass_test(w, environ={}) is None    # settings.py's default
        assert modes.check_pass_test(w, environ={"KC_PASS_TEST": ""}) is None   # empty is unset, as in common.py
    assert modes.check_pass_test(tmp_path / "new", "pass") is None             # no folder yet: nothing to check
    assert modes.check_pass_test(_folder(tmp_path / "empty"), "off") is None   # a folder with no such file


@pytest.mark.parametrize("mode", ["pass", "off"])
@pytest.mark.parametrize("key", ["heard", ""])
def test_a_heard_folder_is_refused_under_pass_or_off_naming_the_files(tmp_path, mode, key):
    w = _folder(tmp_path / "K", given=key, result=key, report=True)
    msg = _refusal(w, mode)
    assert msg.startswith(f"run.sh: KC_PASS_TEST is {mode!r} but {w} holds heard/pass evidence made with 'heard' in "
                          "evidence_k.json, result_k.json (")
    files = [ln.strip() for ln in msg.splitlines()[1:-1]]
    assert files == [f"{w}/evidence_k.json", f"{w}/result_k.json", f"{w}/report/"]
    assert msg.splitlines()[-1] == "then run again"
    assert modes.check_pass_test(w, environ={"KC_PASS_TEST": "heard"}) is None
    with pytest.raises(SystemExit, match=f"KC_PASS_TEST is {mode!r}"):
        modes.check_pass_test(w, environ={"KC_PASS_TEST": f" {mode} "})


def test_a_partly_finished_folder_is_refused_too(tmp_path):
    """Only the evidence (no verdict, no report yet): that file alone is named."""
    w = _folder(tmp_path / "C", given="heard")
    msg = _refusal(w, "pass")
    assert "made with 'heard' in evidence_k.json (" in msg
    assert [ln.strip() for ln in msg.splitlines()[1:-1]] == [f"{w}/evidence_k.json"]


def test_a_mixed_folder_is_refused_naming_only_the_files_that_differ(tmp_path):
    w = _folder(tmp_path / "K", given="pass", result="off", report=True)
    msg = _refusal(w, "pass")
    assert "made with 'off' in result_k.json (" in msg
    assert [ln.strip() for ln in msg.splitlines()[1:-1]] == [f"{w}/result_k.json", f"{w}/report/"]
    msg = _refusal(w, "heard")
    assert "made with 'pass' in evidence_k.json and 'off' in result_k.json" in msg


def test_result_k_alone_disagreeing_is_refused(tmp_path):
    """Every evidence file redone under pass, result_k.json kept from heard: it and the report are named."""
    w = _folder(tmp_path / "K", given="pass", result="heard", report=True)
    msg = _refusal(w, "pass")
    assert "made with 'heard' in result_k.json (" in msg
    assert [ln.strip() for ln in msg.splitlines()[1:-1]] == [f"{w}/result_k.json", f"{w}/report/"]
    # a verdict without the key takes the given evidence's mode (kt_verdict wrote it only when the two matched): a
    # pass folder finished before result_k.json recorded the key passes under pass, and is refused under heard
    w = _folder(tmp_path / "K2", given="pass", result="")
    assert modes.recorded_pass_tests(w)[w / "result_k.json"] == "pass"
    assert modes.check_pass_test(w, "pass") is None
    assert "made with 'pass' in evidence_k.json, result_k.json" in _refusal(w, "heard")
    w = _folder(tmp_path / "K3", result="")                                          # no evidence left: heard
    assert modes.recorded_pass_tests(w) == {w / "result_k.json": "heard"}


def test_search_and_other_folders_are_not_read(tmp_path):
    """A C folder's S<k>/ holds steps 2-4's files only (run.sh runs kt_evidence.py and kt_verdict.py at the tag
    folder): it is not read, nor any other subfolder (a v3.2 decoy's D<kk>/ included: v3.2.1 has no decoys)."""
    w = _folder(tmp_path / "C", given="pass", decoys=["heard"], result="pass")
    for sub in ("S2", "D01/S2", "Dx", "report"):
        (w / sub).mkdir(parents=True, exist_ok=True)
        (w / sub / "evidence_k.json").write_text(json.dumps({"pass_test": "heard"}))
    assert list(modes.recorded_pass_tests(w).values()) == ["pass"] * 2
    assert modes.check_pass_test(w, "pass") is None


def test_an_unreadable_file_or_a_bad_mode_is_refused(tmp_path):
    w = _folder(tmp_path / "K")
    (w / "evidence_k.json").write_text("{trunc")
    with pytest.raises(SystemExit, match=r"evidence_k\.json cannot be read"):
        modes.check_pass_test(w, "heard")
    with pytest.raises(SystemExit, match="KC_PASS_TEST='heard2': use one of heard, pass, off"):
        modes.check_pass_test(tmp_path / "none", environ={"KC_PASS_TEST": "heard2"})


def test_the_mode_is_common_pys_and_its_validation_kt_evidences():
    import kt_evidence as ke
    assert modes.kc_pass_test() == common.KC_PASS_TEST == "heard"
    assert modes.kc_pass_test({"KC_PASS_TEST": " off "}) == "off"
    assert modes.kc_pass_test({"KC_PASS_TEST": ""}) == "heard"
    assert modes.PASS_TEST_MODES == ("heard", "pass", "off")
    with pytest.raises(SystemExit) as a:
        ke.pass_test_mode("x")
    with pytest.raises(SystemExit) as b:
        modes.pass_test_mode("x")
    assert str(a.value) == str(b.value) == "KC_PASS_TEST='x': use one of heard, pass, off"


def test_the_command_line_is_silent_or_refuses_with_exit_1(tmp_path):
    w = _folder(tmp_path / "K", given="heard", result="heard")
    env = {k: v for k, v in os.environ.items() if k != "KC_PASS_TEST"}
    r = subprocess.run([sys.executable, "modes.py", "passtest", str(w)], cwd=US, env=env, capture_output=True,
                       text=True)
    assert (r.returncode, r.stdout, r.stderr) == (0, "", "")
    r = subprocess.run([sys.executable, "modes.py", "passtest", str(w)], cwd=US, env=dict(env, KC_PASS_TEST="pass"),
                       capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout == ""
    assert r.stderr.startswith("run.sh: KC_PASS_TEST is 'pass' but ") and f"  {w}/result_k.json\n" in r.stderr


def _verdict_folder(work, mode):
    """The run's evidence (nothing to test: p_luck 1), as kt_evidence.py writes it."""
    ev = {"answers": [], "best": None, "best_p_luck": 1.0, "e_others": 0.0, "verdict": "not located", "scan": None}
    if mode:
        ev["pass_test"] = mode
    work.mkdir(parents=True)
    (work / "evidence_k.json").write_text(json.dumps(ev))


@pytest.mark.parametrize("mode,recorded", [("pass", "pass"), ("heard", "heard"), ("", "heard")])
def test_kt_verdict_records_the_evidences_mode_in_result_k(tmp_path, monkeypatch, capsys, mode, recorded):
    work = tmp_path / "C-abc"
    _verdict_folder(work, mode)
    run = {"mode": "C", "tag": "C-abc", "windows": [{"label": "given", "offset_s": 0.0, "tol": 60.0, "start": 0.0}]}
    monkeypatch.setattr(kv, "RUN", run)
    monkeypatch.setattr(kv, "WORK", work)
    monkeypatch.setattr(kv, "WORK_A", tmp_path)                 # no holdout.json: mode A has no result
    monkeypatch.setattr(kv, "KC_PASS_TEST", recorded)
    kv.main([])
    res = json.loads((work / "result_k.json").read_text())
    assert res["pass_test"] == recorded and res["row"] == 3
    ev = json.loads((work / "evidence_k.json").read_text())
    want = kv.decide("C", ev, None, 60.0)
    assert set(res) == set(want) | {"run", "pass_test"}       # one key more, the rest as before
    assert {k: res[k] for k in want} == json.loads(json.dumps(want, default=float))
    assert "VERDICT (C): " in capsys.readouterr().out
    assert modes.check_pass_test(work, recorded) is None
    other = "off" if recorded != "off" else "heard"
    with pytest.raises(SystemExit, match=f"made with {recorded!r} in evidence_k.json, result_k.json"):
        modes.check_pass_test(work, other)
    monkeypatch.setattr(kv, "KC_PASS_TEST", other)              # the verdict refuses evidence of another mode too
    with pytest.raises(SystemExit, match=f"KC_PASS_TEST is {other!r} but the run's evidence was made with "
                                         f"{recorded!r}"):
        kv.main([])
