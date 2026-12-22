"""./locate: how each kind of start time reaches run.sh, and the result line it ends with. run.sh is stood in."""
import importlib.machinery
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
from conftest import REPO

START = "2024-04-06T15:42:50"


@pytest.fixture
def locate(monkeypatch, tmp_path):
    loader = importlib.machinery.SourceFileLoader("locate_cli", str(REPO / "locate"))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("locate_cli", loader))
    loader.exec_module(mod)
    monkeypatch.setattr(mod, "tools", lambda data: None)
    audio = tmp_path / "clip.flac"
    audio.write_bytes(b"sound")
    data = tmp_path / "data"

    def go(*args, result=None):
        """./locate clip.flac DATE args; returns (exit code, run.sh's arguments, its environment)."""
        seen = {}

        def run(cmd, env, cwd):
            seen.update(cmd=cmd, env=env)
            folder = data / "us" / cmd[2]
            if env.get("INPUTS"):
                folder /= mod.modes.plan(mod.modes.load(env["INPUTS"]), salt=mod.modes.kc_salt(data))["runs"][0]["tag"]
            folder.mkdir(parents=True, exist_ok=True)
            for f, obj in (result or {}).items():
                (folder / f).write_text(json.dumps(obj))
            return subprocess.CompletedProcess(cmd, 0)
        monkeypatch.setattr(mod.subprocess, "run", run)
        monkeypatch.setattr("sys.argv", ["locate", str(audio), "2024-04-06", "--data", str(data), *args])
        monkeypatch.setenv("START_UTC", "1999-01-01T00:00:00")            # a stray setting never reaches the run
        with pytest.raises(SystemExit) as e:
            mod.main()
        return e.value.code, seen["cmd"], seen["env"]
    return go


STOPPED = {"stopped.json": {"verdict": "not located: x (y)", "reason": "x", "detail": "y"}}


def test_no_start_time(locate, capsys):
    code, _, env = locate(result=STOPPED)
    assert code == 0 and "START_UTC" not in env and "INPUTS" not in env
    assert env["PICK_WORK"] == str(Path(env["WALK_DATA"]) / "work")          # a new copy of the code finds the picks
    assert capsys.readouterr().out.rstrip().endswith("RESULT: not located: x (y)")


@pytest.mark.parametrize("tol", [None, "0", "15", "3600"])
def test_a_start_within_an_hour_is_searched_by_mode_c(locate, capsys, tol):
    found = {"verdict": "located (given time)", "located": {"lat": 40.0, "lon": -75.0, "rec_start_utc": 1712418170.0}}
    _, _, env = locate("--start", START, *(["--tol", tol] if tol else []), result={"result_k.json": found})
    inp = json.loads(Path(env["INPUTS"]).read_text())
    assert inp == {"start_utc": START, "tol_s": float(tol or 15)} and "START_UTC" not in env and "WITH_A" not in env
    assert "RESULT: located: 40.00000, -75.00000, recording started 2024-04-06 15:42:50" in capsys.readouterr().out


def test_a_start_off_by_more_than_an_hour_limits_the_search_to_its_window(locate, capsys):
    """Until v3.3 such a start was ignored and the whole day searched."""
    _, plain, _ = locate(result=STOPPED)
    _, cmd, env = locate("--start", START, "--tol", "7200", result=STOPPED)
    assert env["START_UTC"] == START and env["CLOCK_TOL"] == "7200" and "INPUTS" not in env
    assert cmd[2].startswith(plain[2] + "_w") and cmd[2] != plain[2]                # never the no-start run's files
    assert locate("--start", START, "--tol", "7300", result=STOPPED)[1][2] not in (cmd[2], plain[2])
    assert "RESULT: not located: x (y)" in capsys.readouterr().out


def test_a_run_that_did_not_finish_has_no_result(locate, capsys):
    locate()
    assert "RESULT: no result: the run did not finish" in capsys.readouterr().out
