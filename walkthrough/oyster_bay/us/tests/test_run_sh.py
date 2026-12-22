"""run.sh with a stand-in interpreter: it honours PYTHON and REC_ROOT and calls the steps as before."""
import json
import os
import shutil
import subprocess

import pytest
from conftest import US, write_recording

FAKE = """#!/bin/bash
# stands in for python: records each call; '-c' prints a search's events as run.sh expects
echo "$RECORDING|$ANSWER_KEY|$*" >> "$FAKE_LOG"
[ "$1" = "-c" ] && echo "E1 + H1"
exit 0
"""


@pytest.fixture
def fake(tmp_path):
    py = tmp_path / "fakepy"
    py.write_text(FAKE)
    py.chmod(0o755)
    return py


def _run(tmp_path, fake, env_extra, cwd=None):
    log = tmp_path / "calls.log"
    env = {k: v for k, v in os.environ.items() if k not in ("ANSWER_KEY", "REC_ROOT", "RECORDING")}
    env.update(WALK_DATA=str(tmp_path / "walk"), PYTHON=str(fake), FAKE_LOG=str(log), **env_extra)
    (tmp_path / "walk").mkdir(exist_ok=True)
    r = subprocess.run(["bash", str(US / "run.sh"), "R", "audio.flac", "2024-04-06"], env=env, cwd=cwd or tmp_path,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return [ln.split("|") for ln in log.read_text().splitlines()], r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_run_sh_reads_the_recording_from_rec_root(tmp_path, fake):
    rec = write_recording(tmp_path / "recs", "R")
    (rec / "S2").mkdir()
    (rec / "S2" / "config.json").write_text(json.dumps({"name": "R/S2", "events": ["../E1.json", "../H1.json"]}))
    calls, out = _run(tmp_path, fake, {"REC_ROOT": "recs", "ANSWER_KEY": str(tmp_path / "missing.json")})
    steps = [c[2].split()[1] if c[2].startswith("-u ") else c[2].split()[0] for c in calls]
    assert steps == ["step1_extract.py", "step2_pairs.py", "step3_quiet.py", "step4_score.py",       # no pick:
                     "-c", "step2_pairs.py", "step3_quiet.py", "step4_score.py",                     # config exists
                     "step5_holdout.py", "trace_report.py", "slides.py"]
    recs = [c[0] for c in calls]
    assert recs[:4] == [str(rec)] * 4                       # a relative REC_ROOT is taken from the caller's folder
    assert recs[5:8] == [str(rec / "S2")] * 3 and recs[8] == str(rec)
    assert all(c[1] == str(tmp_path / "missing.json") for c in calls)
    assert f"--key {tmp_path / 'missing.json'}" in calls[-1][2]
    assert "search S2: E1 + H1" in out


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_run_sh_default_recordings_folder(tmp_path, fake):
    calls, _ = _run(tmp_path, fake, {})
    # recordings/R does not exist under us/: the picker is called first, with the default folder
    assert calls[0][0] == str(US / "recordings" / "R") and "pick_events.py audio.flac --name R" in calls[0][2]
    assert "--key" not in calls[-1][2]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_run_sh_times_every_step_beside_the_logs(tmp_path, fake):
    """v3.3 PR-E1: every step run() runs gets a row in $WALK_DATA/NAME.timing.tsv (run id, step, seconds, status),
    outside the work folder that dev/golden.py hashes, and the table for this run is printed at exit. A second run
    appends rows under its own run id."""
    rec = write_recording(tmp_path / "recs", "R")
    _, out = _run(tmp_path, fake, {"REC_ROOT": "recs"})
    tsv = tmp_path / "walk" / "R.timing.tsv"
    rows = [ln.split("\t") for ln in tsv.read_text().splitlines()]
    assert [r[1] for r in rows] == ["extract", "pairs", "quiet", "score", "holdout", "trace", "slides"]
    assert len({r[0] for r in rows}) == 1 and all(r[2].isdigit() and r[3] == "ok" for r in rows)
    assert not (tmp_path / "walk" / "us" / "R" / "R.timing.tsv").exists() and rec.is_dir()
    assert "===== timing (s; this run's rows in" in out
    for label in ("steps", "steps without the ADS-B download", "run.sh wall clock"):
        assert any(ln.split()[:-1] == label.split() for ln in out.splitlines()), label
    _run(tmp_path, fake, {"REC_ROOT": "recs"})
    assert len({ln.split("\t")[0] for ln in tsv.read_text().splitlines()}) in (1, 2)   # 2 unless the same second
    assert len(tsv.read_text().splitlines()) == 14


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_failed_step_is_timed_as_failed(tmp_path):
    """v3.3 PR-E1: a step that fails gets a "failed" row, and the table is still printed (run.sh exits 1)."""
    py = tmp_path / "failpy"
    py.write_text('#!/bin/bash\n[ "$2" = step2_pairs.py ] && { echo boom; exit 1; }\nexit 0\n')
    py.chmod(0o755)
    write_recording(tmp_path / "recs", "R")
    env = {k: v for k, v in os.environ.items() if k not in ("ANSWER_KEY", "REC_ROOT", "RECORDING")}
    env.update(WALK_DATA=str(tmp_path / "walk"), PYTHON=str(py), REC_ROOT=str(tmp_path / "recs"))
    (tmp_path / "walk").mkdir()
    r = subprocess.run(["bash", str(US / "run.sh"), "R", "audio.flac", "2024-04-06"], env=env, cwd=tmp_path,
                       capture_output=True, text=True)
    assert r.returncode == 1 and "boom" in r.stdout
    rows = [ln.split("\t")[1:] for ln in (tmp_path / "walk" / "R.timing.tsv").read_text().splitlines()]
    assert [(s, st) for s, _, st in rows] == [("extract", "ok"), ("pairs", "failed")]
    assert "===== timing" in r.stdout


def test_step1_adds_its_download_and_extract_split(tmp_path):
    """v3.3 PR-E1: step 1 appends its download and extract seconds as "part" rows when run.sh set RUN_TIMING and
    RUN_ID, and nothing when run by hand."""
    import step1_extract
    tsv = tmp_path / "t.tsv"
    step1_extract.timing_rows([("extract.download", 12.4), ("extract.extract", 3.6)],
                              {"RUN_TIMING": str(tsv), "RUN_ID": "20261212T000000Z"})
    assert tsv.read_text().splitlines() == ["20261212T000000Z\textract.download\t12\tpart",
                                            "20261212T000000Z\textract.extract\t4\tpart"]
    step1_extract.timing_rows([("extract.download", 1.0)], {})
    assert len(tsv.read_text().splitlines()) == 2
