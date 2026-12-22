"""v3.3: dev/pick_runs.py, this checkout's picker on every dev clip into a folder outside the repository, then
dev/pick_metric.py: here with a stand-in interpreter for pick_events.py (no audio decode, no afg)."""
import json
import subprocess
import sys

import pick_runs
from conftest import US, write_recording

FAKE = """#!/bin/bash
# stands in for python running pick_events.py: $3 audio, $5 name; REC_ROOT from the environment
name=$5
if [ "$name" = A ]; then
    mkdir -p "$REC_ROOT/A"
    echo '{"name": "A", "flyovers": [{"name": "E1", "t": 100.0}, {"name": "E2", "t": 300.0}]}' \
        > "$REC_ROOT/A/config.json"
    echo "wrote $REC_ROOT/A/config.json"; exit 0
fi
echo "only 1 usable fly-over(s): the search needs two"; exit 1
"""


def test_clip_list_leaves_out_the_hand_picked_recording():
    clips = {"oyster_bay": {"audio": "a.webm", "date": "d", "recording": "oyster_bay"},
             "oyster_bay_auto": {"audio": "a.webm", "date": "d", "recording": "oyster_bay_auto"},
             "TS01": {"audio": "t.flac", "date": "d", "pick": "TS01_v31"}}
    items = pick_runs.clip_list(clips, extra=["cabin=/x/c.wav@2026-11-28"])
    assert [(c, n, d) for c, n, _, d, _ in items] == [("oyster_bay_auto", "oyster_bay_auto", "d"),
                                                      ("TS01", "TS01_v31", "d"), ("cabin", "cabin", "2026-11-28")]
    assert items[1][4] is None and items[0][4] == US / "recordings" / "oyster_bay_auto"
    assert pick_runs.clip_list(clips, only=set()) == [] and len(pick_runs.clip_list(clips, only={"TS01"})) == 1


def test_same_fly_overs_in_any_order_to_a_tenth_of_a_second(tmp_path):
    a = write_recording(tmp_path / "a", "R")                       # v3: flyovers in time order
    b = write_recording(tmp_path / "b", "R", form="v2")            # v2: events, then hold-outs
    assert pick_runs.same_as_committed(a, b) is True and pick_runs.same_as_committed(a, None) is None
    cfg = json.loads((a / "config.json").read_text())
    cfg["flyovers"][0]["t"] += 0.2
    (a / "config.json").write_text(json.dumps(cfg))
    assert pick_runs.same_as_committed(a, b) is False


def test_pick_runs_records_each_clip_and_grades_what_it_can(tmp_path):
    py = tmp_path / "fakepy"
    py.write_text(FAKE)
    py.chmod(0o755)
    audio = tmp_path / "x.wav"
    audio.write_bytes(b"\0" * 2000)
    out = tmp_path / "out"
    cmd = [sys.executable, "dev/pick_runs.py", "--out", str(out), "--clips", "none", "--python", str(py),
           "--extra", f"A={audio}@2024-01-01", "--extra", f"B={audio}@2024-01-01"]
    r = subprocess.run(cmd, cwd=US, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    doc = json.loads((out / "picks.json").read_text())
    assert {c: e["status"] for c, e in doc["clips"].items()} == {"A": "picked", "B": "stopped"}
    assert "search needs two" in doc["clips"]["B"]["why"] and (out / "logs" / "A.pick.log").is_file()
    counts = json.loads((out / "counts.json").read_text())
    assert [(m["clip"], m["kept"]) for m in counts["clips"]] == [("A", 2)]
    assert "B: stopped without a candidates.json" in r.stdout
    r = subprocess.run([*cmd[:3], str(US / "dev" / "x"), *cmd[4:]], cwd=US, capture_output=True, text=True)
    assert r.returncode != 0 and "inside the repository" in r.stderr
    (tmp_path / "short.wav").write_bytes(b"x")
    r = subprocess.run([*cmd[:9], f"C={tmp_path / 'short.wav'}@2024-01-01"], cwd=US, capture_output=True, text=True)
    assert r.returncode == 1 and "git lfs pull" in r.stdout
