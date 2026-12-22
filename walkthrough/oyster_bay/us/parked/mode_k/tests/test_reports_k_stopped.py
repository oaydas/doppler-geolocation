"""PARKED (v3.3 PR-A, PARKED_MODE_K.md): moved from tests/test_reports_kc.py. Not collected unless PARKED_K_TESTS=1,
and not expected to pass until K's routing is restored: on a stopped pick run.sh now writes the parked verdict and runs
no report, and common.py refuses INPUTS without a config.json. It uses test_reports_kc.py's fixture and helpers."""
import json
import shutil

from test_reports_kc import REC0, _no_given_start, report, world  # noqa: F401 (world is a fixture)

import modes


def test_mode_a_stopped_at_the_picker_gives_the_kc_part_alone(world, tmp_path):  # noqa: F811
    """No config.json (the picker stopped): run.sh runs the K reports with INPUTS, so common.py reads K's base
    config and its folder; the reports are mode A's verdict and the K/C section."""
    root = tmp_path / "stop"
    walk, rec = root / "walk", root / "rec" / world["name"]
    rec.mkdir(parents=True)
    inp = root / "inputs.json"
    inp.write_text(json.dumps({"start_utc": REC0, "tol_s": 3.0}))
    tag = modes.select_run(modes.load(inp), "K", salt=modes.kc_salt(walk))["tag"]   # v3.2.1: K is the fallback
    k = walk / "us" / world["name"] / tag
    shutil.copytree(world["k"], k)
    (k / "inputs.json").write_text(json.dumps(modes.load(inp), indent=1, sort_keys=True) + "\n")
    (k / "k_base.json").write_text(json.dumps({"name": world["name"], "date": "2024-01-01", "rec_len": 2400.0,
                                               "spec": "x", "events": [], "holdouts": [], "holdout_s": [],
                                               "detections": []}))
    (walk / f"{world['name']}.pick.log").write_text("only 1 usable fly-over(s): the search needs two\n")
    w = dict(world, walk=walk, rec=rec)
    for which in ("trace_report", "slides"):
        t = report(w, which, tmp_path / which, ["--kc", str(k)], env_extra={"INPUTS": str(inp)})
        assert "mode A stopped at the picker (the search needs two fly-overs)" in t
        assert "Mode K: offset scan" in t and "Score against the audio" not in t and "decoy" not in t.lower()
        _no_given_start(t)
