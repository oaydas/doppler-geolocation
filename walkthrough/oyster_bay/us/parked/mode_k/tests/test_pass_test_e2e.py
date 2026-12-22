"""PARKED (v3.3 PR-A, PARKED_MODE_K.md): moved from tests/; not collected unless PARKED_K_TESTS=1, and not
expected to pass until K's routing is restored.

v3.2 PR-5f, v3.2.1 (no decoys): mode K end to end with KC_PASS_TEST=pass on kt_world's synthetic recording (three
heard planes, a config.json with one kept event, the other passes detections K admits; kt_world.py): the run and the
verdict, each a fresh interpreter (tests/kt_e2e.py, INPUTS_MODE=K). At the true start the other planes' passes are
found and the given time is supported (the scan is not flagged); started 1 h late there is nothing to test and nothing
is located. No ADS-B day, no network; nothing here is real (2024-01-01). About a minute each."""
import json
import os
import subprocess
import sys

import kt_world
from conftest import US

import common  # noqa: F401 (puts afg and flyloc on sys.path)

from flyloc.geo import dist_m


def _step(root, steps):
    env = {k: v for k, v in os.environ.items() if k not in ("INPUTS_MODE", "QUIET_WORKERS")}
    env["KC_PASS_TEST"] = "pass"
    r = subprocess.run([sys.executable, str(US / "tests" / "kt_e2e.py"), str(root), steps], cwd=US, env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (steps, r.stdout[-3000:], r.stderr[-3000:])
    return r.stdout


def _run_k(tmp_path, shift=0.0):
    w = kt_world.build(tmp_path / "w", n_traffic=12, config=True, third=True)
    inp = json.loads(w["inputs"].read_text())
    if shift:
        inp["start_utc"] += shift
        inp.pop("alternatives", None)
    w["inputs"].write_text(json.dumps(inp))
    given = _step(w["root"], "seed,score,evidence")
    out = _step(w["root"], "verdict")
    return next((w["walk"] / "us" / "syn").glob("K-*")), given, out


def test_the_true_start_with_the_pass_test_is_supported_and_its_planes_are_found(tmp_path):
    """The evidence was made by the pass test; at the true site the other two planes' passes are found (hold-outs
    with q <= 1/53 from the pass test); the scan is not flagged, so the report is never row 4 ("not supported")."""
    k, given, out = _run_k(tmp_path)
    assert "KC_PASS_TEST=pass: pass test at" in given
    ev = json.loads((k / "evidence_k.json").read_text())
    res = json.loads((k / "result_k.json").read_text())
    assert ev["pass_test"] == "pass" and ev["pass_summary"]["verdicts"].get("found", 0) >= 2
    assert res["pass_test"] == "pass" and not list(k.glob("D[0-9]*"))
    best = ev["answers"][ev["best"]]
    assert float(dist_m(best["lat"], best["lon"], kt_world.LAT, kt_world.LON)) <= 60.0 * (3.0 + 4.0) + 200.0
    rep = ev["finalists"][best["rep"]]
    found = [h for h in rep["heard"] if h["verdict"] == "found"]
    assert found and all(h["conf"] and h["q"] <= 1 / 53 + 1e-12 for h in found)
    assert res["row"] != 4 and not res["scan"]["flagged"], out
    assert ev["scan"]["pass_passes"] == len(rep["heard"])


def test_a_start_one_hour_off_with_the_pass_test_has_nothing_to_test(tmp_path):
    k, _given, out = _run_k(tmp_path, shift=3600.0)
    res = json.loads((k / "result_k.json").read_text())
    assert res["row"] == 3 and res["located"] is None and res["best_p_luck"] == 1.0
    line = next(ln for ln in out.splitlines() if ln.startswith("VERDICT (K): "))
    assert line.startswith("VERDICT (K): not located (nothing to test at the given time"), out
