"""PARKED (v3.3 PR-A, PARKED_MODE_K.md): moved from tests/test_kt_verdict.py; not collected unless
PARKED_K_TESTS=1, and not expected to pass until K's routing is restored.

v3.2 PR-5c, v3.2.1 (no decoys): mode K end to end on kt_world's synthetic recording (heard planes, a config.json
with one kept event, the other passes detections K admits; kt_world.py), with the evidence and the verdict: with two
passes the true start is worth one hold-out (ambiguous among the many finalists), with three it locates, and a start
1 h off has nothing to test, so nothing is located. Each run is a fresh interpreter (tests/kt_e2e.py: common.py reads
the recording at import; INPUTS_MODE=K, the fallback's steps on a recording that has a config.json). No ADS-B day, no
network. About a minute each. The verdict's table itself (kt_verdict.decide) is tested row by row on hand-made
evidence below."""
import json
import os
import subprocess
import sys

import kt_verdict
import kt_world
import pytest
from conftest import US

import common  # noqa: F401 (puts afg and flyloc on sys.path)

from flyloc.geo import dist_m


def _step(root, steps):
    env = {k: v for k, v in os.environ.items() if k not in ("INPUTS_MODE", "QUIET_WORKERS")}
    r = subprocess.run([sys.executable, str(US / "tests" / "kt_e2e.py"), str(root), steps], cwd=US, env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (steps, r.stdout[-3000:], r.stderr[-3000:])
    return r.stdout


def _run_k(tmp_path, shift=0.0, third=False):
    """kt_world (config, third) with the given start moved by shift (and no alternative when moved): the K run with
    its evidence, then the verdict. Returns (K folder, verdict stdout)."""
    w = kt_world.build(tmp_path / "w", n_traffic=12, config=True, third=third)
    inp = json.loads(w["inputs"].read_text())
    if shift:
        inp["start_utc"] += shift
        inp.pop("alternatives", None)
    w["inputs"].write_text(json.dumps(inp))
    _step(w["root"], "seed,score,evidence")
    out = _step(w["root"], "verdict")
    return next((w["walk"] / "us" / "syn").glob("K-*")), out


def test_two_fly_overs_at_the_given_time_are_worth_one_hold_out(tmp_path):
    """Given 2 s off with tau = 3 s, two passes: each seed group's finalists on the true plane confirm the other pass,
    and the two are one answer next to the site. A known time is worth about one fly-over (PLAN_v3.2 §1), so the
    answer is its better seed group (one confirmed group, never both) priced for having had two tries (about 2/51,
    not (1/51)^2); with some 40 other answers each able to reach that by luck, K's own verdict is "ambiguous" and the
    scan is not flagged; mode A did not run, so the report is K's verdict (row 3)."""
    k, out = _run_k(tmp_path)
    res = json.loads((k / "result_k.json").read_text())
    ev = json.loads((k / "evidence_k.json").read_text())
    line = next(ln for ln in out.splitlines() if ln.startswith("VERDICT (K): "))
    assert res["row"] == 3 and line.startswith("VERDICT (K): ambiguous: the evidence could be luck"), out
    assert "(mode K's verdict); mode A not run" in line and res["mode_a"]["ran"] is False
    best = ev["answers"][ev["best"]]
    assert float(dist_m(best["lat"], best["lon"], kt_world.LAT, kt_world.LON)) <= 60.0 * (3.0 + 4.0) + 200.0
    assert len(best["subs"]) == 2 and all(len(s["items"]) == 1 and s["items"][0]["conf"] for s in best["subs"])
    assert len(best["confirmed_groups"]) == 1
    assert best["p_luck"] == pytest.approx(2 * best["p_luck_best_sub"], rel=0.05)
    assert best["p_luck_best_sub"] >= 1 / 53 - 1e-12 and ev["e_others"] >= 0.5 and ev["e_others_confirming"] < 0.5
    assert not res["scan"]["flagged"] and res["located"] is None and "decoys" not in res


def test_the_true_start_locates_with_three_fly_overs(tmp_path):
    """Three passes: each seed group's finalists on the true plane confirm the other two (held out), the answer is
    next to the site, its luck is small enough against the other answers, the offset scan peaks inside
    +-(tau + CLOCK_SLACK); mode A has no result here, so the K verdict is "located (given time)"."""
    k, out = _run_k(tmp_path, third=True)
    res = json.loads((k / "result_k.json").read_text())
    ev = json.loads((k / "evidence_k.json").read_text())
    line = next(ln for ln in out.splitlines() if ln.startswith("VERDICT (K): "))
    assert res["row"] == 1 and line == "VERDICT (K): located (given time); " + kt_verdict.A_NOT_RUN, out
    a = res["located"]
    assert float(dist_m(a["lat"], a["lon"], kt_world.LAT, kt_world.LON)) <= 60.0 * (3.0 + 4.0) + 200.0
    assert abs(a["rec_start_utc"] - kt_world.REC0) <= 3.0 + 4.0 and a["window"] == "given"
    best = ev["answers"][ev["best"]]
    assert len(best["confirmed_groups"]) == 2 and ev["e_others"] < 0.5 and len(ev["shifts"]) == 52
    assert len(best["subs"]) >= 2 and best["p_luck"] >= best["p_luck_best_sub"]
    assert not res["scan"]["flagged"] and res["pipeline_version"] == "v3.2.1"
    for f in ev["finalists"]:                                      # q >= pooled for every finalist and group
        for g, q in f["q"].items():
            assert q >= ev["q_pool"][g] - 1e-15
    assert not list(k.glob("D[0-9]*"))                            # v3.2.1: no decoy runs


def test_a_start_one_hour_off_has_nothing_to_test(tmp_path):
    """Given 1 h late (a DST slip): nothing confirms at the given time, so there is nothing to test and nothing is
    located (PLAN_v3.2-exact §4: with no decoys the wrong hour is no longer named)."""
    k, out = _run_k(tmp_path, shift=3600.0)
    res = json.loads((k / "result_k.json").read_text())
    assert res["row"] == 3 and res["located"] is None and res["best_p_luck"] == 1.0
    line = next(ln for ln in out.splitlines() if ln.startswith("VERDICT (K): "))
    assert line.startswith("VERDICT (K): not located (nothing to test at the given time"), line
