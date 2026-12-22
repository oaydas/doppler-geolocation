"""v3.2.1: run.sh's mode K fallback on kt_world's synthetic recording (one heard plane, no config.json: the picker
stops short of two fly-overs; tests/kt_world.py), K's own steps run for real (tests/kt_runsh.py, a stand-in interpreter
that stops the picker and runs tests/kt_e2e.py for kt_seed, kt_score, kt_evidence and kt_verdict; mode A's steps and
the reports are stand-ins). The K folder has no decoy folder, its VERSION is v3.2.1, and the verdict is given on every
run: a second run.sh skips every finished step but the verdict, which comes out the same. No ADS-B day, no network;
nothing here is real (2024-01-01)."""
import json
import os
import shutil
import subprocess
import sys

import kt_runsh
import kt_world
import pytest
from conftest import US

import common  # noqa: F401 (puts afg and flyloc on sys.path)

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
SALT = "00112233445566778899aabbccddeeff"           # a fixed salt: the same K folder name in every copy (test only)


def _run_sh(root, shim, log):
    env = {k: v for k, v in os.environ.items() if k not in ("KC_PASS_TEST", "INPUTS_MODE", "ANSWER_KEY", "RECORDING",
                                                            "QUIET_WORKERS", "WITH_A")}
    env.update(KT_ROOT=str(root), KT_RUNSH_LOG=str(log), PYTHON=str(shim), WALK_DATA=str(root / "walk"),
               REC_ROOT=str(root / "recs"), INPUTS=str(root / "inputs.json"))
    r = subprocess.run(["bash", str(US / "run.sh"), "syn", "audio.flac", "2024-01-01"], env=env, cwd=root,
                       capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def _calls(log):
    return [json.loads(ln) for ln in log.read_text().splitlines()]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    base = tmp_path_factory.mktemp("k_fallback")
    shim = base / "shim"
    shim.write_text(f'#!/bin/bash\nexec "{sys.executable}" "{US / "tests" / "kt_runsh.py"}" "$@"\n')
    shim.chmod(0o755)
    root = base / "w"
    kt_world.build(root, n_traffic=12)
    (root / "walk").mkdir(parents=True, exist_ok=True)
    (root / "walk" / ".kc_salt").write_text(SALT + "\n")
    out = _run_sh(root, shim, base / "calls1.log")
    return base, root, shim, out


def test_the_k_fallback_runs_when_the_picker_stops(made):
    base, root, _shim, out = made
    k = next((root / "walk" / "us" / "syn").glob("K-*"))
    assert "===== mode A stopped at the picker; mode K runs without it" in out
    assert "===== mode C (C-" in out and "skipped, it needs the picker's two fly-overs" in out
    for f in ("k_base.json", "seeds_k.json", "ranked_k.json", "evidence_k.json", "result_k.json"):
        assert (k / f).is_file(), f
    assert not list(k.glob("D[0-9]*")) and (k / "VERSION").read_text().split()[0] == "v3.2.1"
    res = json.loads((k / "result_k.json").read_text())
    assert "decoys" not in res and res["mode"] == "K" and res["mode_a"]["ran"] is False
    v = [ln for ln in out.splitlines() if ln.startswith("VERDICT (K): ")]
    assert len(v) == 1 and "mode A stopped at the picker" in v[0] and "WITH_A" not in v[0]
    ran = [c["script"] for c in _calls(base / "calls1.log") if c["script"] != "modes.py"]
    assert ran == ["kt_seed.py", "kt_score.py", "kt_evidence.py", "kt_verdict.py"]
    assert not (root / "walk" / "us" / "syn" / "holdout.json").exists()


def test_a_second_run_gives_the_verdict_again(made, tmp_path):
    """Every finished step is skipped but the verdict (v3.2.1: on every run), and the K folder comes out the same."""
    _base, root, shim, out = made
    again = tmp_path / "w"
    shutil.copytree(root, again, symlinks=True)
    k0 = next((root / "walk" / "us" / "syn").glob("K-*"))
    k = again / "walk" / "us" / "syn" / k0.name
    before = kt_runsh.folder_digest(k, again, root)
    o = _run_sh(again, shim, tmp_path / "calls.log")
    ran = [c["script"] for c in _calls(tmp_path / "calls.log") if c["script"] != "modes.py"]
    assert ran == ["kt_verdict.py"]
    after = kt_runsh.folder_digest(k, again, root)
    assert sorted(before) == sorted(after) and [p for p in before if before[p] != after[p]] == []
    verdict = [ln for ln in o.splitlines() if ln.startswith(("VERDICT", "  "))]
    assert verdict == [ln for ln in out.splitlines() if ln.startswith(("VERDICT", "  "))]
