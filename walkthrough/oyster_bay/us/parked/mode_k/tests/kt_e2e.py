"""Mode K end to end on kt_world's synthetic world, in this (fresh) interpreter: modes.py kbase (when the picker wrote
no config.json), then kt_seed.main() and kt_score.main() with the cache and a flat terrain stood in (no ADS-B day, no
network). Run by tests/test_kt.py and tests/test_kt_verdict.py:
    python tests/kt_e2e.py ROOT [STEPS]
ROOT from kt_world.build; STEPS comma-separated, default seed,score; also evidence (kt_evidence.main, the heard tracks
from the same cache, every type a C172) and verdict (kt_verdict.main). v3.2.1: INPUTS_MODE=K (mode K is the
fallback run; without INPUTS_MODE a recording with a config.json would select mode C)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
STEPS = (sys.argv[2] if len(sys.argv) > 2 else "seed,score").split(",")
US = Path(__file__).resolve().parents[1]
os.environ.update(RECORDING=str(ROOT / "recs" / "syn"), WALK_DATA=str(ROOT / "walk"), FLYLOC_DATA=str(ROOT / "flyloc"),
                  INPUTS=str(ROOT / "inputs.json"), SPEC=str(ROOT / "work" / "syn.spec.npz"))
for k in ("ANSWER_KEY", "REC_ROOT", "SCORE_STEADY", "QUIET_WORKERS"):
    os.environ.pop(k, None)
os.environ["INPUTS_MODE"] = "K"
if not (ROOT / "recs" / "syn" / "config.json").exists():     # the picker stopped: K's own base config
    r = subprocess.run([sys.executable, "modes.py", "kbase", str(ROOT / "inputs.json"), "--name", "syn", "--date",
                        "2024-01-01", "--spec", str(ROOT / "work" / "syn.spec.npz"), "--boxes",
                        str(ROOT / "work" / "syn.boxes.json"), "--repo", str(ROOT)], cwd=US, capture_output=True,
                       text=True)
    print(r.stdout + r.stderr, end="")
    if r.returncode:
        raise SystemExit(r.returncode)
sys.path[:0] = [str(US), str(US / "tests")]

import kt_world

import common

Z, CLS = kt_world.load_world(ROOT / "world.npz")


class Flat:
    """Flat ground at sea level (Terrain's interface)."""

    def __init__(self, *a, **k):
        pass

    def prefetch(self, lat, lon, keep=True):
        return 1

    def sample(self, lat, lon, keep=True):
        return np.zeros(np.shape(lat))


import kt_evidence
import kt_score
import kt_seed
import kt_verdict
import step2_pairs
import step3_quiet

kt_seed.load_cache = kt_score.load_cache = kt_evidence.load_cache = step3_quiet.load_cache = lambda: (Z, CLS)
step2_pairs.Terrain = kt_score.Terrain = Flat
step3_quiet.adsb.type_table = lambda: {"C172": "L1P"}
kt_seed.PICK_WORK = kt_evidence.PICK_WORK = ROOT / "work"
print(f"WORK {common.WORK}")
if "seed" in STEPS:
    kt_seed.main()
if "score" in STEPS:
    kt_score.main()
if "evidence" in STEPS:
    kt_evidence.main()
if "verdict" in STEPS:
    kt_verdict.main([])
