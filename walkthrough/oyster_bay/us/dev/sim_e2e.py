"""Report-only end-to-end check of the picker on afg's synthetic scenario (no ADS-B, no audio from git, no network).

afg simulate writes a recording with known fly-overs (truth.json: each pass's closest approach in recording
seconds); pick_events.py picks it blind, writing its recording folder under REC_ROOT (a temporary folder) and its
spectrograms and traces in work/ under the name _sim_e2e_s<seed> (removed afterwards). The result is the picker's
recall and precision against the simulated passes, by dev/regress.py's rule (a heard pass and a kept fit match
within HOLD_TOL = 15 s). It never fails on a low score: CI runs it report-only, so the exit code is 0 unless a
command could not run at all (2).

    python dev/sim_e2e.py [--seed 7] [--keep DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
US = HERE.parent
REPO = US.parents[2]
CLI = REPO / "audio-flyover-geolocation/skills/en/audio-flyover-geolocation/scripts/afg_cli.py"
sys.path.insert(0, str(HERE))

from regress import kept_fits, last_line, picker_scores


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--keep", help="folder for the scenario and the pick (default: a temporary folder, removed)")
    a = ap.parse_args(argv)
    tmp = Path(a.keep).resolve() if a.keep else Path(tempfile.mkdtemp(prefix="us_sim_e2e_"))
    tmp.mkdir(parents=True, exist_ok=True)
    name = f"_sim_e2e_s{a.seed}"
    py = sys.executable
    env = {k: v for k, v in os.environ.items() if k not in ("START_UTC", "CLOCK_TOL", "SPEC", "RECORDING")}
    env["REC_ROOT"] = str(tmp / "rec")
    try:
        r = subprocess.run([py, str(CLI), "simulate", "--out", str(tmp / "sim"), "--seed", str(a.seed)],
                           capture_output=True, text=True)
        if r.returncode:
            print(f"sim_e2e: afg simulate failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            return 2
        truth = json.loads((tmp / "sim" / "truth.json").read_text())
        heard = [float(e["t_cpa_rec_s"]) for e in truth["events"]]
        log = tmp / "pick.log"
        with open(log, "w") as fh:
            rc = subprocess.run([py, "-u", str(US / "pick_events.py"), str(tmp / "sim" / "recording.wav"), "--name",
                                 name, "--date", truth["rec_start_utc"][:10]], cwd=US, env=env, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        rec = tmp / "rec" / name
        print(f"afg simulate --seed {a.seed}: {len(heard)} simulated passes, {truth['rec_duration_s']:.0f} s")
        if not (rec / "config.json").exists():
            print(f"picker wrote no config (exit {rc}): {last_line(log)[:200]}")
            return 0
        kept = [t for _, t in kept_fits(rec)]
        s = picker_scores(kept, heard)
        f = lambda x: "-" if x is None else f"{x:.2f}"
        print(f"picker (exit {rc}): {s['kept']} kept fits; recall {f(s['recall'])}, precision {f(s['precision'])}")
        for h in s["missed_t"]:
            print(f"  missed: simulated pass at {h:.1f} s")
        for k in s["unmatched_kept_t"]:
            print(f"  kept with no simulated pass within 15 s: {k:.1f} s")
        print(json.dumps({"seed": a.seed, "rc": rc, **s}))
        return 0
    finally:
        for p in (REPO / "work").glob(f"{name}.*"):                 # the picker's work files of this check only
            p.unlink()
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
