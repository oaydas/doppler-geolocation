"""A stand-in interpreter for run.sh (its PYTHON) on kt_world's synthetic recording: mode K's own steps run for real,
each a fresh interpreter (tests/kt_e2e.py: the cache and a flat terrain stood in), and every other call is a
stand-in, so run.sh's mode K fallback (v3.2.1: the picker stopped short of two fly-overs) can be checked file by file.
    PYTHON=<a shim that runs: python tests/kt_runsh.py "$@"> KT_ROOT=<kt_world root> run.sh syn AUDIO 2024-01-01
  pick_events.py                               the picker's stop: "... the search needs two", exit 1, when the
                                               recording has no config.json (kt_world without config=True); else
                                               nothing, exit 0
  kt_seed.py, kt_score.py, kt_evidence.py      kt_e2e.py KT_ROOT seed / score / evidence
  kt_verdict.py                                kt_e2e.py KT_ROOT verdict
  modes.py ...                                 modes.py itself (plan, passtest, kbase: with the world's work/
                                               files for --spec, --boxes and --repo)
  -c ...                                       prints "E1" (run.sh's search label line)
  anything else (mode A's steps, kt_measure, the reports)   nothing, exit 0
KT_RUNSH_LOG (optional): one JSON line per call: the script, its arguments, start and end (s since the epoch) and the
exit status."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

US = Path(__file__).resolve().parents[1]
E2E = {"kt_seed.py": "seed", "kt_score.py": "score", "kt_evidence.py": "evidence", "kt_verdict.py": "verdict"}


def main(argv):
    args = argv[1:] if argv[:1] == ["-u"] else list(argv)
    script = args[0] if args else ""
    if script == "-c":
        print("E1")
        return 0
    if script == "pick_events.py":
        if (Path(os.environ["KT_ROOT"]) / "recs" / "syn" / "config.json").exists():
            return 0
        print("only 1 usable fly-over(s): the search needs two")
        return 1
    if script == "modes.py":
        cmd = [sys.executable, "modes.py", *args[1:]]
        if args[1:2] == ["kbase"]:                   # run.sh points at the checkout's work/: the world's instead
            root = Path(os.environ["KT_ROOT"])
            for opt, val in (("--spec", root / "work" / "syn.spec.npz"), ("--boxes", root / "work" / "syn.boxes.json"),
                             ("--repo", root)):
                cmd[cmd.index(opt) + 1] = str(val)
    elif script in E2E:
        cmd = [sys.executable, str(US / "tests" / "kt_e2e.py"), os.environ["KT_ROOT"], E2E[script]]
    else:
        return 0
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    log = os.environ.get("KT_RUNSH_LOG")
    if log:
        with open(log, "a") as f:
            f.write(json.dumps({"script": script, "args": args[1:], "start": t0, "end": time.time(), "rc": rc}) + "\n")
    return rc


TIMING = ("seconds",)                             # the only fields that differ between two runs of the same steps


def _drop_timing(x):
    if isinstance(x, dict):
        return {k: _drop_timing(v) for k, v in x.items() if k not in TIMING}
    if isinstance(x, list):
        return [_drop_timing(v) for v in x]
    return x


def folder_digest(folder, *roots):
    """{path relative to folder: content} for every .json and .npz under folder (a K folder): JSON parsed, the root
    folders' paths (roots: the world it was made in, and the one it was copied from) written as ROOT and the TIMING
    fields dropped; NPZ as {array name: (dtype, shape, bytes)}; VERSION by its version word.
    Two folders made by the same steps compare equal (==) whatever order and concurrency made them."""
    import numpy as np
    folder, out = Path(folder), {}

    def plain(text):
        for r in roots:
            text = text.replace(str(r), "ROOT")
        return text

    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder).as_posix()
        if p.suffix == ".json":
            out[rel] = _drop_timing(json.loads(plain(p.read_text())))
        elif p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                out[rel] = {k: (str(z[k].dtype), z[k].shape, z[k].tobytes()) for k in sorted(z.files)}
        elif p.is_file():                        # VERSION: its version, not the commit hash (common.check_version)
            out[rel] = p.read_text().split()[:1] if p.name == "VERSION" else p.stat().st_size
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
