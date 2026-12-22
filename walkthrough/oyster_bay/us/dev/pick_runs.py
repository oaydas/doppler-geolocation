"""v3.3: run this checkout's picker on every dev clip, into a folder outside the repository, then grade it with
dev/pick_metric.py. One run per side of a picker PR (main, then the branch, each from its own checkout), so both
sides are picked the same way on the same machine.

Per clip (dev/clips.json; "oyster_bay" is left out: it is the hand-picked recording, and "oyster_bay_auto" picks the
same audio): pick_events.py on the clip's audio with its UTC date and no clock, REC_ROOT = OUT/picks, so the
recording folder is OUT/picks/<name>/ (name: the clip's committed recording name, so a spectrogram already in work/
is reused, as the picker always does). The picker's boxes.json and candidates.json are copied from work/ into
OUT/work/ (pick_metric's funnel reads them there), its log is OUT/logs/<clip>.pick.log, and OUT/picks.json records the
checkout's commit, each clip's status (picked, stopped: fewer than two kept, or failed), seconds, and, for a clip with
a committed recording, whether the pick keeps the same fly-overs (name and time) as the committed one. --extra
NAME=AUDIO@DATE adds a clip that is not a dev clip (e.g. the cabin recording), counted but never graded.

Then pick_metric.py grade: with --truth (DEV_TRUTH, outside the repository) into OUT/graded.json, which must then be
outside the repository too; without it, counts only into OUT/counts.json. Compare two sides with
`python dev/pick_metric.py compare BASE_OUT/graded.json NEW_OUT/graded.json`.

    python dev/pick_runs.py --out /outside/pick-main [--clips TS02,TS03] [--extra cabin=AUDIO@2026-11-28] \\
        [--truth /outside/truth.json] [--jobs 2] [--force]

A clip already picked in OUT is not picked again without --force. Exit 0 when every clip was picked or stopped,
1 when one failed, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
US = HERE.parent
REPO = US.parents[2]
sys.path.insert(0, str(HERE))

import pick_metric  # dev/pick_metric.py: the grading
import regress  # dev/regress.py: clips.json, custody, the clean environment, kept fits

SKIP = ("oyster_bay",)              # the hand-picked recording (the picker metric measures the automatic picker)
STOP = "the search needs two"       # pick_events.py's stop (fewer than two usable fly-overs)


def clip_list(clips, only=None, extra=()):
    """[(clip id, name, audio path, date, committed recording folder or None)]."""
    out = []
    for cid, c in clips.items():
        if cid in SKIP or (only is not None and cid not in only):
            continue
        name = c.get("recording") or c["pick"]
        committed = US / "recordings" / c["recording"] if c.get("recording") else None
        out.append((cid, name, REPO / c["audio"], c["date"], committed))
    for e in extra:
        if "=" not in e or "@" not in e:
            raise SystemExit(f"pick_runs: --extra {e!r}: give NAME=AUDIO@DATE")
        cid, rest = e.split("=", 1)
        audio, date = rest.rsplit("@", 1)
        out.append((cid, cid, Path(audio).resolve(), date, None))
    return out


def same_as_committed(rec, committed):
    """Whether the pick keeps the same fly-overs as the committed recording: name and heard closest time to 0.1 s
    (a v3 config rounds it so), in any order (a v2 config lists events then hold-outs, a v3 one every fly-over in
    time order)."""
    if committed is None or not (committed / "config.json").is_file() or not (rec / "config.json").is_file():
        return None
    r = lambda p: sorted((n, round(t, 1)) for n, t in regress.kept_fits(p))
    return r(rec) == r(committed)


def pick_one(item, out, py, force=False):
    """pick_events.py for one clip into out/picks; returns its entry for picks.json."""
    cid, name, audio, date, committed = item
    rec = out / "picks" / name
    log = out / "logs" / f"{cid}.pick.log"
    if not force and log.exists() and ((rec / "config.json").is_file() or STOP in log.read_text(errors="replace")):
        done = json.loads((out / "picks.json").read_text()).get("clips", {}) if (out / "picks.json").exists() else {}
        if cid in done:
            return dict(done[cid], same_as_committed=same_as_committed(rec, committed)
                        if done[cid].get("status") == "picked" else None)
    if rec.exists():
        shutil.rmtree(rec)
    for suffix in ("boxes.json", "candidates.json"):
        (out / "work" / f"{name}.{suffix}").unlink(missing_ok=True)
    if not audio.is_file() or audio.stat().st_size < 1000:
        return {"clip": cid, "name": name, "status": "failed", "why": f"no audio at {audio} (git lfs pull?)"}
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run([py, "-u", str(US / "pick_events.py"), str(audio), "--name", name, "--date", date],
                           cwd=US, env=regress.clean_env({"REC_ROOT": out / "picks"}), stdout=fh,
                           stderr=subprocess.STDOUT)
    secs = round(time.time() - t0, 1)
    for suffix in ("boxes.json", "candidates.json"):
        src = REPO / "work" / f"{name}.{suffix}"
        if src.is_file():
            shutil.copy2(src, out / "work" / src.name)
    text = log.read_text(errors="replace")
    if r.returncode == 0 and (rec / "config.json").is_file():
        status, why = "picked", None
    elif STOP in text:
        status, why = "stopped", regress.last_line(log)
    else:
        status, why = "failed", regress.last_line(log) or f"exit {r.returncode}"
    return {"clip": cid, "name": name, "status": status, "why": why, "seconds": secs,
            "same_as_committed": same_as_committed(rec, committed) if status == "picked" else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="a folder outside the repository")
    ap.add_argument("--clips", help="comma-separated dev clip ids (default: every dev clip but oyster_bay; none: no "
                                    "dev clip, only --extra)")
    ap.add_argument("--extra", action="append", default=[], help="NAME=AUDIO@DATE, counted only")
    ap.add_argument("--truth", help="DEV_TRUTH (outside the repository): grade into OUT/graded.json")
    ap.add_argument("--jobs", type=int, default=1, help="clips picked at once (default 1)")
    ap.add_argument("--force", action="store_true", help="pick again a clip already picked in OUT")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    out = regress.refuse_inside(a.out, "pick_runs --out")
    clips = regress.load_clips()[0]
    only = None if not a.clips else set() if a.clips == "none" else set(a.clips.split(","))
    if only and only - set(clips):
        raise SystemExit(f"pick_runs: not dev clips: {', '.join(sorted(only - set(clips)))}")
    items = clip_list(clips, only, a.extra)
    for sub in ("picks", "work", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        res = list(ex.map(lambda it: pick_one(it, out, a.python, a.force), items))
    doc = {"commit": commit, "dirty": dirty, "clips": {r["clip"]: r for r in res}}
    (out / "picks.json").write_text(json.dumps(doc, indent=1) + "\n")
    for r in res:
        same = {True: "same fly-overs as committed", False: "NOT the committed fly-overs", None: ""}[
            r.get("same_as_committed")]
        print(f"{r['clip']:16s} {r['status']:8s} {r.get('seconds') or 0:7.0f} s  {same}"
              + (f"  ({r['why']})" if r.get("why") and r["status"] != "picked" else ""))
    graded = [(r["clip"], out / "picks" / r["name"]) for r in res if r["status"] == "picked" or (
        r["status"] == "stopped" and (out / "work" / f"{r['name']}.candidates.json").is_file())]
    for r in res:
        if r["status"] == "stopped" and (r["clip"], out / "picks" / r["name"]) not in graded:
            print(f"{r['clip']}: stopped without a candidates.json in {out / 'work'}: not graded")
    truth = None
    if a.truth:
        truth = regress.load_truth(a.truth, clips)
    doc = pick_metric.grade(graded, truth, out / "work")
    target = out / ("graded.json" if truth else "counts.json")
    target.write_text(json.dumps(doc, indent=1) + "\n")
    print("\n" + "\n".join(pick_metric.table_lines(doc)))
    print(f"\n{target}  (picker at {commit}{', with uncommitted changes' if dirty else ''})")
    return 1 if any(r["status"] == "failed" for r in res) else 0


if __name__ == "__main__":
    sys.exit(main())
