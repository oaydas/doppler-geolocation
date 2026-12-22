"""Rebuild the picker's spectrograms and detection boxes for a committed recording, so a fresh clone can run it.

A committed recordings/<name>/ holds the picker's fits, traces and config, but not the files it read: the default
spectrogram work/<name>.spec.npz (steps 4-5 score on it), the --local-hz 20 one work/<name>.local.spec.npz and
the detect boxes work/<name>.boxes.json (the reports draw them). This runs exactly the picker's afg commands
(pick_events.spectrograms: spectrogram with default settings, spectrogram --local-hz 20, detect --steady 20) on the
recording's audio, then checks the result against the config: the audio length against rec_len, and the boxes
against the config's detection list (a config the picker wrote lists every box, rounded to 0.1 s). A mismatch
means a different audio decode or a different afg, and the run would not reproduce the committed one.

Like the picker, it reuses a spectrogram already in work/ (the boxes are always rebuilt). A stale one, from an older
afg, passes the length check, so each spectrogram's content hash (dev/golden.py's, the one golden.json records) is
printed with the result, and --rebuild deletes both spectrograms first.

    python dev/prepare.py TS02 [--rebuild]             a clip of dev/clips.json
    python dev/prepare.py --config recordings/NAME/config.json --audio AUDIO [--rebuild]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
US = HERE.parent
REPO = US.parents[2]
sys.path.insert(0, str(US))
sys.path.insert(0, str(HERE))


def work_name(cfg):
    """The picker's NAME for the spectrogram files: config 'spec' is work/<NAME>.spec.npz under the repository."""
    spec = Path(cfg.get("spec") or f"work/{cfg['name']}.spec.npz")
    if spec.parent != Path("work") or not spec.name.endswith(".spec.npz"):
        raise SystemExit(f"prepare: config spec {spec} is not work/<name>.spec.npz")
    return spec.name[: -len(".spec.npz")]


def check(cfg, spec, boxes_path):
    """(ok, lines): the rebuilt files against what the config recorded."""
    import numpy as np
    lines, ok = [], True
    with np.load(spec) as z:
        dur = round(float(z["duration"]), 1)
    if abs(dur - float(cfg["rec_len"])) > 0.05:
        lines.append(f"audio length {dur} s, config rec_len {cfg['rec_len']} s"
                     + (" (hand-written config: rounded)" if "detections" not in cfg else ""))
        ok = ok and "detections" not in cfg
    with open(boxes_path) as fh:
        boxes = json.load(fh)
    if "detections" in cfg:
        got = [[round(b["core_t0"], 1), round(b["core_t1"], 1)] for b in sorted(boxes, key=lambda e: -e["score_z"])]
        want = [list(map(float, d)) for d in cfg["detections"]]
        if got == want:
            lines.append(f"{len(got)} detection boxes, the same as the config's")
        else:
            ok = False
            same = sum(1 for g in got if g in want)
            lines.append(f"detection boxes DIFFER from the config: {len(got)} rebuilt, {len(want)} in the config, "
                         f"{same} in both")
    else:
        lines.append(f"{len(boxes)} detection boxes (the config lists none to compare: picked by hand)")
    return ok, lines


def prepare(config, audio, work=None, rebuild=False):
    """Build the three files for one committed config (the spectrograms only when missing, or always with
    rebuild); returns (ok, report lines)."""
    import pick_events
    from golden import canon_npz
    config = Path(config)
    cfg = json.loads(config.read_text())
    work = Path(work) if work else REPO / "work"
    work.mkdir(exist_ok=True)
    name = work_name(cfg)
    old = {p.name for p in (work / f"{name}.spec.npz", work / f"{name}.local.spec.npz") if p.exists()}
    if rebuild:
        for p in (work / f"{name}.spec.npz", work / f"{name}.local.spec.npz"):
            p.unlink(missing_ok=True)
        old = set()
    spec, loc, boxes = pick_events.spectrograms(str(audio), name, work)
    ok, lines = check(cfg, spec, boxes)
    made = [f"  {p.name}: {'reused' if p.name in old else 'built'}, content sha256 {canon_npz(p)['sha256'][:16]}"
            for p in (spec, loc)]
    return ok, [f"{config.parent.name}: {boxes.name} rebuilt in {spec.parent}"] + made \
        + ["  " + ln for ln in lines]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip", nargs="?", help="a clip id of dev/clips.json with a committed recording")
    ap.add_argument("--config", help="recordings/<name>/config.json")
    ap.add_argument("--audio", help="the recording's audio file")
    ap.add_argument("--rebuild", action="store_true", help="delete and rebuild the spectrograms in work/ too")
    a = ap.parse_args(argv)
    if a.clip:
        clips = json.loads((HERE / "clips.json").read_text())["clips"]
        if a.clip not in clips:
            ap.error(f"{a.clip} is not in dev/clips.json")
        c = clips[a.clip]
        if not c.get("recording"):
            ap.error(f"{a.clip} has no committed recording (dev/regress.py re-picks it)")
        config, audio = US / "recordings" / c["recording"] / "config.json", REPO / c["audio"]
    elif a.config and a.audio:
        config, audio = Path(a.config), Path(a.audio)
    else:
        ap.error("give a clip id, or --config and --audio")
    ok, lines = prepare(config, audio, rebuild=a.rebuild)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
