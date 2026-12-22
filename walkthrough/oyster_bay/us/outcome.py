"""One plain line for a finished run (v3.3): located, ambiguous or not located, and why.

    python outcome.py RUN_FOLDER        ($WALK_DATA/us/NAME, or its C-<hash> for a given start)

Every ending has one: a place, several places, no place, too few fly-overs, too much to search. ./locate prints it
last and outcome.json keeps it, so nobody has to read a log to learn what came out. It reads what the steps wrote
(stopped.json, result_k.json, holdout.json, holdout_diag.json) and decides nothing itself.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

LOCATED, AMBIGUOUS, NOT_LOCATED = "located", "ambiguous", "not located"

# the steps' verdicts (the text after "VERDICT: ") in plain words: the first match wins
PLAIN = (
    ("not located: no candidate reproduces the traced curves", "no pair of flights matches the sound"),
    ("not located: no candidate confirms a hold-out", "no place also explains another fly-over in the recording"),
    ("not located: no hold-out", "only two fly-overs to go by, and no pair of flights clearly fits best"),
    ("ambiguous: the evidence could be luck", "one place fits best, but the match could be luck"),
    ("conflict:", "the given start time leads to one place and the sound alone to another"),
)


def _json(p):
    return json.loads(p.read_text()) if p.exists() else None


def _utc(t):
    return dt.datetime.fromtimestamp(round(t), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _place(r):
    return {"lat": round(float(r["lat"]), 5), "lon": round(float(r["lon"]), 5), "start_utc": _utc(r["rec_start_utc"])}


def _reason(verdict):
    for start, plain in PLAIN:
        if verdict.startswith(start):
            return plain
    return verdict.split(": ", 1)[-1]


def read(folder):
    """What the run in `folder` came to, or None when it did not finish: {"outcome", "reason", "places", "verdict",
    "left_out"}. places: the answer, or every place an ambiguous run can't tell apart (best first). left_out: the
    searches the run limit left out."""
    folder = Path(folder)
    left = len(list(folder.glob("S*/skipped.json")))
    if left:                                           # the one that didn't fit, and every one after it
        led = _json(folder / "limit.json") or {}
        made, hold = len(led.get("searches", {})), _json(folder / "holdout.json") or {}
        left = max(left, int(hold.get("searches_planned", 0)) - made)
    stopped, given, hold = (_json(folder / f) for f in ("stopped.json", "result_k.json", "holdout.json"))
    out = {"outcome": NOT_LOCATED, "reason": "", "places": [], "verdict": "", "left_out": left}
    if stopped:
        return dict(out, reason=f"{stopped['reason']} ({stopped['detail']})", verdict=stopped["verdict"])
    if given:                                          # a start time was given: kt_verdict.py's result
        out["verdict"] = given["verdict"]
        if given.get("located"):
            e = (given.get("whole_day") or {}).get("expected")
            luck = f", which luck would do about 1 time in {1 / e:.0f}" if e and given["whole_day"]["located"] else ""
            return dict(out, outcome=LOCATED, places=[_place(given["located"])],
                        reason=f"the flights at the given start time match the sound{luck}")
        if "kept" in given:                            # modes.py parked: the picker kept fewer than two
            return dict(out, reason=f"too few usable fly-overs (the sound holds {given['kept']}, and the search needs "
                                    "2)")
        if given.get("row") == 4:
            return dict(out, reason="the flights don't support the given start time")
        if given["verdict"].startswith("conflict"):
            return dict(out, reason=_reason(given["verdict"]))
        if given.get("best_p_luck", 1.0) >= 1.0:       # no pair fits, or none could be checked, or none passed
            why = _reason(str(given.get("kc_verdict", "")))
            return dict(out, reason=f"at the given start time, {why}" if why in dict(PLAIN).values() else
                        "no place at the given start time also explains another fly-over")
        if str(given.get("kc_verdict", "")).startswith(AMBIGUOUS):
            tied = [_place(given["kc_answer"])] if given.get("kc_answer") else []
            return dict(out, outcome=AMBIGUOUS, places=tied, reason="more than one place fits at the given start time")
        return dict(out, reason=_reason(str(given.get("kc_verdict") or given["verdict"])))
    if hold:
        v = out["verdict"] = hold["verdict"]
        places = [_place(hold["candidates"][i]) for i in hold.get("finalists", [])]
        if v.startswith(LOCATED):
            why = ("the best match by sound alone; no third fly-over confirms it" if "audio only" in v
                   else "the flights match the sound, and another fly-over confirms the place")
            return dict(out, outcome=LOCATED, places=places[:1], reason=why)
        if v.startswith(AMBIGUOUS):
            why = _reason(v) if len(places) < 2 else f"{len(places)} places fit equally well"
            return dict(out, outcome=AMBIGUOUS, places=places, reason=why)
        return dict(out, reason=_reason(v))
    if (folder / "holdout_diag.json").exists():        # step 5 found nothing to check
        v = "not located: no candidate reproduces the traced curves"
        return dict(out, reason=_reason(v), verdict=v)
    return None


def line(o):
    """The outcome in one line."""
    if o is None:
        return "no result: the run did not finish"
    s = f"{o['outcome']}: "
    if o["outcome"] == LOCATED:
        p = o["places"][0]
        s += f"{p['lat']:.5f}, {p['lon']:.5f}, recording started {p['start_utc']} UTC ({o['reason']})"
    elif o["outcome"] == AMBIGUOUS:
        spots = [f"{p['lat']:.5f}, {p['lon']:.5f}" for p in o["places"]]
        s += o["reason"] + (f" (best guess {spots[0]})" if len(spots) == 1 else
                            f" ({'; '.join(spots[:3])}{'; ...' if len(spots) > 3 else ''})" if spots else "")
    else:
        s += o["reason"]
    if o["left_out"]:
        s += f" [{o['left_out']} of the searches left out to stay within the run limit]"
    return s


def write(folder):
    """outcome.json in the run's folder; returns read()'s result."""
    o = read(folder)
    if o is not None:
        (Path(folder) / "outcome.json").write_text(json.dumps(dict(o, line=line(o)), indent=1) + "\n")
    return o


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(line(write(sys.argv[1])))
