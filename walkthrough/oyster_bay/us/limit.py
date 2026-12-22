"""The run limit (v3.3): no run is started on work that would take it past about 25 minutes, and no clock is read.

Each step knows how much work it has before it does any: step 2 counts the sample pairs within reach (fastpairs.py),
step 3 has one check per flight pair, step 4 a known number of spots. settings.py turns those counts into seconds on
an ordinary 4-core computer (RUN_COST_S). A search that would take the run's total past RUN_LIMIT_S is not made. So
the same recording always gets the same answer, on a slow computer or a fast one, busy or idle.

- The first search (the strongest pair of fly-overs) doesn't fit: the run ends "not located", with the reason.
- A later search doesn't fit: that one and the ones after it are left out, and step 5 judges the searches made.
- With a given start, the whole day's first search (whole_day.py) counts on top of that run's own searches: run.sh
  names their folder in LIMIT_WITH. When it doesn't fit, the run is judged without it.

    fits(step, n)                          called by steps 2, 3 and 4 before their work
    most(step)                             the largest n that could ever fit
    limit.py stop NAME DATE --kept N       called by run.sh when the picker kept fewer than two fly-overs

Files, in the run's folder ($WALK_DATA/us/NAME/, or its C-<hash>/ for a given start): limit.json (every count and its
predicted seconds), stopped.json (a run that ends here: its verdict and reason) and S<k>/skipped.json (a later search
left out). run.sh looks for the last two after each step. Downloading the day's flight data is not counted: it
depends on the network, and happens once per date.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from settings import MIN_FLYOVERS, PIPELINE_VERSION, RUN_COST_S, RUN_LIMIT_S, TOP_PAIRS

TOO_MANY = "too many flights to search"
TOO_LONG = "the recording is too long to search"
TOO_FEW = "too few usable fly-overs"
UNITS = {"pairs": "pairs of flight samples within reach", "quiet": "pairs of flights to check",
         "score": "spots to compare with the sound"}


def fixed_s(rec_len, given=False):
    """The predicted seconds of a run before and after its searches: picking the fly-overs (grows with the
    recording), reading the day's flights, the hold-out check, the evidence at a given start, the reports."""
    return RUN_COST_S["fixed"] + given * RUN_COST_S["given"] + RUN_COST_S["audio_s"] * rec_len


def read(root):
    p = Path(root) / "limit.json"
    return json.loads(p.read_text()) if p.exists() else {"searches": {}}


def searches_s(led):
    """The predicted seconds of every search in a limit.json."""
    return sum(RUN_COST_S["search"] + sum(x["s"] for x in s.values())
               + RUN_COST_S["fine"] * min(s.get("quiet", {}).get("n", 0), TOP_PAIRS) for s in led["searches"].values())


def total_s(led, rec_len, given=False, also=0.0):
    """The predicted seconds of the run: the fixed part, every search made so far, and `also` (LIMIT_WITH's)."""
    return fixed_s(rec_len, given) + searches_s(led) + also


def check(root, search, step, n, rec_len, given=False, also=0.0):
    """True when `search` ("" is the first one) may do n units of `step`; False when that would pass the limit, after
    writing stopped.json or skipped.json. A search left out no longer counts towards the total. Repeating a step
    replaces its entry, so a resumed run decides the same way."""
    root = Path(root)
    led = read(root)
    order = list(UNITS)
    mine = {k: v for k, v in led["searches"].get(search, {}).items() if order.index(k) < order.index(step)}
    mine[step] = {"n": int(n), "s": round(n * RUN_COST_S[step], 1)}
    led["searches"][search] = mine
    t = total_s(led, rec_len, given, also)
    led.update(limit_s=RUN_LIMIT_S, fixed_s=round(fixed_s(rec_len, given), 1), predicted_s=round(t, 1))
    marker = root / "stopped.json" if search == "" else root / search / "skipped.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    ok = t <= RUN_LIMIT_S
    if ok:
        print(f"run limit: {n} {UNITS[step]}, {t / 60:.1f} of {RUN_LIMIT_S / 60:.0f} predicted minutes used")
    else:
        led["searches"].pop(search)
        led["predicted_s"] = round(total_s(led, rec_len, given, also), 1)
        long = fixed_s(rec_len, given) + RUN_COST_S["search"] > RUN_LIMIT_S
        why = TOO_LONG if long else TOO_MANY
        detail = f"{n:,} {UNITS[step]}, a predicted {t / 60:.0f} minutes; the limit is {RUN_LIMIT_S / 60:.0f}"
        if search == "":
            stop(root, why, detail)
        else:
            marker.write_text(json.dumps({"reason": why, "detail": detail, "step": step}, indent=1) + "\n")
            print(f"run limit: search {search} left out, and any after it ({detail})")
    (root / "limit.json").write_text(json.dumps(led, indent=1) + "\n")
    return ok


def stop(root, reason, detail, **more):
    """End the run without an answer: stopped.json and the verdict line."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    verdict = f"not located: {reason} ({detail})"
    (root / "stopped.json").write_text(json.dumps({"verdict": verdict, "reason": reason, "detail": detail,
                                                   "pipeline_version": PIPELINE_VERSION, **more}, indent=1) + "\n")
    print(f"VERDICT: {verdict}")
    return verdict


def place():
    """The folder and the search of the run this process belongs to (common.py's recording and run)."""
    import common

    import modes
    top, *rest = Path(common.NAME).parts
    root = common.DATA / "us" / top if common.RUN is None else modes.work_dir(common.DATA, top, common.RUN["tag"])
    return root, "/".join(rest)


def run_so_far():
    """(whether this run has a given start, the predicted seconds of the searches LIMIT_WITH's folder made)."""
    import common
    also = os.environ.get("LIMIT_WITH")
    return common.RUN is not None or bool(also), searches_s(read(also)) if also else 0.0


def fits(step, n):
    """check() for the search this process runs."""
    import common
    return check(*place(), step, int(n), common.REC_LEN, *run_so_far())


def most(step):
    """No count above this fits, whatever the other searches took: step 2 needn't look closer at more pairs."""
    import common
    given, also = run_so_far()
    return max(0.0, RUN_LIMIT_S - fixed_s(common.REC_LEN, given) - RUN_COST_S["search"] - also) / RUN_COST_S[step]


def main(argv=None):
    ap = argparse.ArgumentParser(description="End a run whose picker kept fewer than two fly-overs")
    ap.add_argument("what", choices=["stop"])
    ap.add_argument("name")
    ap.add_argument("date")
    ap.add_argument("--kept", type=int, default=0)
    a = ap.parse_args(argv)
    from modes import data_dir
    stop(data_dir() / "us" / a.name, TOO_FEW, f"the sound holds {a.kept}, and the search needs {MIN_FLYOVERS}",
         kept=a.kept, date=a.date)


if __name__ == "__main__":
    main()
