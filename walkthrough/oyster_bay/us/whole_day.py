"""A given start (v3.3): does the sound fit there much better than it fits by luck?

The other fly-overs of a recording often can't settle it: a place in busy airspace has an aircraft for every one of
them. The sound of the first two can. The first search (steps 2 to 4 with the strongest pair of fly-overs) is made
for the whole day too, and the pair of flights that fits best at the given start is looked up there:

    expected = (better + 1) x pairs at the given start / pairs in the whole day

better: pairs of flights at any time of the day that sound at least as good, all of them wrong if this one is right.
Both counts are what the quiet check left. So `expected` is how many wrong pairs should fit this well among the few at
the given start, whether or not the right one is there. kt_verdict.py calls the place "located" when it is under
KC_E_OTHERS_MAX, the bar of the other evidence, and nothing speaks against the place (supported()).

Tried with wrong starts all through the day, every 9 s to 5 min, for tolerances of 15 s to 30 min. On Oyster Bay's day
(2026-09-08) 1.5 to 2.8 % of them came under the bar of 5 %. On the days of four other development recordings 0 to
4.2 %, but for one case of 5.6 % (TS02, 30 min: 16 of 288 windows, which overlap); 1.8 to 2.5 % for the four together.

Both rules were made after seeing Oyster Bay's answer, so that recording is no test of them. The comparison: its right
pair was left "ambiguous" at its exact start (third of the day's 3,483 pairs, 8 of them at the given start: expected
0.007). OTHERS_SAY: a sixth search then added a place in Texas whose hold-outs were as good as nothing (p_luck 0.29
against 0.34, 1.5 such places expected by luck), and that alone kept the comparison from being made.

    whole_day.py needed C_FOLDER      exit 0 when the comparison could change the run's verdict (run.sh then makes
                                      the whole day's first search, unless a day's run made it already), else 1
"""
import sys
from pathlib import Path

import numpy as np

from common import KC_E_OTHERS_MAX, dist_m, read_json

SAME_S, SAME_M = 1.0, 500.0              # one pair of flights scored in two searches: the same spot and start
OTHERS_SAY = 1.0        # another place, best by the other fly-overs, counts against this one only when fewer places
                        # than this are expected to do as well by luck (evidence_k.json's e_others)
SETTLES = ("ambiguous", "not located: no hold-out")   # the verdicts of kt_evidence.py it can settle


def best_by_sound(work):
    """The first search's best pair of flights by sound, of those that reproduce the traced curves, or None."""
    p = Path(work) / "ranked.json"
    ok = [r for r in (read_json(p) if p.exists() else []) if r["trace_check"]["consistent"] is not False]
    return max(ok, key=lambda r: r["total"], default=None)


def answer_of(r, ev):
    """The answer (index in evidence_k.json) that a ranked pair of flights belongs to, or None."""
    for i, a in enumerate(ev["answers"]):
        for m in a["members"]:
            f = ev["finalists"][m]
            if abs(f["rec_start_utc"] - r["rec_start_utc"]) <= SAME_S and \
                    dist_m(f["lat"], f["lon"], r["lat"], r["lon"]) <= SAME_M:
                return i
    return None


def supported(work, ev):
    """The answer the comparison could locate, or None: the best by sound, in the region, with no unheard aircraft and
    its start not flagged, unless the other fly-overs speak for another place (OTHERS_SAY)."""
    r = best_by_sound(work)
    if r is None or not ev["verdict"].startswith(SETTLES):
        return None
    i = answer_of(r, ev)
    if i is None:
        return None
    if ev["best"] is not None and i not in (ev["best"], *ev.get("tied", [])) and ev["e_others"] < OTHERS_SAY:
        return None
    a = ev["answers"][i]
    flagged = any(s["flagged"] for s in ev.get("scans", []) if s.get("answer") == i)
    return None if a.get("unheard") or not a.get("in_region", True) or flagged else i


def pairs_in(work):
    with np.load(Path(work) / "pairs_quiet.npz") as Q:
        return len(Q["lat"])


def compare(work, day, ev):
    """The comparison: {"answer", "total", "better", "pairs", "pairs_day", "expected", "located"}, or None when it
    has nothing to say: supported() says no, the day's search was not made, or it did not come across this pair (then
    there is no telling how many are better)."""
    i = supported(work, ev)
    if i is None or not (Path(day) / "ranked.json").exists():
        return None
    r, rows = best_by_sound(work), read_json(Path(day) / "ranked.json")

    def same(x):
        return {x["hex1"], x["hex2"]} == {r["hex1"], r["hex2"]} and abs(x["rec_start_utc"] - r["rec_start_utc"]) <= 60

    if not any(same(x) for x in rows):
        return None
    better = len({(x["fid1"], x["fid2"]) for x in rows if x["total"] >= r["total"] and not same(x)})
    n, n_day = pairs_in(work), pairs_in(day)
    e = (better + 1) * n / n_day
    return {"answer": i, "total": r["total"], "better": better, "pairs": n, "pairs_day": n_day, "expected": e,
            "located": e < KC_E_OTHERS_MAX}


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "needed":
        sys.exit(__doc__)
    sys.exit(0 if supported(sys.argv[2], read_json(Path(sys.argv[2]) / "evidence_k.json")) is not None else 1)
