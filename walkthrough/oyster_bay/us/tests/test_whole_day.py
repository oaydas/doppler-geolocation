"""whole_day.py (v3.3): the best pair at a given start against the whole day's pairs, and the verdict it may give."""
import json

import kt_verdict
import numpy as np
import pytest
import whole_day


def _row(total, start=1000.0, lat=40.0, fid=(1, 2), hexes=("a", "b"), ok=True):
    return {"total": total, "rec_start_utc": start, "lat": lat, "lon": -75.0, "fid1": fid[0], "fid2": fid[1],
            "hex1": hexes[0], "hex2": hexes[1], "trace_check": {"consistent": ok}}


def _search(folder, rows, pairs):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ranked.json").write_text(json.dumps(rows))
    np.savez(folder / "pairs_quiet.npz", lat=np.zeros(pairs))
    return folder


def _ev(verdict="ambiguous: the evidence could be luck (0.62 other answers expected to reach it)", best=0, **more):
    answers = [{"answer": i, "lat": lat, "lon": -75.0, "rec_start_utc": 1000.0, "window": "given", "p_luck": 0.3,
                "evidence": 4.0, "members": [i], "in_region": True, "unheard": []}
               for i, lat in enumerate((40.0, 41.0))]
    fin = [{"lat": a["lat"], "lon": a["lon"], "rec_start_utc": 1000.0} for a in answers]
    return {"verdict": verdict, "best": best, "tied": [] if best is None else [best], "answers": answers,
            "finalists": fin, "best_p_luck": 1.0 if best is None else 0.3, "e_others": 0.62, "scans": [], **more}


# the day: two wrong pairs sound better than the right one, one worse; 3,483 pairs, 8 of them at the given start
DAY = [_row(19.3, 5000.0, 41.2, (7, 8), ("c", "d")), _row(19.2, 5000.0, 41.2, (7, 8), ("c", "d")),
       _row(19.1, 9000.0, 27.2, (5, 6), ("e", "f")), _row(18.9, fid=(3, 4)),
       _row(18.8, 7000.0, 36.9, (9, 10), ("g", "h"))]
HERE = [_row(18.9), _row(12.9, lat=41.0, hexes=("x", "y")), _row(20.0, lat=39.0, hexes=("p", "q"), ok=False)]


def test_expected_by_luck(tmp_path):
    c, w = _search(tmp_path / "C-a", HERE, 8), _search(tmp_path, DAY, 3483)
    d = whole_day.compare(c, w, _ev())
    assert (d["answer"], d["better"], d["pairs"], d["pairs_day"]) == (0, 2, 8, 3483)    # a pair of flights counts once
    assert d["expected"] == pytest.approx(3 * 8 / 3483) and d["located"]
    _search(tmp_path / "C-a", HERE, 200)                     # half an hour either way: many more pairs, not enough
    assert not whole_day.compare(c, w, _ev())["located"]


@pytest.mark.parametrize("why, ev", [
    ("already decided", _ev("located")),
    ("tested, and nothing confirmed", _ev("not located: no candidate confirms a hold-out", None)),
    ("the other fly-overs prefer another place", _ev(best=1)),
    ("its start does no better than others", _ev(scans=[{"answer": 0, "flagged": True}])),
])
def test_it_says_nothing_when(tmp_path, why, ev):
    c, w = _search(tmp_path / "C-a", HERE, 8), _search(tmp_path, DAY, 3483)
    assert whole_day.supported(c, ev) is None and whole_day.compare(c, w, ev) is None


def test_it_says_nothing_with_an_unheard_aircraft_or_outside_the_region(tmp_path):
    c = _search(tmp_path / "C-a", HERE, 8)
    for k, v in (("unheard", [{"icao": "x"}]), ("in_region", False)):
        ev = _ev()
        ev["answers"][0][k] = v
        assert whole_day.supported(c, ev) is None


def test_a_place_no_better_than_luck_does_not_stop_it(tmp_path):
    """Oyster Bay's exact start: another place is best by the other fly-overs, but 1.5 such are expected by luck."""
    c, w = _search(tmp_path / "C-a", HERE, 8), _search(tmp_path, DAY, 3483)
    ev = _ev("ambiguous: the evidence could be luck (1.47 other answers expected to reach it)", best=1, e_others=1.47)
    d = whole_day.compare(c, w, ev)
    assert d["answer"] == 0 and d["located"]
    res = kt_verdict.decide("C", ev, None, 15.0, day=d)
    assert res["row"] == 1 and res["located"]["lat"] == 40.0
    assert whole_day.compare(c, w, {**ev, "e_others": 0.99}) is None


def test_no_day_search_or_a_pair_it_did_not_reach(tmp_path):
    """Step 4 refines the day's 100 best pairs only: a pair not among them can't be ranked."""
    c = _search(tmp_path / "C-a", HERE, 8)
    assert whole_day.compare(c, tmp_path, _ev()) is None
    _search(tmp_path, [r for r in DAY if r["hex1"] != "a"], 3483)
    assert whole_day.compare(c, tmp_path, _ev()) is None


def test_two_flyovers_only(tmp_path):
    """No other fly-over to test: the sound alone may still decide."""
    c, w = _search(tmp_path / "C-a", HERE, 8), _search(tmp_path, DAY, 3483)
    ev = _ev("not located: no hold-out to test", None)
    res = kt_verdict.decide("C", ev, None, 15.0, day=whole_day.compare(c, w, ev))
    assert res["row"] == 1 and res["located"]["lat"] == 40.0
    assert res["verdict"].startswith("located (given time) by its sound: 0.0069 wrong pairs of flights expected to fit "
                                     "as well at the given time (2 of the day's 3483 do); mode A not run")


def test_the_verdict_keeps_a_conflict_with_mode_a(tmp_path):
    c, w = _search(tmp_path / "C-a", HERE, 8), _search(tmp_path, DAY, 3483)
    hold = {"verdict": "located", "finalists": [0], "candidates": [{"lat": 41.5, "lon": -75.0, "rec_start_utc": 1e3}]}
    res = kt_verdict.decide("C", _ev(), hold, 15.0, day=whole_day.compare(c, w, _ev()))
    assert res["row"] == 2 and res["located"] is None


def test_not_enough_leaves_the_verdict_as_it_was(tmp_path):
    c, w = _search(tmp_path / "C-a", HERE, 200), _search(tmp_path, DAY, 3483)
    d = whole_day.compare(c, w, _ev())
    with_day, without = (kt_verdict.decide("C", _ev(), None, 1800.0, day=x) for x in (d, None))
    assert with_day["verdict"] == without["verdict"] and with_day["located"] is None and with_day["whole_day"] == d
