"""outcome.py: one plain line for every way a run can end."""
import json

import pytest

import outcome

T = 1712418170.0                                          # 2024-04-06 15:42:50 UTC (the example in ./locate's help)


def cand(lat=40.0, lon=-75.0, t=T):
    return {"lat": lat, "lon": lon, "rec_start_utc": t}


def put(folder, name, obj):
    p = folder / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


HOLD = [("located", [0], "located: 40.00000, -75.00000, recording started 2024-04-06 15:42:50 UTC (the flights match"),
        ("located (audio only)", [0],
         "located: 40.00000, -75.00000, recording started 2024-04-06 15:42:50 UTC (the best match by sound alone"),
        ("ambiguous: 2 candidates have the same hold-out evidence", [0, 1],
         "ambiguous: 2 places fit equally well (40.00000, -75.00000; 41.00000, -76.00000)"),
        ("ambiguous: the evidence could be luck (1.20 other finalists expected to reach it)", [0],
         "ambiguous: one place fits best, but the match could be luck (best guess 40.00000, -75.00000)"),
        ("not located: no candidate confirms a hold-out", [], "not located: no place also explains another fly-over"),
        ("not located: no hold-out and audio margin < 10 %", [], "not located: only two fly-overs to go by")]


@pytest.mark.parametrize("verdict,fin,want", HOLD)
def test_without_a_start_time(tmp_path, verdict, fin, want):
    put(tmp_path, "holdout.json", {"verdict": verdict, "finalists": fin, "candidates": [cand(), cand(41.0, -76.0)]})
    assert outcome.line(outcome.write(tmp_path)).startswith(want)
    assert json.loads((tmp_path / "outcome.json").read_text())["line"].startswith(want)


GIVEN = [({"verdict": "located (given time); mode A not run", "located": cand()}, "located: 40.00000, -75.00000"),
         ({"verdict": "not located (mode K is parked ...)", "located": None, "kept": 1},
          "not located: too few usable fly-overs (the sound holds 1"),
         ({"verdict": "conflict: given time suspect; nothing located", "located": None, "row": 2, "best_p_luck": 0.01},
          "not located: the given start time leads to one place and the sound alone to another"),
         ({"verdict": "not located; the given time is not supported", "located": None, "row": 4, "best_p_luck": 0.1},
          "not located: the flights don't support the given start time"),
         ({"verdict": "not located (nothing to test ...)", "located": None, "row": 3, "best_p_luck": 1.0},
          "not located: no place at the given start time also explains another fly-over"),
         ({"verdict": "not located (nothing to test ...", "located": None, "row": 3, "best_p_luck": 1.0,
           "kc_verdict": "not located: no candidate reproduces the traced curves"},
          "not located: at the given start time, no pair of flights matches the sound"),
         ({"verdict": "located (given time) by its sound: ...", "located": cand(), "row": 1, "best_p_luck": 0.3,
           "kc_verdict": "ambiguous", "whole_day": {"expected": 0.0069, "located": True}},
          "located: 40.00000, -75.00000, recording started 2024-04-06 15:42:50 UTC (the flights at the given start "
          "time match the sound, which luck would do about 1 time in 145)"),
         ({"verdict": "ambiguous: 2 answers ...", "kc_verdict": "ambiguous: 2 answers", "located": None, "row": 3,
           "best_p_luck": 0.1, "kc_answer": cand()}, "ambiguous: more than one place fits at the given start time")]


@pytest.mark.parametrize("res,want", GIVEN)
def test_with_a_start_time(tmp_path, res, want):
    put(tmp_path, "result_k.json", res)
    put(tmp_path, "holdout.json", {"verdict": "located", "finalists": [0], "candidates": [cand(1, 1)]})   # unchecked
    assert outcome.line(outcome.read(tmp_path)).startswith(want)


def test_a_run_that_stopped_and_one_that_did_not_finish(tmp_path):
    put(tmp_path / "a", "stopped.json", {"verdict": "not located: too many flights to search (x)",
                                         "reason": "too many flights to search", "detail": "x"})
    put(tmp_path / "a", "ranked.json", [cand()])                       # partial work is never an answer
    assert outcome.line(outcome.read(tmp_path / "a")) == "not located: too many flights to search (x)"
    put(tmp_path / "b", "ranked.json", [cand()])
    assert outcome.write(tmp_path / "b") is None and "did not finish" in outcome.line(None)
    put(tmp_path / "c", "holdout_diag.json", {"finalists": 0})
    assert outcome.line(outcome.read(tmp_path / "c")) == "not located: no pair of flights matches the sound"


def test_searches_left_out_are_mentioned(tmp_path):
    put(tmp_path, "holdout.json", {"verdict": "located", "finalists": [0], "candidates": [cand()],
                                   "searches_planned": 6})
    put(tmp_path, "limit.json", {"searches": {"": {}, "S2": {}}})
    put(tmp_path, "S3/skipped.json", {})
    assert outcome.line(outcome.read(tmp_path)).endswith("[4 of the searches left out to stay within the run limit]")


def test_slides_are_drawn_without_a_map_server(monkeypatch, tmp_path, capsys):
    """A background tile that can't be had is grey, asked for once, and never an error: the answer is already known."""
    import numpy as np
    import slides

    import common

    from flyloc import net
    calls = []

    def down(url, *a, **k):
        calls.append(url)
        raise OSError("no route")
    monkeypatch.setattr(net, "download", down)
    monkeypatch.setattr(net, "download_many", down)
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(slides, "NO_MAP", set())
    slides.prefetch_tiles("light", 5, [(1, 2)])
    a, b = slides.tile("light", 5, 1, 2), slides.tile("light", 5, 1, 3)
    assert a.shape == (256, 256, 3) and np.array_equal(a, b) and len(calls) == 2
    assert "drawn without it" in capsys.readouterr().out
