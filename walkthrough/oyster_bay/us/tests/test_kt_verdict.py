"""v3.2 PR-5c, v3.2.1 (no decoys), v3.3 PR-A: the verdict's table itself (kt_verdict.decide), row by row on hand-made
evidence, and mode A's state as the verdict reads it. Mode K's end-to-end runs on kt_world's recording (two passes
worth one hold-out, three locate, a start 1 h off has nothing to test) are parked with K
(parked/mode_k/tests/test_kt_verdict_e2e.py, PARKED_MODE_K.md)."""
import json

import kt_verdict
import pytest

# ---- the table (kt_verdict.decide), row by row, on hand-made evidence ------------------------------------------------

def _ev(verdict="located", p=0.001, flagged=False, start=1000.0):
    ans = {"lat": 40.0, "lon": -75.0, "rec_start_utc": start, "window": "given", "p_luck": p, "evidence": 7.0,
           "members": [0]}
    return {"verdict": verdict, "best": None if p >= 1.0 else 0, "answers": [ans], "best_p_luck": p, "e_others": 0.1,
            "scan": {"best_offset": 90.0 if flagged else 1.0, "best_in": 1.0, "best_out": 2.0 if flagged else 0.5,
                     "out_minus_in": 1.0 if flagged else -0.5, "flagged": flagged, "tau": 3.0, "inside": 7.0,
                     "pad": 60.0},
            "audio_margin": {"top": 0.02}}


def _hold(verdict="located", lat=40.0, start=1000.0):
    return {"verdict": verdict, "finalists": [0], "candidates": [{"lat": lat, "lon": -75.0, "rec_start_utc": start}]}


@pytest.mark.parametrize("ev, hold, row, text", [
    (_ev("not located", p=1.0), None, 3, "not located (nothing to test at the given time: no answer confirms "
                                         "anything); mode C: not located; " + kt_verdict.A_NOT_RUN),
    (_ev("not located", p=1.0), _hold("ambiguous"), 3, "ambiguous (mode A's verdict); mode C: not located (nothing "
                                                       "to test at the given time: no answer confirms anything)"),
    (_ev(flagged=True), None, 4, "not located; the given time is not supported (the offset scan peaks at +90 s, "
                                 "outside +-7 s); best offset +90 s (offset scan); " + kt_verdict.A_NOT_RUN),
    (_ev(flagged=True), _hold(), 4, "located (mode A's verdict); the given time is not supported (the offset scan "
                                    "peaks at +90 s, outside +-7 s); best offset +90 s (offset scan)"),
    (_ev(), _hold(lat=41.0), 2, "conflict: given time suspect; nothing located (mode C and mode A are located "
                                "111.0 km apart, starts +0 s apart)"),
    (_ev(), _hold(start=1100.0), 2, "conflict: given time suspect; nothing located (mode C and mode A are located "
                                    "0.0 km apart, starts -100 s apart)"),
    (_ev(), _hold(), 1, "located (given time); mode A: located"),
    (_ev(), _hold("ambiguous"), 1, "located (given time); mode A: ambiguous"),
    (_ev(), None, 1, "located (given time); " + kt_verdict.A_NOT_RUN),
    (_ev("ambiguous"), None, 3, "ambiguous (mode C's verdict); " + kt_verdict.A_NOT_RUN),
    (_ev("ambiguous"), _hold(), 3, "located (mode A's verdict); mode C: ambiguous"),
])
def test_the_verdict_table(ev, hold, row, text):
    res = kt_verdict.decide("C", ev, hold, 3.0)
    assert res["row"] == row and res["verdict"] == text
    assert (res["located"] is not None) == (row == 1) and res["mode_a"]["ran"] == (hold is not None)
    assert res["audio_margin"] == {"given": 0.02} and "decoys" not in res and "decoy_p_luck" not in res


def test_mode_a_state_tells_ran_without_a_result_from_not_run_and_stopped(tmp_path):
    """Review of dev/v32-h: mode A "ran" when its step 5 wrote no holdout.json (no finalist), which is not "not run";
    with no config.json (the picker stopped: the K fallback) it is "stopped at the picker", which WITH_A cannot run."""
    work, data, rec = tmp_path / "us" / "R", tmp_path, tmp_path / "rec"
    work.mkdir(parents=True)
    rec.mkdir()
    st = lambda: kt_verdict.mode_a_state(work, data, "R", rec)
    assert st() == (None, None, kt_verdict.A_STOPPED)                          # no config.json
    (rec / "config.json").write_text("{}")
    assert st() == (None, None, kt_verdict.A_NOT_RUN)
    (work / "holdout_diag.json").write_text("{}")
    assert st() == (None, kt_verdict.A_NO_RESULT, kt_verdict.A_NOT_RUN)
    (data / "R.holdout.log").write_text("mode ...\nVERDICT: not located: no candidate reproduces the traced curves\n")
    assert st()[1] == "not located: no candidate reproduces the traced curves"
    (work / "holdout.json").write_text(json.dumps(_hold()))
    assert st()[0] == _hold() and st()[1] is None
    res = kt_verdict.decide("C", _ev("ambiguous"), None, 3.0, "not located: no candidate", kt_verdict.A_NOT_RUN)
    assert res["row"] == 3 and res["mode_a"]["ran"] is True
    assert res["verdict"] == "not located: no candidate (mode A's verdict); mode C: ambiguous"
    res = kt_verdict.decide("K", _ev(), None, 3.0, None, kt_verdict.A_STOPPED)
    assert res["verdict"] == "located (given time); " + kt_verdict.A_STOPPED and res["mode_a"]["ran"] is False
