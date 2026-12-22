"""v3.2 PR-5a (modes.py): the inputs.json schema, mode selection at its boundaries, the alternative sets, the K/C
work folder, and what common.py does with INPUTS. The times, offsets and tolerances here are synthetic (choice)."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from conftest import US, write_recording

import common

import modes
import settings

T0 = float(np.datetime64("2024-01-01T12:00:00", "s").astype("int64"))
ISO = "2024-01-01T12:00:00Z"
SALT = bytes(16)                         # a fixed test salt (kc_salt makes a random one per WALK_DATA)


def _inp(**kw):
    return modes.validate({"start_utc": ISO, "tol_s": 60.0, **kw})


# ---- the schema --------------------------------------------------------------------------------------------------

def test_minimal_inputs_are_normalised():
    assert _inp() == {"start_utc": T0, "tol_s": 60.0, "alternatives": [], "region": None, "source": ""}


def test_start_as_iso_or_epoch_is_the_same_start():
    for s in (ISO, "2024-01-01T12:00:00", "2024-01-01T12:00:00.000Z", "2024-01-01T12:00", T0, int(T0)):
        assert modes.validate({"start_utc": s, "tol_s": 3})["start_utc"] == T0, s
    assert modes.parse_start("2024-01-01T12:00:00.25Z") == T0 + 0.25


@pytest.mark.parametrize("bad", ["2024-01-01 12:00:00", "2024-01-01T12:00:00+02:00", "2024-01-01", "noon", True,
                                 float("nan"), float("inf"), None, [T0], "2024-13-45T12:00:00Z",
                                 "2024-02-30T12:00:00Z", "2024-01-01T25:00:00Z"])
def test_bad_start_is_refused(bad):
    with pytest.raises(modes.InputsError, match="start_utc"):
        modes.validate({"start_utc": bad, "tol_s": 3})


@pytest.mark.parametrize("raw, what", [
    ({"tol_s": 3}, "start_utc is required"),
    ({"start_utc": ISO}, "tol_s is required"),
    ({"start_utc": ISO, "tol_s": -1}, "tol_s"),
    ({"start_utc": ISO, "tol_s": "3"}, "tol_s"),
    ({"start_utc": ISO, "tol_s": True}, "tol_s"),
    ({"start_utc": ISO, "tol_s": 3, "clock": 1}, "unknown key"),
    ({"start_utc": ISO, "tol_s": 3, "Region": None}, "unknown key"),
    ({"start_utc": ISO, "tol_s": 3, "alternatives": {"offset_s": 1}}, "alternatives"),
    ({"start_utc": ISO, "tol_s": 3, "alternatives": [3600]}, "alternatives\\[0\\]"),
    ({"start_utc": ISO, "tol_s": 3, "alternatives": [{"why": "x"}]}, "offset_s is required"),
    ({"start_utc": ISO, "tol_s": 3, "alternatives": [{"offset_s": 1, "note": "x"}]}, "unknown key"),
    ({"start_utc": ISO, "tol_s": 3, "alternatives": [{"offset_s": 1, "why": 2}]}, "why"),
    ({"start_utc": ISO, "tol_s": 3, "alternatives": [{"offset_s": 1, "tol_s": -2}]}, "tol_s"),
    ({"start_utc": ISO, "tol_s": 3, "region": [40, -75, 39, -74]}, "region"),
    ({"start_utc": ISO, "tol_s": 3, "region": [40, -75, 41]}, "region"),
    ({"start_utc": ISO, "tol_s": 3, "region": [40, -200, 41, -74]}, "region"),
    ({"start_utc": ISO, "tol_s": 3, "source": 5}, "source"),
    ([ISO, 3], "one JSON object"),
])
def test_schema_refuses(raw, what):
    with pytest.raises(modes.InputsError, match=what):
        modes.validate(raw)


def test_full_inputs():
    inp = _inp(alternatives=[{"offset_s": 3600, "why": "DST"}, {"offset_s": -2400, "why": "", "tol_s": 5},
                             {"offset_s": 7200, "tol_s": None}],
               region=[38, -100, 42, -90], source="file stamp")
    assert inp["alternatives"] == [{"offset_s": 3600.0, "why": "DST"}, {"offset_s": -2400.0, "why": "", "tol_s": 5.0},
                                   {"offset_s": 7200.0, "why": ""}]
    assert inp["region"] == [38.0, -100.0, 42.0, -90.0] and inp["source"] == "file stamp"
    assert modes.validate({"start_utc": ISO, "tol_s": 60, "alternatives": None, "region": None})["alternatives"] == []


def test_load_reads_a_file(tmp_path):
    p = tmp_path / "inputs.json"
    p.write_text(json.dumps({"start_utc": ISO, "tol_s": 60}))
    assert modes.load(p) == _inp()
    p.write_text("{nope")
    with pytest.raises(modes.InputsError, match="not JSON"):
        modes.load(p)


def test_hash_ignores_how_the_inputs_are_written():
    a = modes.validate({"tol_s": 60, "start_utc": ISO, "source": "x"})
    b = modes.validate({"source": "x", "start_utc": T0, "tol_s": 60.0, "alternatives": [], "region": None})
    h = modes.input_hash(a, SALT)
    assert h == modes.input_hash(b, SALT) and len(h) == modes.HASH_LEN
    assert h != modes.input_hash(modes.validate({"tol_s": 61, "start_utc": ISO, "source": "x"}), SALT)
    assert h != modes.input_hash(modes.validate({"tol_s": 60, "start_utc": T0 + 1, "source": "x"}), SALT)


def test_the_hash_is_salted():
    """PLAN_v3.2: low-entropy answer-bearing data is never hashed unsalted. Without the salt the tag is not the
    plain SHA-256 of the inputs, and another salt gives another tag; no salt is refused."""
    import hashlib
    inp = _inp()
    blob = json.dumps(inp, sort_keys=True, separators=(",", ":"))
    h = modes.input_hash(inp, SALT)
    assert h != hashlib.sha256(blob.encode()).hexdigest()[:modes.HASH_LEN]
    assert h != modes.input_hash(inp, bytes([1] * 16))
    for bad in (b"", None):
        with pytest.raises(ValueError, match="salt"):
            modes.input_hash(inp, bad)


def test_kc_salt_is_made_once_and_kept(tmp_path):
    s1 = modes.kc_salt(tmp_path / "w")
    f = tmp_path / "w" / modes.SALT_FILE
    assert len(s1) == modes.SALT_BYTES == 16 and f.stat().st_mode & 0o077 == 0
    assert modes.kc_salt(tmp_path / "w") == s1 and modes.kc_salt(tmp_path / "v") != s1
    f.write_text("abc\n")
    with pytest.raises(SystemExit, match="salt"):
        modes.kc_salt(tmp_path / "w")


def test_modes_data_dir_is_commons():
    for env in ({"WALK_DATA": "/x/w", "FLYOVER_DATA": "/x/f"}, {"WALK_DATA": "", "FLYOVER_DATA": "/x/f"}, {}):
        assert modes.data_dir(env) == common.data_dir(env)


# ---- mode selection ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tol, mode, k", [(0.0, "C", True), (3.0, "C", True), (15.0, "C", True),
                                          (15.000001, "C", False), (60.0, "C", False), (3600.0, "C", False),
                                          (3600.000001, "A", False), (86400.0, "A", False)])
def test_mode_boundaries(tol, mode, k):
    """v3.2.1: every tolerance up to an hour is C's (exact times too); beyond an hour mode A is needed. v3.3 PR-A: k
    marks what was mode K's fallback (tol <= 15 s); K is parked, so no tolerance has a K run any more."""
    assert modes.mode_of(tol) == mode
    p = modes.plan(_inp(tol_s=tol), salt=SALT)
    assert p["primary"] == mode and p["a_needed"] == (mode == "A")
    assert [r["mode"] for r in p["runs"]] == ([] if mode == "A" else [mode])
    assert "fallback" not in p
    with pytest.raises(modes.InputsError, match="mode K is parked"):
        modes.select_run(_inp(tol_s=tol), "K", salt=SALT)
    if mode == "C":
        assert modes.select_run(_inp(tol_s=tol), salt=SALT)["mode"] == "C"      # no mode: C


def test_boundaries_are_the_settings():
    assert settings.K_MAX_TOL == 15.0 and settings.C_MAX_TOL == 3600.0 and settings.KC_VERSION == "v3.3"
    assert settings.QUIET_R["prop"] / (2 * 100.0) == settings.K_MAX_TOL          # 2 v tau = QUIET_R at 100 m/s
    assert settings.PIPELINE_VERSION == settings.KC_VERSION                      # v3.3: one version for both


def test_mode_k_is_parked():
    """v3.3 PR-A (PARKED_MODE_K.md): K_ENABLED is False and no plan selects K, whatever the tolerances, so reviving K
    takes a code change, not a setting or an environment variable."""
    assert settings.K_ENABLED is False
    for inp in (_inp(tol_s=0.0), _inp(tol_s=3.0), _inp(tol_s=15.0), _inp(tol_s=7200),
                _inp(alternatives=[{"offset_s": 3600, "why": "a", "tol_s": 3}, {"offset_s": -60, "why": "b",
                                                                                 "tol_s": 15}])):
        p = modes.plan(inp, salt=SALT)
        assert "fallback" not in p and all(r["mode"] == "C" for r in p["runs"])
        assert all(w["mode"] != "K" for r in p["runs"] for w in r["windows"])
    assert not hasattr(modes, "k_base") and not hasattr(modes, "write_k_base") and not hasattr(modes, "K_BASE")


def test_no_inputs_is_mode_a():
    """Without INPUTS, common.py reaches nothing of modes.py: no run, no windows, mode A's folder."""
    assert common.RUN is None and common.WINDOWS == () and common.WORK == common.WORK_A == common.DATA / "us" / \
        common.NAME


def test_c_run_over_the_union_of_its_windows():
    p = modes.plan(_inp(alternatives=[{"offset_s": 3600, "why": "DST"}, {"offset_s": -2400, "why": "stamp"}]),
                   salt=SALT)
    (run,) = p["runs"]
    assert run["mode"] == "C" and run["tag"] == f"C-{p['hash']}"
    assert modes.clock_windows(run) == ((T0, 60.0), (T0 + 3600, 60.0), (T0 - 2400, 60.0))
    assert [w["label"] for w in run["windows"]] == ["given", "+3600 s (DST)", "-2400 s (stamp)"]


def test_alternatives_run_by_their_own_tolerance():
    """v3.2.1: one C run over every start up to an hour; one beyond an hour is mode A's (and makes it needed). v3.3
    PR-A: no K fallback (mode K is parked)."""
    inp = _inp(alternatives=[{"offset_s": 3600, "why": "a", "tol_s": 3}, {"offset_s": 7200, "why": "b"},
                             {"offset_s": -3600, "why": "c", "tol_s": 5000}])
    p = modes.plan(inp, salt=SALT)
    assert [(r["mode"], [w["offset_s"] for w in r["windows"]]) for r in p["runs"]] == [("C", [0.0, 3600.0, 7200.0])]
    assert "fallback" not in p and p["a_needed"]
    assert any("tol 5000 s" in n for n in p["notes"])
    assert modes.select_run(inp, salt=SALT)["windows"][2]["offset_s"] == 7200.0
    assert modes.select_run(inp, "c", salt=SALT)["tag"].startswith("C-")
    with pytest.raises(modes.InputsError, match="mode K is parked"):
        modes.select_run(inp, "K", salt=SALT)
    with pytest.raises(modes.InputsError, match="INPUTS_MODE='A'"):
        modes.select_run(inp, "A", salt=SALT)


def test_beyond_an_hour_a_runs_plus_the_explicit_alternatives():
    inp = modes.validate({"start_utc": ISO, "tol_s": 7200, "alternatives": [
        {"offset_s": 3600, "why": "DST", "tol_s": 60}, {"offset_s": 14400, "why": "EDT", "tol_s": 10},
        {"offset_s": -3600, "why": "inherits 7200 s"}]})
    p = modes.plan(inp, salt=SALT)
    assert p["primary"] == "A" and p["a_needed"]
    assert [(r["mode"], [w["offset_s"] for w in r["windows"]]) for r in p["runs"]] == [("C", [3600.0, 14400.0])]
    assert "fallback" not in p
    assert all(w["label"] != "given" for r in p["runs"] for w in r["windows"])
    assert len(p["notes"]) == 2
    with pytest.raises(modes.InputsError, match="no C run"):
        modes.select_run(modes.validate({"start_utc": ISO, "tol_s": 7200}), salt=SALT)


# ---- the alternative sets ----------------------------------------------------------------------------------------

def test_hour_set():
    hs = modes.hour_set()
    assert [a["offset_s"] / 3600 for a in hs] == [-1, 1, 4, 5, 6, 7]
    assert [a["offset_s"] / 3600 for a in modes.hour_set(pst=True)][-1] == 8
    assert modes.hour_set(dst=False, local_as_utc=False) == []
    assert all(a["why"] for a in modes.hour_set(pst=True))


def test_hour_set_undoes_the_blind_protocols_mistake():
    """PLAN_v3.2 §4: 'local time entered as UTC, -k h': given = true - k h. One alternative is then the true start."""
    true = T0
    for k in (4, 5, 6, 7):
        given = true - k * 3600
        assert true in [given + a["offset_s"] for a in modes.hour_set()]
    given = true + 2400.0                                          # the file's end time taken as its start
    assert true in [given + a["offset_s"] for a in modes.stamp_minus_length(2400.0)]


def test_expand_is_the_product_without_the_given_start():
    alts = modes.expand(modes.stamp_minus_length(2400), modes.hour_set())
    offs = [a["offset_s"] for a in alts]
    want = {s + h for s in (0.0, -2400.0) for h in (0.0, -3600.0, 3600.0, 4 * 3600.0, 5 * 3600.0, 6 * 3600.0,
                                                     7 * 3600.0)} - {0.0}
    assert set(offs) == want and len(offs) == len(want) == 13
    assert alts[0] == {"offset_s": -3600.0, "why": "DST, 1 h ahead"}
    assert next(a for a in alts if a["offset_s"] == -2400 + 4 * 3600)["why"] == \
        "stamp is the end of the recording; local time (UTC-4) read as UTC"
    assert modes.expand([{"offset_s": 60.0, "why": "a"}], [{"offset_s": -60.0, "why": "b"}]) == \
        [{"offset_s": -60.0, "why": "b"}, {"offset_s": 60.0, "why": "a"}]      # 60 - 60 = the given start: left out
    modes.validate({"start_utc": ISO, "tol_s": 60, "alternatives": alts})     # the helper's output is valid input


def test_expand_keeps_both_reasons_when_two_mistakes_give_one_start():
    alts = modes.expand(modes.stamp_minus_length(3600), modes.hour_set())     # L = 1 h: stamp - L = DST 1 h ahead
    assert [a["why"] for a in alts if a["offset_s"] == -3600.0] == \
        ["DST, 1 h ahead or stamp is the end of the recording"]
    assert len({a["offset_s"] for a in alts}) == len(alts)


# ---- the windows, for steps 2, 4 and 5 ---------------------------------------------------------------------------

E = {"t_rec": 600.0, "t_tol": 5.0, "d_min": 500.0, "d_max": 3000.0}


def _v31_mask(t, e, start, tol):
    """step2_pairs.prefilter's `if CLOCK:` test, as written there."""
    t_heard = start + e["t_rec"]
    pad = tol + e.get("t_tol", 5.0) + settings.CLOCK_SLACK
    return (t >= t_heard - pad - e["d_max"] / settings.C) & (t <= t_heard + pad - e["d_min"] / settings.C)


def test_one_window_is_v31s_clock_test_and_more_are_the_union():
    t = T0 + np.random.default_rng(4).uniform(-9000, 9000, 20000)
    one = modes.heard_in_windows(t, E, [(T0, 60.0)])
    assert np.array_equal(one, _v31_mask(t, E, T0, 60.0)) and one.any()
    wins = [(T0, 60.0), (T0 + 3600, 30.0), (T0 - 2400, 200.0)]
    union = modes.heard_in_windows(t, E, wins)
    assert np.array_equal(union, np.logical_or.reduce([_v31_mask(t, E, s, w) for s, w in wins]))
    assert not modes.heard_in_windows(t, E, []).any()


def test_a_pair_must_fit_one_window_with_both_planes():
    e2 = dict(E, t_rec=1500.0)
    dA, dB, half = np.full(3, 1000.0), np.full(3, 1500.0), np.zeros(3)
    ta = T0 + E["t_rec"] - dA / settings.C + np.array([0.0, 0.0, 3600.0])       # A on the given clock, A, A + 1 h
    tb = T0 + e2["t_rec"] - dB / settings.C + np.array([0.0, 3600.0, 3600.0])   # B on it, B + 1 h, B + 1 h
    wins = [(T0, 20.0), (T0 + 3600, 20.0)]
    assert modes.pair_in_windows(ta, dA, E, tb, dB, e2, half, wins).tolist() == [True, False, True]
    assert modes.pair_in_windows(ta, dA, E, tb, dB, e2, half, wins[:1]).tolist() == [True, False, False]


def test_scorer_clock_is_the_given_one_plus_slack():
    assert modes.scorer_clocks([(T0, 60.0)]) == [(T0, 60.0 + settings.CLOCK_SLACK)]
    wins = [(T0 + 3600, 60.0), (T0, 60.0), (T0 + 100, 60.0)]                # the last two overlap: one span
    assert modes.merged_clocks(wins) == [(T0 - 60, T0 + 160), (T0 + 3540, T0 + 3660)]
    clocks = modes.scorer_clocks(wins)
    assert clocks == [(T0 + 50, 110.0 + settings.CLOCK_SLACK), (T0 + 3600, 60.0 + settings.CLOCK_SLACK)]
    assert modes.window_spans(wins).tolist() == [1, 0, 0]


def test_pair_window_is_the_window_both_planes_fit():
    """Two windows whose pads nearly touch (tau 600 s, starts 1220 s apart): plane A's implied start (-605 s) is
    nearest the given window, plane B's (-1300 s) only fits the other, and so does the pair (a strip, whose spread
    widens the test). The pair is that window's, not the window plane A alone is nearest (as a v3.2 PR-5a review
    found step 4 did)."""
    e2 = dict(E, t_rec=1500.0)
    dA, dB, half = np.array([1000.0, 1000.0]), np.array([1500.0, 1500.0]), np.array([1100.0, 0.0])
    ta = T0 + E["t_rec"] - dA / settings.C + np.array([-605.0, 0.0])
    tb = T0 + e2["t_rec"] - dB / settings.C + np.array([-1300.0, 0.0])
    wins = [(T0, 600.0), (T0 - 1220.0, 600.0)]
    assert modes.pair_window(ta, dA, E, tb, dB, e2, half, wins).tolist() == [1, 0]
    assert modes.pair_window(ta, dA, E, tb, dB, e2, half, wins[:1]).tolist() == [-1, 0]
    assert modes.window_spans(wins).tolist() == [1, 0]                      # merged_clocks sorts by start
    # both fit: the window whose start is nearest (the larger of the two offsets)
    both = [(T0 - 50.0, 600.0), (T0 + 10.0, 600.0)]
    ta0, tb0 = ta[1:], tb[1:]
    assert modes.pair_window(ta0, dA[1:], E, tb0, dB[1:], e2, half[1:], both).tolist() == [1]
    assert modes.pair_in_windows(ta, dA, E, tb, dB, e2, half, wins).tolist() == [True, True]


def test_kc_verdict_never_says_located_before_pr5c():
    """PLAN_v3.2 §1.4: no K/C "located" without the extra hold-outs, the offset scan and mode A when it ran. Every
    v3.1.1 verdict step 5 can write: a "located..." is reported unchecked, the others are kept."""
    import re
    run = modes.select_run(_inp(), salt=SALT)
    src = (US / "step5_holdout.py").read_text()
    said = set(re.findall(r'verdict = (?:f?"([^"]*)"|"([^"]*)" if)', src))
    texts = {a or b for a, b in said} | {"located (audio only)", "not located: no hold-out and audio margin < 10 %"}
    assert {"located", "located (audio only)"} <= texts
    for v in texts:
        out = modes.kc_verdict(run, v)
        assert not out.startswith("located") and not re.match(r"^\s*located", out)
        assert out == v if not v.startswith("located") else out.startswith("unchecked") and out.endswith(v)
    # step 5 maps the verdict before it prints it or writes holdout.json, and records it was not checked
    i = src.index("verdict = kc_verdict(RUN, verdict)")
    assert i < src.index('print(f"VERDICT: {verdict}")') and i < src.index('write_json(WORK / "holdout.json"')
    assert '"verdict_checked": False' in src


def test_window_of_a_finalist():
    run = modes.select_run(_inp(alternatives=[{"offset_s": 3600, "why": "DST"}]), salt=SALT)
    slack = settings.CLOCK_SLACK
    assert modes.window_of(T0 + 60 + slack, run) == 0
    assert modes.window_of(T0 + 60 + slack + 0.01, run) is None
    assert modes.window_of(T0 + 3600 - 30, run) == 1
    assert modes.describe(run)["windows"][1] == {"label": "+3600 s (DST)", "offset_s": 3600.0, "tol_s": 60.0,
                                                 "searched": True}
    assert modes.describe(run)["pipeline_version"] == settings.KC_VERSION and "decoy" not in modes.describe(run)
    assert "inputs_hash" not in modes.describe(run) and run["hash"] not in json.dumps(modes.describe(run))


# ---- the ADS-B day -----------------------------------------------------------------------------------------------

def test_day_check_refuses_a_given_start_off_the_day():
    for start in (T0 * 1000.0, T0 + 3 * 86400, T0 - 86400):     # an epoch in ms, another date
        run = modes.select_run(modes.validate({"start_utc": start, "tol_s": 60}), salt=SALT)
        with pytest.raises(modes.InputsError, match="ADS-B day 2024-01-01"):
            modes.day_check(run, "2024-01-01", 2400.0)
    run = modes.select_run(_inp(), salt=SALT)
    assert modes.day_check(run, "2024-01-01", 2400.0) == [] and run["windows"][0]["searched"]


def test_day_check_leaves_out_an_alternative_off_the_day():
    """An evening recording: the +4..+8 h alternatives cross UTC midnight. Off the day: not searched (no traffic),
    with a note, and neither step 2's windows nor step 5's window_of use it. Crossing midnight: searched, noted."""
    late = T0 + 9.5 * 3600                                      # 21:30 UTC
    alts = [{"offset_s": 1800.0, "why": "a"}, {"offset_s": 4 * 3600.0, "why": "b"}]
    run = modes.select_run(modes.validate({"start_utc": late, "tol_s": 60, "alternatives": alts}), salt=SALT)
    notes = modes.day_check(run, "2024-01-01", 7200.0)                 # a 2 h recording: +1800 s ends past midnight
    assert [w["searched"] for w in run["windows"]] == [True, True, False]
    assert len(notes) == 2 and "partly off" in notes[0] and "+1800 s (a)" in notes[0] and "not searched" in notes[1]
    assert modes.clock_windows(run) == ((late, 60.0), (late + 1800.0, 60.0))
    assert modes.window_of(late + 4 * 3600.0, run) is None
    assert [w["searched"] for w in modes.describe(run)["windows"]] == [True, True, False]


def test_day_check_refuses_a_run_with_no_window_on_the_day():
    inp = modes.validate({"start_utc": T0 + 11 * 3600, "tol_s": 7200, "alternatives": [
        {"offset_s": 5 * 3600.0, "why": "x", "tol_s": 60}]})              # given: mode A's; the C window: next day
    run = modes.select_run(inp, salt=SALT)
    with pytest.raises(modes.InputsError, match="no C window"):
        modes.day_check(run, "2024-01-01", 600.0)


# ---- the K/C work folder and common.py ---------------------------------------------------------------------------

def test_work_dir_sits_beside_mode_as_files(tmp_path):
    assert modes.work_dir(tmp_path, "rec", "C-abc") == tmp_path / "us" / "rec" / "C-abc"
    assert modes.work_dir(tmp_path, "rec/S2", "C-abc") == tmp_path / "us" / "rec" / "C-abc" / "S2"


def test_inputs_file_guards_the_folder(tmp_path):
    inp = _inp()
    modes.check_inputs_file(tmp_path, inp)
    modes.check_inputs_file(tmp_path, inp)                       # the same inputs reuse it
    with pytest.raises(SystemExit, match="other inputs"):
        modes.check_inputs_file(tmp_path, _inp(tol_s=61.0))


def _write(tmp_path, **kw):
    p = tmp_path / "inputs.json"
    p.write_text(json.dumps({"start_utc": ISO, "tol_s": 60, **kw}))
    return str(p)


@pytest.fixture
def jan1(monkeypatch):
    """The fixture recording on the synthetic start's day (kc_run checks the windows against it)."""
    monkeypatch.setitem(common.CFG, "date", "2024-01-01")


def test_kc_run_makes_its_own_versioned_folder(tmp_path, jan1):
    run, work = common.kc_run({"INPUTS": _write(tmp_path)})
    assert run["tag"] == f"C-{modes.input_hash(run['inputs'], modes.kc_salt(common.DATA))}"
    assert work == common.DATA / "us" / common.NAME / run["tag"] and run["mode"] == "C"
    assert (work / "VERSION").read_text().split()[0] == settings.KC_VERSION
    assert (common.WORK_A / "VERSION").read_text().split()[0] == settings.PIPELINE_VERSION
    assert json.loads((work / "inputs.json").read_text()) == run["inputs"]
    assert common.kc_run({"INPUTS": _write(tmp_path)})[1] == work                   # reused
    shutil.rmtree(work)


def test_kc_run_gives_c_for_an_exact_time_and_refuses_k(tmp_path, jan1):
    """v3.2.1: tol 15 s with a config.json is C. v3.3 PR-A: INPUTS_MODE=K is refused (mode K is parked; until v3.3 it
    gave the K fallback's folder), and no folder is made for it."""
    run, work = common.kc_run({"INPUTS": _write(tmp_path, tol_s=15)})
    assert run["mode"] == "C" and run["tag"].startswith("C-")
    assert (work / "VERSION").read_text().split()[0] == settings.KC_VERSION and "decoys" not in run
    shutil.rmtree(work)
    for tol in (3, 15, 16):
        with pytest.raises(SystemExit, match="mode K is parked"):
            common.kc_run({"INPUTS": _write(tmp_path, tol_s=tol), "INPUTS_MODE": "K"})
    assert not list((common.DATA / "us" / common.NAME).glob("K-*"))


def test_kc_run_without_a_config_is_c_not_k(tmp_path, monkeypatch, jan1):
    """v3.3 PR-A: no config.json (the picker stopped) no longer defaults to mode K: kc_run selects C (run.sh never gets
    this far on a stopped pick: it writes the parked verdict, modes.py parked)."""
    monkeypatch.setattr(common, "REC", tmp_path / "no_such_recording")
    run, work = common.kc_run({"INPUTS": _write(tmp_path, tol_s=3)})
    assert run["mode"] == "C"
    shutil.rmtree(work)


def test_kc_run_refusals(tmp_path, monkeypatch, jan1):
    with pytest.raises(SystemExit, match="unknown key"):
        common.kc_run({"INPUTS": _write(tmp_path, clock=1)})
    with pytest.raises(SystemExit, match="INPUTS"):
        common.kc_run({"INPUTS": str(tmp_path / "missing.json")})
    with pytest.raises(SystemExit, match="INPUTS_MODE"):
        common.kc_run({"INPUTS": _write(tmp_path), "INPUTS_MODE": "X"})
    with pytest.raises(SystemExit, match=r"INPUTS: start_utc: .*not a valid date"):
        common.kc_run({"INPUTS": _write(tmp_path, start_utc="2024-02-30T12:00:00Z")})
    with pytest.raises(SystemExit, match=r"INPUTS: start_utc .* ADS-B day"):
        common.kc_run({"INPUTS": _write(tmp_path, start_utc=T0 * 1000)})          # an epoch in ms
    monkeypatch.setitem(common.CFG, "date", "2024-01-02")
    with pytest.raises(SystemExit, match=r"INPUTS: start_utc .* ADS-B day 2024-01-02"):
        common.kc_run({"INPUTS": _write(tmp_path)})                                # another date
    monkeypatch.setitem(common.CFG, "date", "2024-01-01")
    monkeypatch.setitem(common.CFG, "clock", {"rec_start_utc": T0, "tol_s": 3})
    with pytest.raises(SystemExit, match=r"v3\.1 clock"):
        common.kc_run({"INPUTS": _write(tmp_path)})


def test_common_with_inputs_reads_and_writes_the_c_folder(tmp_path):
    """A fresh interpreter, as a step runs: with INPUTS, WORK is the C folder (v3.2) and WINDOWS its windows; the
    S<k> searches go under it; mode A's folder keeps v3.1.1."""
    rec = write_recording(tmp_path / "recs", "kc", date="2024-01-01")
    (rec / "S2").mkdir()
    (rec / "S2" / "config.json").write_text(json.dumps({**json.loads((rec / "config.json").read_text()),
                                                        "name": "kc/S2"}))
    code = ("import common, json; print(json.dumps([str(common.WORK), str(common.WORK_A), common.WINDOWS, "
            "common.RUN and common.RUN['mode']]))")
    env = {k: v for k, v in os.environ.items() if k not in ("INPUTS", "INPUTS_MODE")}
    env.update(WALK_DATA=str(tmp_path / "walk"), INPUTS=_write(tmp_path, alternatives=[{"offset_s": 3600}]))
    out = {}
    for r in (rec, rec / "S2"):
        res = subprocess.run([sys.executable, "-c", code], env=dict(env, RECORDING=str(r)), cwd=US,
                             capture_output=True, text=True, check=True)
        out[r.name] = json.loads(res.stdout)
    h = modes.input_hash(modes.load(env["INPUTS"]), modes.kc_salt(tmp_path / "walk"))
    walk = (tmp_path / "walk").resolve()
    assert out["kc"] == [str(walk / "us" / "kc" / f"C-{h}"), str(walk / "us" / "kc"), [[T0, 60.0], [T0 + 3600, 60.0]],
                         "C"]
    assert out["S2"][0] == str(walk / "us" / "kc" / f"C-{h}" / "S2") and out["S2"][1] == str(walk / "us" / "kc" / "S2")
    assert (walk / "us" / "kc" / f"C-{h}" / "VERSION").read_text().split()[0] == settings.KC_VERSION
    assert (walk / "us" / "kc" / "VERSION").read_text().startswith(settings.PIPELINE_VERSION)
    env.pop("INPUTS")
    res = subprocess.run([sys.executable, "-c", code], env=dict(env, RECORDING=str(rec)), cwd=US,
                         capture_output=True, text=True, check=True)
    assert json.loads(res.stdout) == [str(walk / "us" / "kc"), str(walk / "us" / "kc"), [], None]


def test_cli_parked_writes_the_stop_verdict_into_the_c_folder(tmp_path):
    """v3.3 PR-A: run.sh's stop with a start (the picker kept fewer than two fly-overs): 'modes.py parked' writes
    result_k.json into the C run's folder (VERSION, inputs.json as kc_run stamps them) with no location, exit 0; a
    second call writes the same; no C run (beyond an hour) is exit 3 and writes nothing; bad inputs are exit 2."""
    walk = tmp_path / "walk"
    env = dict(os.environ, WALK_DATA=str(walk))
    p = _write(tmp_path, tol_s=3)
    cmd = [sys.executable, "modes.py", "parked", p, "--name", "R", "--date", "2024-01-01", "--kept", "1"]
    r = subprocess.run(cmd, cwd=US, env=env, capture_output=True, text=True)
    tag = modes.select_run(modes.load(p), salt=modes.kc_salt(walk))["tag"]
    folder = walk / "us" / "R" / tag
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        "VERDICT (C): not located (mode K is parked (PARKED_MODE_K.md): the picker kept 1 fly-over(s), and mode C "
        "needs two)", f"  wrote {folder / 'result_k.json'}"]
    res = json.loads((folder / "result_k.json").read_text())
    assert res["mode"] == "C" and res["parked"] == "K" and res["kept"] == 1 and res["located"] is None
    assert res["kc_answer"] is None and res["pipeline_version"] == settings.KC_VERSION and res["date"] == "2024-01-01"
    assert res["verdict"] == res["kc_verdict"] and res["verdict"].startswith("not located (mode K is parked")
    assert (folder / "VERSION").read_text().split()[0] == settings.KC_VERSION
    assert json.loads((folder / "inputs.json").read_text()) == modes.load(p)
    assert sorted(x.name for x in (walk / "us" / "R").iterdir()) == [tag]          # no K folder
    first = (folder / "result_k.json").read_bytes()
    assert subprocess.run(cmd, cwd=US, env=env, capture_output=True).returncode == 0
    assert (folder / "result_k.json").read_bytes() == first
    (tmp_path / "far").mkdir()
    q = _write(tmp_path / "far", tol_s=7200)
    r = subprocess.run([*cmd[:3], q, *cmd[4:]], cwd=US, env=dict(env, WALK_DATA=str(tmp_path / "w2")),
                       capture_output=True, text=True)
    assert r.returncode == 3 and r.stdout == "" and not (tmp_path / "w2" / "us").exists()
    (tmp_path / "bad").mkdir()
    bad = _write(tmp_path / "bad", tol_s="x")
    r = subprocess.run([*cmd[:3], bad, *cmd[4:]], cwd=US, env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "tol_s" in r.stderr and "Traceback" not in r.stderr


def test_a_c_step_without_a_config_names_the_parked_k(tmp_path):
    """v3.3 PR-A: common.py with INPUTS and no config.json (the picker stopped) refuses, naming the parked mode K;
    until v3.3 it read K's base config (k_base.json) there."""
    rec = tmp_path / "rec" / "R"
    rec.mkdir(parents=True)
    p = _write(tmp_path, tol_s=3)
    env = {k: v for k, v in os.environ.items() if k != "INPUTS_MODE"}
    env.update(RECORDING=str(rec), INPUTS=p, WALK_DATA=str(tmp_path / "walk"))
    r = subprocess.run([sys.executable, "-c", "import common"], cwd=US, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "config.json is missing" in r.stderr and "PARKED_MODE_K.md" in r.stderr, r.stderr
    assert "Traceback" not in r.stderr


def test_no_active_script_imports_a_parked_one():
    """v3.3 PR-A: nothing outside parked/ imports kt_seed, kt_score, kt_measure or modes_k, or puts parked/ on the
    path; the pieces C keeps using (the physical join) are in pieces.py."""
    parked = {"kt_seed", "kt_score", "kt_measure", "modes_k"}
    files = [*US.glob("*.py"), *US.glob("dev/*.py"), *US.glob("tests/*.py"), US / "run.sh", US.parents[2] / "locate"]
    for f in files:
        text = f.read_text()
        for name in parked:
            assert not any(ln.split("#")[0].strip().startswith((f"import {name}", f"from {name} "))
                           for ln in text.splitlines()), (f, name)
        assert "parked/mode_k" not in "\n".join(ln.split("#")[0] for ln in text.splitlines()
                                                if "sys.path" in ln), f
        if f.suffix == ".sh" or f.name == "locate":
            assert not any(f"{name}.py" in ln.split("#")[0] for ln in text.splitlines() for name in parked), f
    assert not any((US / f"{n}.py").exists() for n in parked) and (US / "parked/mode_k/kt_seed.py").exists()


def test_cli_plan(tmp_path):
    """v3.2.1: 'A needed' or 'A optional', then the C run (run.sh reads these lines). v3.3 PR-A: no 'FALLBACK K'
    line (mode K is parked)."""
    p = _write(tmp_path, alternatives=[{"offset_s": 3600, "why": "a", "tol_s": 3}])
    env = dict(os.environ, WALK_DATA=str(tmp_path / "walk"))
    r = subprocess.run([sys.executable, "modes.py", "plan", p, "--date", "2024-01-01"], cwd=US, env=env,
                       capture_output=True, text=True)
    h = modes.input_hash(modes.load(p), modes.kc_salt(tmp_path / "walk"))
    assert r.returncode == 0 and r.stdout.splitlines() == ["A optional", f"RUN C C-{h} 2"], r.stderr
    assert "mode A's steps 2-5 are optional" in r.stderr
    for kw, want in ((dict(tol_s=60), ["A optional", "RUN C C-{} 1"]),
                     (dict(tol_s=3, alternatives=[{"offset_s": 3600, "tol_s": 7200}]),
                      ["A needed", "RUN C C-{} 1"]),
                     (dict(tol_s=7200), ["A needed"])):
        q = _write(tmp_path, **kw)
        h = modes.input_hash(modes.load(q), modes.kc_salt(tmp_path / "walk"))
        r = subprocess.run([sys.executable, "modes.py", "plan", q, "--date", "2024-01-01"], cwd=US, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.splitlines() == [x.format(h) for x in want], (kw, r.stdout, r.stderr)
    for k, (kw, what) in enumerate(((dict(tol_s="x"), "tol_s"), (dict(start_utc="2024-13-45T12:00:00Z"),
                                    "not a valid date"), (dict(start_utc=T0 * 1000), "not near the recording's date"))):
        (tmp_path / str(k)).mkdir()
        bad = _write(tmp_path / str(k), **kw)
        r = subprocess.run([sys.executable, "modes.py", "plan", bad, "--date", "2024-01-01"], cwd=US, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 2 and r.stdout == "" and what in r.stderr and "Traceback" not in r.stderr, r.stderr
    r = subprocess.run([sys.executable, "modes.py", "hours", "--stamp-minus-length", "2400", "--pst"], cwd=US,
                       capture_output=True, text=True, check=True)
    assert len(json.loads(r.stdout)) == 15


def test_modes_does_no_io_at_import():
    code = ("import sys\nseen = []\n"
            "sys.addaudithook(lambda ev, args: seen.append((ev, str(args[0])[:300] if args else '')))\n"
            f"sys.path.insert(0, {str(US)!r})\nimport modes\n"
            "bad = [s for s in seen if s[0] in ('open', 'subprocess.Popen', 'os.system', 'os.mkdir', 'socket.connect')"
            " and not s[1].endswith(('.py', '.pyc', '__pycache__')) and 'python' not in s[1]]\nprint(bad)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"


def test_golden_keeps_kc_folders_out_of_mode_as_record(tmp_path):
    """dev/golden.py: a K/C folder beside mode A's outputs changes no mode A hash; --mode records it alone."""
    import golden
    walk = tmp_path / "walk"
    work = walk / "us" / "R"
    tag = modes.select_run(_inp(), salt=SALT)["tag"]
    assert golden.KC_DIR.match(tag) and golden.KC_DIR.match("K-" + tag[2:])
    (work / "S2").mkdir(parents=True)
    (work / "holdout.json").write_text("{}")
    (work / "S2" / "ranked.json").write_text("[]")
    before = golden.run_hashes("R", work, tmp_path / "none", walk / "R.holdout.log")
    (work / tag / "S2").mkdir(parents=True)
    (work / tag / "holdout.json").write_text('{"run": 1}')
    (work / tag / "S2" / "ranked.json").write_text("[1]")
    assert golden.run_hashes("R", work, tmp_path / "none", walk / "R.holdout.log") == before
    assert sorted(golden.run_hashes("R", work / tag, tmp_path / "none", walk / "x.log")["files"]) == \
        ["work/S2/ranked.json", "work/holdout.json"]
