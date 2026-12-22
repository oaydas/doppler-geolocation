"""Characterisation tests of step 5's curve check on synthetic emission-time Doppler, and of its small rules."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import step5_holdout as s5
from conftest import write_recording

import common

from afg.physics import doppler_from_track

REC0 = 946728000.0                    # UTC of recording t = 0
F0 = 120.0


def _pass(t_cpa_emit=1000.0, v=50.0, d=1500.0, h=300.0):
    """A straight pass at 1 s samples (as step 5's Resampled tracks): emission-time Doppler at the microphone.
    Returns (t_rx UTC, ratio, range, heard-closest time in recording seconds)."""
    tau = REC0 + np.arange(t_cpa_emit - 300.0, t_cpa_emit + 300.0, 1.0)
    x = v * (tau - REC0 - t_cpa_emit)
    pos = np.column_stack([x, np.full(tau.size, d), np.full(tau.size, h)])
    vel = np.tile([v, 0.0, 0.0], (tau.size, 1))
    t_rx, ratio, rng = doppler_from_track(tau, pos, vel, np.zeros(3), 1.0, common.C)
    return t_rx, ratio, rng, float(t_rx[np.argmin(rng)] - REC0)


def _holdout(t_rx, ratio, t_heard, scale=1.0, shift=0.0, rms=0.2, step_at=None, after=1.0):
    """A traced hold-out ridge: the model pitch at the true clock, +-CURVE_HALF around closest approach, 0.25 s apart.
    shift moves the trace in recording time (a wrong clock); step_at puts a pitch step there (power change)."""
    tt = np.arange(t_heard - s5.CURVE_HALF, t_heard + s5.CURVE_HALF, 0.25)
    ff = scale * F0 * np.interp(tt + REC0, t_rx, ratio)
    if step_at is not None:
        ff = np.where(tt < step_at, ff, ff / scale * after)
    return {"trace": (tt + shift, ff), "f0": F0, "rms": rms, "t": t_heard + shift}


def test_curve_fits_finds_the_true_clock_and_pitch():
    t_rx, ratio, _, th = _pass()
    rob, cov, step = s5.curve_fits(t_rx, ratio, REC0, _holdout(t_rx, ratio, th))
    assert rob < 1e-9 and cov == 1.0 and step == 0.0        # delta 0 and scale 1 are on the grid: exact


@pytest.mark.parametrize("clock_off", [-4.5, -2.0, 3.0, 5.0])
def test_curve_fits_absorbs_a_clock_error_inside_5s(clock_off):
    t_rx, ratio, _, th = _pass()
    h = _holdout(t_rx, ratio, th)
    rob, cov, _ = s5.curve_fits(t_rx, ratio, REC0 + clock_off, h)   # the candidate's clock is off by clock_off
    assert rob < 1e-6 and cov == 1.0
    assert s5.ok_rule(rob, h)


@pytest.mark.parametrize("scale", [0.92, 0.95, 1.05, 1.08])
def test_curve_fits_absorbs_a_pitch_error_inside_8pct(scale):
    t_rx, ratio, _, th = _pass()
    rob, _, _ = s5.curve_fits(t_rx, ratio, REC0, _holdout(t_rx, ratio, th, scale=scale))
    assert rob < 1e-6


@pytest.mark.parametrize("clock_off", [-5.5, 5.5, -8.0, 8.0])
def test_curve_fits_clock_search_ends_at_5s(clock_off):
    t_rx, ratio, _, th = _pass()
    rob, cov, _ = s5.curve_fits(t_rx, ratio, REC0 + clock_off, _holdout(t_rx, ratio, th))
    assert cov == 1.0 and rob > 0.1                         # the exact fit is out of reach past +-5 s


@pytest.mark.parametrize("clock_off", [-15.0, 15.0, 20.0, -30.0])
def test_curve_fits_fails_when_the_clock_is_off_well_beyond_5s(clock_off):
    """Past +-5 s the pitch scale soaks up part of the error, so ok_rule's slack (here max(4 x 0.2, 0.2 + 1) Hz)
    still passes this pass up to about 12 s off (measured: 1.05 Hz at 12 s, 1.38 Hz at 15 s)."""
    t_rx, ratio, _, th = _pass()
    h = _holdout(t_rx, ratio, th)
    rob, cov, _ = s5.curve_fits(t_rx, ratio, REC0 + clock_off, h)
    assert cov == 1.0 and rob > 1.2
    assert not s5.ok_rule(rob, h)


def test_curve_fits_needs_half_the_trace_covered():
    t_rx, ratio, _, th = _pass()
    h = _holdout(t_rx, ratio, th)
    assert s5.curve_fits(t_rx, ratio, REC0 + 2000.0, h) == (np.inf, 0.0, 0.0)


def test_curve_fits_pitch_step_only_with_split():
    t_rx, ratio, rng, th = _pass()
    h = _holdout(t_rx, ratio, th, scale=1.07, step_at=th, after=0.95)   # power cut at closest approach
    plain = s5.curve_fits(t_rx, ratio, REC0, h, rng, split=False)
    rob, cov, step = s5.curve_fits(t_rx, ratio, REC0, h, rng, split=True)
    assert plain[0] > 1.0 and plain[2] == 0.0
    assert rob < 1e-6 and cov == 1.0
    assert step == pytest.approx(0.95 / 1.07 - 1, abs=1e-9)


def test_curve_fits_split_refuses_a_mean_pitch_beyond_8pct():
    t_rx, ratio, rng, th = _pass()
    h = _holdout(t_rx, ratio, th, scale=1.20, step_at=th, after=1.05)  # mean scale sqrt(1.2 * 1.05) = 1.12
    rob, _, _ = s5.curve_fits(t_rx, ratio, REC0, h, rng, split=True)
    assert rob > 1.0


def test_ok_rule():
    assert s5.ok_rule(1.1, {"rms": 0.1}) and not s5.ok_rule(1.11, {"rms": 0.1})      # rms + 1 Hz
    assert s5.ok_rule(4.0, {"rms": 1.0}) and not s5.ok_rule(4.01, {"rms": 1.0})      # 4 x rms


# ---- power_gate ---------------------------------------------------------------------------------------------

def _track(vz_before, vz_after, gs=50.0, n=121):
    t = np.arange(n, dtype=float) - 60.0                    # closest approach at t = 0
    vel = np.zeros((n, 3))
    vel[:, 0] = gs
    vel[:, 2] = np.where(t < 0, vz_before, vz_after)
    return SimpleNamespace(t=t, vel=vel)


OBS = np.array([0.0, 0.0, 6.37e6])                           # straight up is +z


def test_power_gate_opens_on_a_climb_rate_change():
    assert s5.power_gate(_track(0.0, -1.5), 0, 121, OBS, 0.0, {"v": 50.0})
    assert not s5.power_gate(_track(0.0, -1.4), 0, 121, OBS, 0.0, {"v": 50.0})


def test_power_gate_opens_on_a_fitted_speed_too_high_for_the_plane():
    assert s5.power_gate(_track(0.0, 0.0, gs=40.0), 0, 121, OBS, 0.0, {"v": 50.0})       # 50 >= 1.25 x 40
    assert not s5.power_gate(_track(0.0, 0.0, gs=41.0), 0, 121, OBS, 0.0, {"v": 50.0})
    assert not s5.power_gate(_track(0.0, 0.0, gs=10.0), 0, 121, OBS, 0.0, {"v": None})


def test_power_gate_needs_five_samples_each_side():
    R = _track(0.0, -3.0)
    assert not s5.power_gate(R, 56, 121, OBS, 0.0, {"v": 50.0})        # 4 samples before closest approach
    assert s5.power_gate(R, 55, 121, OBS, 0.0, {"v": 50.0})


# ---- flyovers(): both config forms --------------------------------------------------------------------------

def _use(monkeypatch, rec):
    cfg = json.loads((rec / "config.json").read_text())
    hol = cfg.get("holdouts") or [{"t": float(x)} for x in cfg.get("holdout_s", [])]
    monkeypatch.setattr(s5, "CFG", cfg)
    monkeypatch.setattr(s5, "HOLDOUTS", hol)
    monkeypatch.setattr(s5, "REC", rec)


def test_flyovers_v3_config(monkeypatch, tmp_path):
    _use(monkeypatch, write_recording(tmp_path, "v3", "v3"))
    fly = s5.flyovers()
    assert [f["name"] for f in fly] == ["E1", "H1", "E2"]                 # the config's order (by time)
    assert [f["t"] for f in fly] == [600.0, 1000.0, 1500.0]
    e1 = fly[0]
    assert e1["v"] == 60.0 and e1["f0"] == 120.0 and e1["rms"] == 0.3
    assert np.all(np.abs(e1["trace"][0] - 600.0) <= s5.CURVE_HALF) and e1["trace"][0].size == 241


def test_flyovers_v2_config(monkeypatch, tmp_path):
    _use(monkeypatch, write_recording(tmp_path, "v2", "v2"))
    fly = s5.flyovers()
    assert [f["name"] for f in fly] == ["E1", "E2", "H1"]                 # events, then hold-outs
    assert [f["t"] for f in fly] == [600.0, 1500.0, 1000.0]
    assert all(f["trace"] is not None for f in fly)


def test_flyovers_v2_hold_out_times_only(monkeypatch, tmp_path):
    _use(monkeypatch, write_recording(tmp_path, "v2t", "v2-times"))
    fly = s5.flyovers()
    assert [f["name"] for f in fly] == ["E1", "E2", "H1"]
    h = fly[2]
    assert h["fit"] is None and h["trace"] is None and h["v"] is None and h["t"] == 1000.0
