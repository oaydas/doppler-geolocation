"""Characterisation tests of common.py: the quiet stretches, heights and the 4 s resampling, as v3.1 has them."""
import math
import urllib.request

import numpy as np
import pytest

import common

from flyloc import geo


def test_fixture_config_is_loaded():
    assert common.NAME == "fixture" and common.REC_LEN == 2400.0
    assert common.HOLDOUT_S == [1000.0]
    assert common.WORK.is_dir() and common.WORK.parent.parent == common.DATA


def test_network_is_blocked():
    from flyloc import net
    with pytest.raises(RuntimeError, match="network"):
        urllib.request.urlopen("https://example.invalid")
    with pytest.raises(RuntimeError, match="network"):
        net.download("https://example.invalid", "/nonexistent/file")
    with pytest.raises(RuntimeError, match="network"):
        net.download_many([("https://example.invalid", "/nonexistent/file")])


# ---- quiet_intervals ----------------------------------------------------------------------------------------

def _evs(*pairs):
    return [{"t_rec": t, "half_span_s": h} for t, h in pairs]


def test_quiet_intervals_between_the_search_flyovers(monkeypatch):
    monkeypatch.setattr(common, "HOLDOUT_S", [1000.0])
    monkeypatch.setattr(common, "DETECTIONS", [(700.0, 720.0), (1200.0, 1210.0)])
    # given out of time order: the earlier fly-over starts the quiet time
    out = common.quiet_intervals(_evs((1500.0, 60.0), (600.0, 60.0)))
    # from 600 + 25 + 60 to 1500 - 25 - 60, minus hold-out +-(100 + 25) and detections +-30
    assert out == [(750.0, 875.0), (1125.0, 1170.0), (1240.0, 1415.0)]


def test_quiet_intervals_ignores_busy_time_outside_and_merges_overlaps(monkeypatch):
    monkeypatch.setattr(common, "HOLDOUT_S", [100.0, 3000.0])          # both outside [685, 1415]
    monkeypatch.setattr(common, "DETECTIONS", [(800.0, 900.0), (880.0, 950.0)])
    out = common.quiet_intervals(_evs((600.0, 60.0), (1500.0, 60.0)))
    assert out == [(685.0, 770.0), (980.0, 1415.0)]


def test_quiet_intervals_empty_when_all_busy(monkeypatch):
    monkeypatch.setattr(common, "HOLDOUT_S", [1050.0])
    monkeypatch.setattr(common, "DETECTIONS", [(600.0, 1500.0)])
    assert common.quiet_intervals(_evs((600.0, 60.0), (1500.0, 60.0))) == []


def test_quiet_intervals_uses_the_first_two_by_time(monkeypatch):
    monkeypatch.setattr(common, "HOLDOUT_S", [])
    monkeypatch.setattr(common, "DETECTIONS", [])
    out = common.quiet_intervals(_evs((2000.0, 10.0), (600.0, 60.0), (1500.0, 60.0)))
    assert out == [(685.0, 1415.0)]


# ---- heights ------------------------------------------------------------------------------------------------

def _pts(baro, geom):
    n = len(baro)
    p = np.full((n, 9), np.nan)
    p[:, 3], p[:, 4] = baro, geom
    return p


def test_heights_geometric_with_baro_offset():
    baro = np.array([1000.0, 1100.0, 1200.0, 1300.0, 1400.0])
    geom = np.array([1100.0, 1200.0, 1300.0, np.nan, np.nan])          # 3 samples with both: offset 100 ft
    h = common.heights(_pts(baro, geom))
    np.testing.assert_allclose(h, np.array([1100.0, 1200.0, 1300.0, 1400.0, 1500.0]) * geo.FT)


def test_heights_geometric_only_when_too_few_pairs():
    baro = np.array([1000.0, 1100.0, np.nan, np.nan])
    geom = np.array([1050.0, np.nan, 1300.0, np.nan])                  # 1 sample with both: no offset
    h = common.heights(_pts(baro, geom))
    np.testing.assert_allclose(h[[0, 2]], np.array([1050.0, 1300.0]) * geo.FT)
    assert np.isnan(h[1]) and np.isnan(h[3])


def test_heights_baro_only_gets_the_geoid():
    baro = np.array([1000.0, 2000.0])
    h = common.heights(_pts(baro, np.array([np.nan, np.nan])))
    np.testing.assert_allclose(h, baro * geo.FT + common.GEOID_N)


# ---- resample -----------------------------------------------------------------------------------------------

def _cache(tracks):
    """A flyloc region cache with the given tracks: list of (t, trk_deg) arrays, one aircraft each."""
    rows, start, length = [], [], []
    for t, trk in tracks:
        p = np.zeros((len(t), 9))
        p[:, 0], p[:, 1], p[:, 2] = t, 40.0 + 1e-4 * t, -80.0 + 2e-4 * t
        p[:, 3], p[:, 4] = 3000.0, 3100.0
        p[:, 5], p[:, 6] = 100.0, trk
        start.append(sum(length))
        length.append(len(t))
        rows.append(p)
    return {"start": np.array(start), "length": np.array(length), "pts": np.concatenate(rows)}


def test_resample_splits_drops_short_pieces_and_keeps_a_4s_grid():
    t = np.concatenate([np.arange(0.0, 101.0, 2.0),          # piece 1: 0-100 s
                        np.arange(150.0, 191.0, 2.0),        # gap 50 s > 45: piece 2, 150-190 s
                        np.arange(230.0, 251.0, 2.0)])       # gap 40 s <= 45 joins piece 2 ...
    t2 = np.concatenate([np.arange(0.0, 21.0, 2.0)])         # aircraft 2: 20 s long, under the 30 s minimum
    t3 = np.arange(0.0, 200.0, 2.0)                          # aircraft 3: a jet, not asked for
    z = _cache([(t, np.full(t.size, 90.0)), (t2, np.full(t2.size, 90.0)), (t3, np.full(t3.size, 90.0))])
    cls = np.array(["prop", "prop", "jet"])
    S = common.resample(z, cls, ("prop", "unknown"))
    assert list(S["src"]) == [0, 0]                          # two pieces, both from aircraft 0
    p0, p1 = S["t"][S["fid"] == 0], S["t"][S["fid"] == 1]
    np.testing.assert_array_equal(p0, np.arange(0.0, 100.0, 4.0))        # [ceil(t0 / 4) * 4, t_end), step 4
    np.testing.assert_array_equal(p1, np.arange(152.0, 250.0, 4.0))      # joined across the 40 s gap
    np.testing.assert_allclose(S["gs"], 100.0 * geo.KT)
    np.testing.assert_allclose(S["lat"], 40.0 + 1e-4 * S["t"])
    np.testing.assert_allclose(S["h"], 3100.0 * geo.FT)                  # geometric height


def test_resample_45s_gap_is_not_a_split_but_46s_is():
    t = np.concatenate([np.arange(0.0, 41.0, 4.0), np.arange(85.0, 130.0, 4.0)])      # gap exactly 45 s
    S = common.resample(_cache([(t, np.full(t.size, 0.0))]), np.array(["prop"]), ("prop",))
    assert len(S["src"]) == 1
    t = np.concatenate([np.arange(0.0, 41.0, 4.0), np.arange(86.0, 130.0, 4.0)])      # 46 s
    S = common.resample(_cache([(t, np.full(t.size, 0.0))]), np.array(["prop"]), ("prop",))
    assert len(S["src"]) == 2


def test_resample_heading_wraps_through_north():
    t = np.arange(0.0, 101.0, 2.0)
    trk = (350.0 + 0.2 * t) % 360.0                          # 350 deg -> 10 deg through north
    S = common.resample(_cache([(t, trk)]), np.array(["unknown"]), ("unknown",))
    want = np.radians((350.0 + 0.2 * S["t"]) % 360.0)
    diff = np.angle(np.exp(1j * (S["trk"] - want)))
    np.testing.assert_allclose(diff, 0.0, atol=1e-9)
    assert np.all(np.abs(S["trk"]) < math.radians(11.0))     # never through south (a plain interp would)


def test_resample_drops_duplicate_times_and_unsorted_input():
    t = np.array([8.0, 0.0, 4.0, 4.01, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0])
    S = common.resample(_cache([(t, np.full(t.size, 90.0))]), np.array(["prop"]), ("prop",))
    np.testing.assert_array_equal(S["t"], np.arange(0.0, 40.0, 4.0))


# ---- day_samples (v3.3) -----------------------------------------------------------------------------------------
def test_day_samples_are_resamples_own_numbers_kept_on_disk(monkeypatch, tmp_path):
    """The pieces of PAIR_CLASSES first, as resample() gives them, then the others; made once; the heights above the
    ground are step 2's own; a full disk gives resample() itself."""
    import step2_pairs as s2

    from flyloc import adsb
    rng = np.random.default_rng(5)
    kinds = ["prop", "rotor", "jet", "unknown", "prop", "rotor"]
    rows = []
    for k in range(len(kinds)):
        t = 1000.0 * k + np.arange(0.0, 400.0, 5.0)
        n = t.size
        rows.append(np.column_stack([t, 40 + 1e-3 * np.arange(n), -90 + k + 1e-3 * np.arange(n), np.full(n, np.nan),
                                     rng.uniform(-200, 3000, n), np.full(n, 100.0), np.full(n, 45.0), np.zeros(n),
                                     np.zeros(n)]))
    ln = np.array([len(r) for r in rows])
    z = {"pts": np.concatenate(rows), "start": np.cumsum(ln) - ln, "length": ln}
    cls = np.array(kinds)
    monkeypatch.setattr(adsb, "cache_path", lambda *a: tmp_path / "region_x.npz")
    monkeypatch.setattr(common.Terrain, "prefetch", lambda self, *a, **k: 0)
    monkeypatch.setattr(common.Terrain, "sample", lambda self, lat, lon, keep=True: np.full(len(lat), 250.0))
    pair, every = common.PAIR_CLASSES, tuple(common.QUIET_R)
    want = common.resample(z, cls, pair)
    got = common.day_samples(z, cls, pair)
    hagl = got.pop("hagl")
    assert set(got) == set(want) and all(np.array_equal(got[k], want[k]) for k in want)
    own = s2.heights_above_ground(want, want["h"] - common.GEOID_N > 30, common.Terrain())[0]
    assert np.array_equal(hagl, own, equal_nan=True) and np.isnan(hagl).any() and np.isfinite(hagl).any()
    more = common.day_samples(z, cls, every)
    assert len(more["src"]) == 5 and list(more["src"]) == [0, 3, 4, 1, 5]        # the rotorcraft last, no jet
    assert (np.diff(more["fid"]) >= 0).all() and more["fid"][-1] == 4 and "hagl" not in more
    alone = common.resample(z, cls, every)
    for i, r in enumerate(more["src"]):                                          # each flight's samples as resample's
        a, b = more["fid"] == i, alone["fid"] == list(alone["src"]).index(r)
        assert all(np.array_equal(more[k][a], alone[k][b]) for k in ("t", "lat", "lon", "h", "gs", "trk"))
    monkeypatch.setattr(common, "resample", lambda *a: pytest.fail("made twice"))
    common.day_samples(z, cls, pair)
    assert [p.name for p in tmp_path.iterdir()] == [p.name for p in tmp_path.glob("region_x_4s_*")] and \
        len(list(tmp_path.iterdir())) == 1                                       # no half-made folder left

    def full(*a):
        raise OSError("no space left")
    monkeypatch.setattr(common, "resample", lambda *a: "in memory")
    monkeypatch.setattr(common, "_write_samples", full)
    assert common.day_samples(z, np.where(cls == "jet", "prop", cls), pair) == "in memory"
