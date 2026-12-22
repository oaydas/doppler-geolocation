"""v3.1.1 (PLAN_v3.2 4d): common.afg_tracks, the afg tracks of step 4 and step 5's curve check, takes its heights by
common.heights' rule (the one steps 2, 3 and 5's pass 1 use), written above sea level for afg.

Every track here is synthetic: positions, speeds, heights and the 1000 hPa day are choices, not taken from any
clip; the geom - baro offset (OFF_FT, about -459 ft) is the one that day and GEOID_N imply. v3.1's track builder
is kept below as `v31_afg_tracks` (its body as it was, with afg's finalize) so the samples that must not move can be
compared bit for bit.
"""
import numpy as np
import pytest

import common

from afg import adsb as aadsb
from afg.common import FPM, FT, HPA_TO_M, KT
from afg.geo import geodetic_to_ecef
from afg.tracks import Flights, Resampled
from flyloc import geo

LAT, LON = 38.0, -97.0                                  # choice: any site; the microphone at elevation 0
LOW_HPA = 1013.25 - 1000.0                              # choice: a 1000 hPa day, as the plan's example
# geom - baro (ft): baro reads LOW_HPA x 8.3 m (afg's HPA_TO_M) above the true height, geom GEOID_N below it
OFF_FT = (common.GEOID_N - LOW_HPA * HPA_TO_M) / FT


def v31_afg_tracks(z, cls, windows, path):
    """v3.1's common.afg_tracks (dev/v311-hagl), unchanged: afg's finalize at standard pressure."""
    acc = aadsb._Acc()
    owner = []
    for row, (t0, t1) in sorted(windows.items()):
        p = z["pts"][z["start"][row]: z["start"][row] + z["length"][row]]
        p = p[np.argsort(p[:, 0], kind="stable")]
        p = p[(p[:, 0] >= t0) & (p[:, 0] <= t1)]
        p = p[np.concatenate([[True], np.diff(p[:, 0]) > 0.05])] if len(p) else p
        if len(p) < 3:
            continue
        flags = p[:, 8].astype(int)
        seg = {"t": p[:, 0], "lat": p[:, 1], "lon": p[:, 2], "alt_baro": p[:, 3] * FT, "alt_geom": p[:, 4] * FT,
               "gs": p[:, 5] * KT, "trk": p[:, 6], "vr": p[:, 7] * FPM}
        meta = {"hex": str(z["icao"][row]), "type": str(z["type"][row]), "reg": str(z["reg"][row]),
                "category": str(z["cat"][row]), "desc": str(z["desc"][row]), "cls": str(cls[row]), "src": "flyloc"}
        for s, e in aadsb._segments(seg["t"], ((flags & 2) > 0) | ((flags & 1) > 0), 45.0):
            n0 = len(acc.flights)
            acc.add_segment(dict(meta), {k: v[s:e] for k, v in seg.items()})
            if len(acc.flights) > n0:
                owner.append((int(row), float(seg["t"][s]), float(seg["t"][e - 1])))
    cols, flights = aadsb.finalize(acc, "auto", 1013.25, common.GEOID_N)
    aadsb.save_tracks(path, cols, flights, {"source": "flyloc cache", "geoid_n": common.GEOID_N})
    return dict(enumerate(owner))


def straight(h_msl, t=None, side=1500.0, v=60.0):
    """A plane flying east past the site at true height h_msl (m above sea level), closest at t = 0, side m north.
    Columns as a flyloc cache row: t, lat, lon, baro_ft, geom_ft, gs_kt, trk, vr_fpm, flags; geom is ellipsoidal
    (MSL + GEOID_N), baro is pressure altitude on the 1000 hPa day (geom - OFF_FT)."""
    t = np.arange(-300.0, 301.0, 2.0) if t is None else t
    lat, lon = geo.offset(np.full(t.size, LAT), np.full(t.size, LON), v * t, np.full(t.size, side))
    p = np.zeros((t.size, 9))
    p[:, 0], p[:, 1], p[:, 2] = t, lat, lon
    p[:, 4] = (h_msl + common.GEOID_N) / FT
    p[:, 3] = p[:, 4] - OFF_FT
    p[:, 5], p[:, 6] = v / KT, 90.0
    return p


def cache(rows):
    start = np.cumsum([0] + [len(p) for p in rows[:-1]])
    n = len(rows)
    return ({"start": start, "length": np.array([len(p) for p in rows]), "pts": np.concatenate(rows),
             "icao": np.array([f"t{k}" for k in range(n)]), "type": np.array(["C172"] * n),
             "reg": np.array([f"R{k}" for k in range(n)]), "cat": np.array(["A1"] * n),
             "desc": np.array([""] * n)}, np.array(["prop"] * n))


def both(z, cls, windows, tmp_path):
    """New and v3.1 tracks of the same windows: (owner, npz) each."""
    o_new = common.afg_tracks(z, cls, windows, tmp_path / "new.npz")
    o_old = v31_afg_tracks(z, cls, windows, tmp_path / "old.npz")
    return o_new, dict(np.load(tmp_path / "new.npz")), o_old, dict(np.load(tmp_path / "old.npz"))


# ---- heights(): the rule, its ref and its datum -------------------------------------------------------------

def test_heights_default_is_v31_bit_for_bit():
    g = np.random.default_rng(0)
    for _ in range(50):
        p = straight(500.0)[:40]
        p[:, 3] += g.normal(0, 30, 40)
        p[:, 4] += g.normal(0, 30, 40)
        p[g.random(40) < g.random(), 4] = np.nan
        p[g.random(40) < 0.2, 3] = np.nan
        baro, geom = p[:, 3], p[:, 4]                       # v3.1's body, inline
        ok = np.isfinite(baro) & np.isfinite(geom)
        if ok.sum() >= 3:
            want = np.where(np.isfinite(geom), geom, baro + float(np.median(geom[ok] - baro[ok]))) * geo.FT
        elif np.isfinite(geom).any():
            want = geom * geo.FT
        else:
            want = baro * geo.FT + common.GEOID_N
        np.testing.assert_array_equal(common.heights(p), want)
        np.testing.assert_array_equal(common.heights(p, ref=p), want)
        np.testing.assert_allclose(common.heights(p, msl=True), want - common.GEOID_N, rtol=0, atol=1e-9)


def test_heights_msl_baro_only_is_plain_baro():
    p = straight(800.0)
    p[:, 4] = np.nan
    np.testing.assert_array_equal(common.heights(p, msl=True), p[:, 3] * FT)     # afg's finalize at 1013.25 hPa


def test_heights_ref_sets_the_offset_and_the_branch():
    full = straight(700.0)
    full[150:, 4] = np.nan                                  # geometric heights only in the first half
    tail = full[200:]                                       # a window with none of them
    h = common.heights(tail, ref=full, msl=True)
    np.testing.assert_allclose(h, 700.0, atol=1e-9)         # the row's offset: the true height
    h_alone = common.heights(tail, msl=True)
    np.testing.assert_allclose(h_alone, tail[:, 3] * FT)    # alone, the window would read as plain baro: 110 m high
    assert h_alone[0] - 700.0 == pytest.approx(LOW_HPA * HPA_TO_M, abs=1e-6)
    sparse = straight(700.0)
    sparse[2:, 4] = np.nan                                  # 2 samples with both: no offset, baro-only is dropped
    assert np.isnan(common.heights(sparse[10:], ref=sparse, msl=True)).all()


def test_row_points_is_resamples_piece():
    p = straight(500.0)
    g = np.random.default_rng(1)
    p = np.concatenate([p, p[:5] + [[0.01] + [0.0] * 8]])[g.permutation(len(p) + 5)]   # repeats within 0.05 s
    z, _ = cache([p])
    q = common.row_points(z, 0)
    assert np.all(np.diff(q[:, 0]) > 0.05) and len(q) == len(straight(500.0))
    z0 = dict(z, length=np.array([0]))
    assert common.row_points(z0, 0).shape == (0, 9)


# ---- afg_tracks ---------------------------------------------------------------------------------------------

def test_geometric_and_baro_only_rows_are_v31_bit_for_bit(tmp_path):
    geom_row = straight(600.0)
    baro_row = straight(900.0)
    baro_row[:, 4] = np.nan                                 # a plane that broadcasts no geometric height
    gappy = straight(400.0, t=np.r_[np.arange(-300.0, 0.0, 2.0), np.arange(60.0, 300.0, 2.0)])   # a 60 s gap
    gappy[::3, 3] = np.nan                                  # geom everywhere, baro now and then
    z, cls = cache([geom_row, baro_row, gappy])
    win = {0: (-200.0, 200.0), 1: (-250.0, 100.0), 2: (-300.0, 300.0)}
    o_new, new, o_old, old = both(z, cls, win, tmp_path)
    assert o_new == o_old and len(o_new) == 4               # the gap splits row 2
    for k in old:
        np.testing.assert_array_equal(new[k], old[k], err_msg=k)


def test_mixed_row_baro_samples_get_the_rows_offset(tmp_path):
    p = straight(500.0)
    p[p[:, 0] > -100.0, 4] = np.nan                         # geometric height lost 200 s before the closest approach
    z, cls = cache([p])
    o_new, new, o_old, old = both(z, cls, {0: (-300.0, 300.0)}, tmp_path)
    assert o_new == o_old
    for k in ("fid", "t", "lat", "lon", "alt_baro", "alt_geom", "gs", "trk", "vr"):
        np.testing.assert_array_equal(new[k], old[k], err_msg=k)
    geom = np.isfinite(new["alt_geom"])
    np.testing.assert_array_equal(new["h"][geom], old["h"][geom])                  # geometric samples: unchanged
    np.testing.assert_allclose(new["h"], 500.0, atol=1e-3)                         # float32: the true height
    np.testing.assert_allclose(old["h"][~geom] - 500.0, LOW_HPA * HPA_TO_M, atol=1e-3)   # v3.1: 110 m high


def test_tracks_heights_are_steps_2_and_3s_above_sea_level(tmp_path):
    g = np.random.default_rng(2)
    rows = []
    for k in range(6):
        p = straight(300.0 + 100.0 * k)
        p[:, 3] += g.normal(0, 20, len(p))                  # noisy baro: the offset is the row's median
        p[g.random(len(p)) < 0.4 + 0.1 * k, 4] = np.nan
        rows.append(p)
    z, cls = cache(rows)
    win = {k: (-150.0 + 10 * k, 220.0) for k in range(6)}
    owner = common.afg_tracks(z, cls, win, tmp_path / "t.npz")
    tr = np.load(tmp_path / "t.npz")
    for f, (row, _a, _b) in owner.items():
        q = common.row_points(z, row)
        h23 = common.heights(q)                             # what resample() (steps 2, 3, 5's pass 1) reads
        m = tr["fid"] == f
        i = np.searchsorted(q[:, 0], tr["t"][m])
        np.testing.assert_allclose(tr["h"][m] + common.GEOID_N, h23[i], atol=1e-3)


def test_too_few_pairs_drops_the_baro_samples_as_steps_2_and_3_do(tmp_path):
    p = straight(500.0)
    p[2:, 4] = np.nan                                       # 2 samples with both: no offset can be taken
    z, cls = cache([p, straight(600.0)])
    S = common.resample(z, cls, ("prop",))
    assert list(S["src"]) == [1]                            # steps 2 and 3 keep nothing of row 0 (2 samples left)
    win = {0: (-300.0, 300.0), 1: (-300.0, 300.0)}
    o_new, new, o_old, old = both(z, cls, win, tmp_path)
    assert list(o_old.values()) == [(0, -300.0, 300.0), (1, -300.0, 300.0)]   # v3.1 kept row 0's 301 at baro
    assert list(o_new.values()) == [(1, -300.0, 300.0)]     # row 0 keeps 2 samples (under 3), so forms no flight
    assert (new["fid"] == 0).all()                         # row 1 as it was, now afg flight 0
    for k in set(old) - {"fid", "meta"}:
        np.testing.assert_array_equal(new[k], old[k][old["fid"] == 1] if old[k].shape == old["t"].shape
                                      else old[k][1:], err_msg=k)


def test_slant_distance_in_afgs_datum(tmp_path):
    # afg puts the microphone at elevation + 2 m above sea level (steps 4 and 5's curve check): a baro-only stretch
    # of a mixed row must give the true slant distance there, which v3.1 had about 110 m too far up
    h_msl, side, elev = 450.0, 1500.0, 0.0
    p = straight(h_msl, side=side)
    p[p[:, 0] > -200.0, 4] = np.nan
    z, cls = cache([p])
    obs = geodetic_to_ecef(LAT, LON, elev + 2.0)
    d = {}
    for name, fn in (("new", common.afg_tracks), ("old", v31_afg_tracks)):
        fn(z, cls, {0: (-300.0, 300.0)}, tmp_path / f"{name}.npz")
        R = Resampled(Flights(tmp_path / f"{name}.npz"), dt=1.0)
        d[name] = float(np.linalg.norm(R.ecef - obs, axis=1).min())
    want = np.hypot(side, h_msl - elev - 2.0)
    assert d["new"] == pytest.approx(want, abs=1.0)
    assert d["old"] - want == pytest.approx(np.hypot(side, h_msl + LOW_HPA * HPA_TO_M - 2.0) - want, abs=1.0)


def sparse_row(t, baro_only):
    """straight(500) at times t with geometric heights except where baro_only, and baro only on 2 of the geometric
    samples: 2 samples with both, so no offset, and heights() drops every baro-only sample."""
    p = straight(500.0, t=t)
    p[baro_only, 4] = np.nan
    geom = np.flatnonzero(~baro_only)
    p[geom[2:], 3] = np.nan
    return p


def test_dropped_stretch_splits_the_track_as_resample_does(tmp_path):
    # a baro-only stretch longer than 45 s inside a row with too few pairs: steps 2 and 3 drop it and split the row
    # there (resample drops, then splits at gaps > 45 s); afg's tracks must not bridge it with an interpolated path
    t = np.arange(-300.0, 301.0, 2.0)
    mid = (t > -40.0) & (t < 40.0)                          # 78 s of baro-only samples
    z, cls = cache([sparse_row(t, mid)])
    S = common.resample(z, cls, ("prop",), dt=2.0)
    assert len(np.unique(S["fid"])) == 2 and not ((S["t"] > -40.0) & (S["t"] < 40.0)).any()
    o_new, new, o_old, _old = both(z, cls, {0: (-300.0, 300.0)}, tmp_path)
    assert len(o_old) == 1                                  # v3.1: one flight across the stretch
    assert [(a, b) for _r, a, b in o_new.values()] == [(-300.0, -40.0), (40.0, 300.0)]
    np.testing.assert_array_equal(new["t"], t[~mid])
    R = Resampled(Flights(tmp_path / "new.npz"), dt=1.0)
    assert not ((R.t > -40.0) & (R.t < 40.0)).any()


def test_a_piece_of_only_dropped_samples_has_no_owner_entry(tmp_path):
    # the stretch after a 60 s gap is all baro-only: it forms no afg flight, so step 4's fid lookup cannot land on an
    # owner entry with no samples
    t = np.r_[np.arange(-300.0, 0.0, 2.0), np.arange(60.0, 300.0, 2.0)]
    z, cls = cache([sparse_row(t, t > 0.0)])
    o_new, new, o_old, old = both(z, cls, {0: (-300.0, 300.0)}, tmp_path)
    assert len(o_old) == 2 and set(old["fid"]) == {0, 1}    # v3.1: both pieces, the second at standard pressure
    assert list(o_new.values()) == [(0, -300.0, -2.0)]
    assert set(new["fid"]) == set(o_new)                    # every owner entry has samples


def test_a_dropped_samples_break_passes_to_the_next_kept_one(tmp_path):
    # a break flag (bit 1) on a sample that is dropped still splits the track, at the next sample kept
    t = np.arange(-300.0, 301.0, 2.0)
    mid = (t >= -10.0) & (t <= 10.0)                        # 22 s: under the 45 s gap, no split from the gap alone
    p = sparse_row(t, mid)
    p[t == 0.0, 8] = 1
    z, cls = cache([p])
    o_new = common.afg_tracks(z, cls, {0: (-300.0, 300.0)}, tmp_path / "t.npz")
    assert [(a, b) for _r, a, b in o_new.values()] == [(-300.0, -12.0), (12.0, 300.0)]
    p[t == 0.0, 8] = 0
    z, cls = cache([p])
    assert len(common.afg_tracks(z, cls, {0: (-300.0, 300.0)}, tmp_path / "u.npz")) == 1
