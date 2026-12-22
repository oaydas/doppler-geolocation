"""v3.1.1 (PLAN_v3.2 4c): step 2's height bound uses the height above the ground under each plane, not above sea
level. The datum is step 3's (ground at ellipsoidal height elevation + GEOID_N), sea-level ground gives v3.1's h + 30
bit for bit, the terrain is sampled only where pick()'s other tests pass, and common.Terrain.sample (now one lookup
per tile) gives the very heights its v3.1 per-point loop gave.

The tiles, sites, heights and speeds here are synthetic (choice); the seeds are arbitrary (choice)."""
import os
from pathlib import Path

import numpy as np
import pytest
import step2_pairs as s2
from PIL import Image

import common

from flyloc import geo

LAT, LON = 38.0, -97.0


class Ground:
    """A Terrain stand-in: constant elevation (m above sea level), and a record of every point it was asked for."""

    def __init__(self, elev=0.0):
        self.elev, self.asked, self.tiles = elev, [], 0

    def prefetch(self, lat, lon, keep=True):
        assert keep is False                                   # step 2 never holds the country's tiles
        self.tiles += 1
        return 1

    def sample(self, lat, lon, keep=True):
        assert keep is False
        self.asked.append(np.column_stack([lat, lon]))
        return np.full(np.shape(lat), float(self.elev))


def _S(n=400, seed=1):
    """common.resample's columns for n random samples around (LAT, LON)."""
    rng = np.random.default_rng(seed)
    lat, lon = geo.offset(np.full(n, LAT), np.full(n, LON), rng.uniform(-2e4, 2e4, n), rng.uniform(-2e4, 2e4, n))
    return {"lat": lat, "lon": lon, "h": rng.uniform(-100.0, 4000.0, n), "gs": rng.uniform(5.0, 200.0, n),
            "trk": rng.uniform(-np.pi, np.pi, n), "t": rng.uniform(0.0, 7200.0, n), "fid": np.arange(n)}


def _e(v=(48.0, 72.0), k=(1.0, 3.0), d=(200.0, 3000.0), t_rec=600.0):
    return {"v_min": v[0], "v_max": v[1], "k_min": k[0], "k_max": k[1], "d_min": d[0], "d_max": d[1], "t_rec": t_rec,
            "t_tol": 5.0}


def _pick_v31(S, e, clock=None):
    """v3.1's pick(), as it stood inside step2_pairs.main() (hagl = h + 30)."""
    hagl = S["h"] + 30.0
    m = (S["gs"] >= e["v_min"]) & (S["gs"] <= e["v_max"]) & (hagl > 30)
    k_mid = 0.5 * (e["k_min"] + e["k_max"])
    d_nom = S["gs"] ** 2 / k_mid
    m &= (hagl < e["d_max"]) & (d_nom > e["d_min"] * 0.8) & (d_nom < e["d_max"] * 1.2)
    if clock:
        t_heard = clock["rec_start_utc"] + e["t_rec"]
        pad = clock["tol_s"] + e.get("t_tol", 5.0) + common.CLOCK_SLACK
        m &= (S["t"] >= t_heard - pad - e["d_max"] / common.C) & (S["t"] <= t_heard + pad - e["d_min"] / common.C)
    idx = np.flatnonzero(m)
    return idx, S["t"][idx] + d_nom[idx] / common.C


# ---- the datum ---------------------------------------------------------------------------------------------------

def test_sea_level_ground_gives_v31s_h_plus_30_bit_for_bit():
    S = _S()
    need = np.ones(S["h"].size, bool)
    hagl, n, tiles, _ = s2.heights_above_ground(S, need, Ground(0.0))
    assert n == S["h"].size and tiles == 1
    assert np.array_equal(hagl, S["h"] + 30.0)                  # not just close: the same floats


def test_height_above_ground_falls_by_the_elevation():
    S = _S()
    hagl, *_ = s2.heights_above_ground(S, np.ones(S["h"].size, bool), Ground(1500.0))
    np.testing.assert_allclose(hagl, S["h"] + 30.0 - 1500.0, rtol=0, atol=1e-9)


def test_datum_is_step3s():
    # step 3 puts the microphone at ellipsoidal height elevation + GEOID_N + 2 (step3_quiet.py); a plane H m above
    # that microphone is H + 2 m above the ground under it, at any elevation
    for elev in (0.0, 450.0, 1600.0, 3000.0):
        mic = elev + common.GEOID_N + 2.0
        S = {"lat": np.array([LAT]), "lon": np.array([LON]), "h": np.array([mic + 500.0])}
        hagl, *_ = s2.heights_above_ground(S, np.array([True]), Ground(elev))
        assert hagl[0] == pytest.approx(502.0)
    # one geoid height for steps 2, 3 and 5 and quiet_audit (v3.1 wrote -30 out in steps 3 and 5; the same float:
    # x + -30.0 is x - 30.0), so none can drift from the others
    assert s2.GEOID_N == -30.0
    for name in ("step3_quiet.py", "step5_holdout.py", "quiet_audit.py"):
        src = (common.HERE / name).read_text()
        assert "GEOID_N + 2.0" in src and "- 30.0 + 2.0" not in src, name


def test_terrain_only_where_the_prefilter_passes():
    S = _S()
    need = (S["gs"] > 50) & (S["gs"] < 80)
    g = Ground(200.0)
    hagl, n, *_ = s2.heights_above_ground(S, need, g)
    asked = np.concatenate(g.asked)
    assert n == need.sum() == len(asked)
    np.testing.assert_array_equal(asked, np.column_stack([S["lat"][need], S["lon"][need]]))
    assert np.isfinite(hagl[need]).all() and np.isnan(hagl[~need]).all()
    g = Ground()
    assert s2.heights_above_ground(S, np.zeros(S["h"].size, bool), g)[1:3] == (0, 0) and g.asked == []


# ---- pick() --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("clock", [None, {"rec_start_utc": 1000.0, "tol_s": 600.0}])
def test_pick_at_sea_level_is_v31s(monkeypatch, clock):
    monkeypatch.setattr(s2, "CLOCK", clock)
    S = _S(4000, seed=2)
    for e in (_e(), _e((56.0, 84.0), (1.6, 3.6), (300.0, 2500.0), 1500.0), _e((15.0, 190.0), (0.5, 6.0))):
        pre = s2.prefilter(S, e)
        hagl, *_ = s2.heights_above_ground(S, pre[0], Ground(0.0))
        idx, heard = s2.pick(S, e, hagl, pre)
        idx0, heard0 = _pick_v31(S, e, clock)
        assert idx.size > 0 and np.array_equal(idx, idx0) and np.array_equal(heard, heard0)


def test_skipping_samples_below_the_floor_changes_no_pick():
    # needs_terrain leaves out prefiltered samples with h - GEOID_N <= 30; over any ground (here 0 m, 0.4 m, 900 m,
    # and a mix with exact zeros) the picks equal those with every prefiltered sample looked up
    S = _S(4000, seed=3)
    S["h"][:50] = -30.0 + np.linspace(-1.0, 1.0, 50)              # around the bound itself
    rng = np.random.default_rng(4)
    n = S["h"].size
    mixed = dict(zip(S["lat"].tolist(), np.where(rng.random(n) < 0.5, 0.0, rng.uniform(0.0, 2000.0, n))))

    class Mixed(Ground):                                          # each sample's own ground, by its latitude
        def sample(self, lat, lon, keep=True):
            return np.array([mixed[a] for a in lat.tolist()])

    for e in (_e(d=(100.0, 3000.0)), _e((15.0, 190.0), (0.5, 6.0), (50.0, 4000.0))):
        pre = s2.prefilter(S, e)
        need = s2.needs_terrain(S, pre)
        assert 0 < need.sum() < pre[0].sum()
        for g in (lambda: Ground(0.0), lambda: Ground(0.4), lambda: Ground(900.0), lambda: Mixed()):
            all_, *_ = s2.heights_above_ground(S, pre[0], g())
            some, *_ = s2.heights_above_ground(S, need, g())
            want, got = s2.pick(S, e, all_, pre), s2.pick(S, e, some, pre)
            assert np.array_equal(want[0], got[0]) and np.array_equal(want[1], got[1])


def test_pick_keeps_a_low_pass_over_high_ground_and_drops_a_taxiing_plane():
    # a site 1600 m above sea level: a plane 300 m above the ground there is at h = 1600 - 30 + 300 (ellipsoid);
    # v3.1 took it as 1900 m up, above this fly-over's 1800 m slant limit, and dropped it. A plane 10 m above the
    # ground (taxiing) was 1610 m up for v3.1, and kept.
    elev = 1600.0
    S = {"lat": np.full(2, LAT), "lon": np.full(2, LON), "h": elev - 30.0 + np.array([300.0, 10.0]),
         "gs": np.full(2, 60.0), "t": np.zeros(2)}
    e = _e(d=(200.0, 1800.0))
    pre = s2.prefilter(S, e)
    assert pre[0].all()
    hagl, *_ = s2.heights_above_ground(S, pre[0], Ground(elev))
    np.testing.assert_allclose(hagl, [300.0, 10.0])
    assert s2.pick(S, e, hagl, pre)[0].tolist() == [0]
    assert _pick_v31(S, e)[0].tolist() == [1]


def test_abeam_slant_distance_over_high_ground():
    # step2 geometry over a 1600 m site: A flies north 300 m above the ground, the microphone 1500 m east of it; B
    # flies east 2000 m north of the microphone. Above the ground the slants are hypot(1500, 300) and
    # hypot(2000, 300), and the curves' steepness k = v^2 / d fits windows set around them; v3.1's heights put both
    # 1.9 km up, so its k misses the windows.
    elev = 1600.0
    e_, n_ = np.array([0.0, 1500.0]), np.array([0.0, 2000.0])
    lat, lon = geo.offset(np.full(2, LAT), np.full(2, LON), e_, n_)
    S = {"lat": lat, "lon": lon, "trk": np.radians([0.0, 90.0]), "gs": np.array([60.0, 70.0]),
         "h": np.full(2, elev - 30.0 + 300.0), "t": np.array([0.0, 900.0]), "fid": np.arange(2)}
    X = geo.ecef(lat, lon, np.zeros(2))
    dA, dB = np.hypot(1500, 300), np.hypot(2000, 300)
    gap = (S["t"][1] + dB / common.C) - (S["t"][0] + dA / common.C)
    e1 = {"k_min": 60 ** 2 / dA * 0.9, "k_max": 60 ** 2 / dA * 1.1, "d_min": 500.0, "d_max": 3000.0}
    e2 = {"k_min": 70 ** 2 / dB * 0.9, "k_max": 70 ** 2 / dB * 1.1, "d_min": 500.0, "d_max": 3000.0}
    hagl, *_ = s2.heights_above_ground(S, np.ones(2, bool), Ground(elev))
    out = s2.abeam_spots(S, X, hagl, np.array([0]), np.array([1]), e1, e2, gap)
    assert out[5].tolist() == [True]
    np.testing.assert_allclose([out[6][0], out[7][0]], [dA, dB], atol=1.0)
    old = s2.abeam_spots(S, X, S["h"] + 30.0, np.array([0]), np.array([1]), e1, e2, gap)
    assert old[5].tolist() == [False]


def test_main_samples_terrain_only_for_prefiltered_samples(monkeypatch, tmp_path, capsys):
    # the fixture recording's E1 (48-72 m/s) and E2 (56-84 m/s): of a day of 5-200 m/s samples, only those in
    # either prefilter are looked up
    S = _S(3000, seed=5)
    S["src"] = np.arange(S["h"].size)
    g = Ground(0.0)
    monkeypatch.setattr(s2, "load_cache", lambda: (None, None))
    monkeypatch.setattr(s2, "day_samples", lambda z, cls, classes: S)
    monkeypatch.setattr(s2, "Terrain", lambda: g)
    monkeypatch.setattr(s2, "WORK", tmp_path)
    monkeypatch.setattr(s2, "CLOCK", None)
    s2.main()
    (e1, e2), _, _ = common.events()
    pre = s2.prefilter(S, e1)[0] | s2.prefilter(S, e2)[0]
    need = pre & (S["h"] + 30.0 > 30)                         # and above v3.1's floor: no ground lets the rest pass
    asked = np.concatenate(g.asked)
    assert 0 < len(asked) == need.sum() < pre.sum() < S["h"].size
    assert f"terrain under {need.sum()} samples (1 tiles," in capsys.readouterr().out
    assert (tmp_path / "pairs.npz").exists()


# ---- common.Terrain ----------------------------------------------------------------------------------------------

def _write_tile(folder, key, elev):
    """A Terrarium tile: height + 32768 = R * 256 + G + B / 256."""
    v = elev + 32768.0
    r = np.floor(v / 256)
    g = np.floor(v - r * 256)
    b = np.round((v - r * 256 - g) * 256)
    Image.fromarray(np.stack([r, g, b], -1).astype(np.uint8), "RGB").save(folder / f"9_{key[0]}_{key[1]}.png")


def _sample_v31(ter, lat, lon):
    """v3.1's Terrain.sample: one lookup per point."""
    x, y = ter._xy(lat, lon)
    tx, ty = np.floor(x).astype(int), np.floor(y).astype(int)
    px = np.clip(((x - tx) * 256).astype(int), 0, 255)
    py = np.clip(((y - ty) * 256).astype(int), 0, 255)
    out = np.array([ter._tile((a, b))[d, c] for a, b, c, d in
                    zip(np.ravel(tx), np.ravel(ty), np.ravel(px), np.ravel(py))], float)
    return np.maximum(out, 0.0).reshape(np.shape(x))


@pytest.fixture
def tiles(tmp_path):
    """Synthetic tiles (2 x 2 around LAT, LON, heights -50 .. 3000 m, with fractions) in a shared folder."""
    shared = tmp_path / "shared"
    shared.mkdir()
    ter = common.Terrain(shared=shared, local=tmp_path / "work")
    x, y = ter._xy(LAT, LON)
    rng = np.random.default_rng(7)
    keys = [(int(x) + i, int(y) + j) for i in (0, 1) for j in (0, 1)]
    for k in keys:
        _write_tile(shared, k, np.round(rng.uniform(-50.0, 3000.0, (256, 256)) * 256) / 256)
    n = 2 ** common.Terrain.ZOOM                              # the tiles' corners, for points on every tile
    lon_w, lon_e = keys[0][0] / n * 360 - 180, (keys[0][0] + 2) / n * 360 - 180
    lat_of = lambda ty: np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * ty / n))))
    return shared, tmp_path, (lat_of(keys[0][1] + 2), lat_of(keys[0][1]), lon_w, lon_e)


def test_vectorised_sample_is_v31s_per_point_loop(tiles):
    shared, root, (s, nth, w, e) = tiles
    rng = np.random.default_rng(8)
    lat, lon = rng.uniform(s + 1e-6, nth - 1e-6, (50, 40)), rng.uniform(w + 1e-6, e - 1e-6, (50, 40))
    new = common.Terrain(shared=shared, local=root / "work")
    got = new.sample(lat, lon)
    want = _sample_v31(common.Terrain(shared=shared, local=root / "work"), lat, lon)
    assert got.shape == (50, 40) and np.array_equal(got, want)
    assert (got == 0).any() and got.max() > 2000                 # water clipped to sea level; high ground kept
    assert len(new.cache) == 4
    lean = common.Terrain(shared=shared, local=root / "work")
    assert np.array_equal(lean.sample(lat, lon, keep=False), want) and lean.cache == {}
    assert lean.prefetch(lat, lon, keep=False) == 4 and lean.cache == {}      # on disk already: nothing to fetch
    one = new.sample(lat[0, 0], lon[0, 0])
    assert np.shape(one) == () and one == want[0, 0]
    assert new.sample(np.array([]), np.array([])).shape == (0,)


def test_keep_false_downloads_into_the_shared_cache(tiles, monkeypatch):
    shared, root, (s, nth, w, e) = tiles
    src = root / "server"
    src.mkdir()
    for p in shared.glob("*.png"):
        p.rename(src / p.name)
    got = []
    from flyloc import net

    def fake_many(items, **kw):                       # what one aria2c batch would write: each whole file
        for url, dst in items:
            got.append(url)
            z, x, y = url.rsplit("/", 3)[1:]
            Path(dst).write_bytes((src / f"{z}_{x}_{y.removesuffix('.png')}.png").read_bytes())
        return [Path(d) for _u, d in items]

    monkeypatch.setattr(net, "download_many", fake_many)
    monkeypatch.setattr(net, "download", lambda url, dst, **kw: fake_many([(url, dst)])[0])
    ter = common.Terrain(shared=shared, local=root / "work")
    lat, lon = np.array([0.5 * (s + nth)]), np.array([0.5 * (w + e)])
    assert ter.prefetch(lat, lon, keep=False) == 1 and len(got) == 1 and ter.cache == {}
    assert len(list(shared.glob("*.png"))) == 1 and not list(shared.glob("*.part"))
    ter.sample(lat, lon, keep=False)
    assert len(got) == 1                                          # read from the shared cache, not downloaded again


FAILING_ARIA2C = """#!/bin/sh
# stands in for aria2c: writes a partial file and aria2's control file for every download, then fails
for a in "$@"; do case "$a" in --input-file=*) f="${a#--input-file=}";; esac; done
dir=""; while read -r line; do case "$line" in dir=*) dir="${line#dir=}";; out=*) o="${line#out=}"
  printf 'part' > "$dir/$o"; printf 'ctl' > "$dir/$o.aria2";; esac; done < "$f"
echo "errorCode=1 dropped" >&2; exit 1
"""


def test_a_failed_download_is_retried_by_aria2_then_stops_the_step(tiles, monkeypatch):
    # step 2 fetches thousands of tiles: aria2c retries a dropped connection itself (--max-tries); a tile that
    # still fails stops the step with an OSError and leaves no partial file in the shared cache
    import conftest

    from flyloc import net
    shared, root, (s, nth, w, e) = tiles
    for p in shared.glob("*.png"):
        p.unlink()
    bin_dir = root / "bin"
    bin_dir.mkdir()
    (bin_dir / "aria2c").write_text(FAILING_ARIA2C)
    (bin_dir / "aria2c").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setattr(net, "download_many", conftest.REAL_NET["download_many"])
    assert "--max-tries=8" in net._common(1)
    lat, lon = np.array([0.5 * (s + nth)]), np.array([0.5 * (w + e)])
    with pytest.raises(OSError, match="could not download 1 of 1"):
        common.Terrain(shared=shared, local=root / "work").prefetch(lat, lon, keep=False)
    assert not list(shared.iterdir())                             # no tile, no .part, no .aria2 left behind
