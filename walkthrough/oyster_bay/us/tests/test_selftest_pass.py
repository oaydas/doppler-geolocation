"""v3.2 PR-5f: dev/selftest_pass.py, the pass test's check without the key, on the flat synthetic world
(test_pass_test): random wrong clocks and wrong spots over silent traffic, a noise map that carries other planes'
tones. No ADS-B day, no real spectrogram, no network; nothing here is real."""
import json

import numpy as np
import selftest_pass as sp
from scipy.spatial import cKDTree
from test_pass_test import _random_planes, _spec
from test_quiet_heard import MIC, REC0, REC_LEN, draw, flat_tracks, noise, track

import pass_test as pt

import settings


def test_the_draws_are_wrong_spots_on_the_ring_or_in_conus_and_clocks_on_the_day():
    from afg.geo import latlon_to_local_en
    day0 = float(np.datetime64("2024-01-01", "s").astype("int64"))
    evs = [{"t_rec": 300.0, "half_span_s": 40.0}]
    a = sp.draw_specs(np.random.default_rng(3), 200, day0, 2400.0, near=(40.0, -100.0), evs=evs, slack_s=3.0)
    assert a == sp.draw_specs(np.random.default_rng(3), 200, day0, 2400.0, near=(40.0, -100.0), evs=evs, slack_s=3.0)
    e, n = latlon_to_local_en(np.array([x["lat"] for x in a]), np.array([x["lon"] for x in a]), 40.0, -100.0)
    r = np.hypot(e, n) / 1000.0
    assert r.min() >= 49.9 and r.max() <= 200.1 and np.median(r) > 125.0          # uniform in area: outer half denser
    t = np.array([x["rec0"] for x in a]) - day0
    assert t.min() >= 0.0 and t.max() < 86400.0 - 2400.0
    assert all(x["evs"] == evs and x["slack_s"] == 3.0 and x["elev"] == 0.0 for x in a)
    b = sp.draw_specs(np.random.default_rng(4), 100, day0, 2400.0)
    lat, lon = np.array([x["lat"] for x in b]), np.array([x["lon"] for x in b])
    c = settings.CONUS
    assert (lat >= c[0]).all() and (lat <= c[2]).all() and (lon >= c[1]).all() and (lon <= c[3]).all()


def test_on_the_synthetic_world_luck_stays_within_its_bounds_and_the_report_names_no_site():
    """Silent traffic round the origin, a noise map with four other planes' tones; every wrong hypothesis is a clock
    drawn uniformly over the recording's day (here: over +-1 h, the tracks' span) and a spot moved by up to 3 km. The
    shares of q_rank <= x stay within x + 3 sigma, found within PT_ALPHA + 3 sigma, and the report holds counts and
    percentages only."""
    st = pt.PassSettings(steady_s=0.0)
    rng = np.random.default_rng(21)
    W, f, t = noise(31)
    for k in range(4):
        draw(W, f, t, track(t_cpa=float(rng.uniform(100, REC_LEN - 100)), d=float(rng.uniform(500, 2500)),
                            heading_y=bool(k % 2)), MIC, float(rng.uniform(70, 250)), level_db=10.0)
    pm = pt.map_from_spec({"f": f, "t": t, "W": W}, st)
    tr, _ = flat_tracks(_random_planes(rng, 60, 200))
    specs = []
    for _ in range(6):
        s = _spec(evs=[{"t_rec": 900.0, "half_span_s": 60.0}], rec0=REC0 + float(rng.uniform(-300.0, 300.0)))
        s["mic"] = MIC + np.array([rng.uniform(-3000, 3000), rng.uniform(-3000, 3000), 0.0])
        specs.append(s)
    stats = sp.run(pm, tr, cKDTree(tr.X), specs, [], REC_LEN, st)
    summ = sp.summarize(stats)
    assert summ["passes"] >= 100 and summ["draws_with_pass"] == 6
    assert not any(r["above"] for r in summ["levels"]) and not summ["found_above"]
    assert summ["mean_q"] <= settings.PT_ALPHA + 1e-12
    rep = sp.text(summ)
    assert "ABOVE" not in rep and "lat" not in rep and "UTC" not in rep and str(int(REC0)) not in rep
    json.dumps(summ)                                         # the --json summary is plain JSON


def test_main_reports_from_the_loaded_recording_without_printing_the_spot(monkeypatch, capsys, tmp_path):
    """main() with the recording's loaders stood in (an empty world: no pass at any drawn spot): it reports, writes
    its JSON, and prints neither the --near point nor a clock."""
    W, f, t = noise(2)
    pm = pt.map_from_spec({"f": f, "t": t, "W": W}, pt.PassSettings(steady_s=0.0))
    tr, _ = flat_tracks([(1, track(t_cpa=500.0), 3000.0)])
    day0 = float(np.datetime64("2024-01-01", "s").astype("int64"))
    monkeypatch.setattr(sp, "load", lambda: (pm, tr, cKDTree(tr.X), [], [], day0, REC_LEN))
    out = tmp_path / "s.json"
    assert sp.main(["--n", "3", "--near", "41.2345,-99.8765", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "3 wrong hypotheses" in text and "no pass was tested" in text
    assert "41.23" not in text and "99.87" not in text and json.loads(out.read_text())["draws"] == 3
