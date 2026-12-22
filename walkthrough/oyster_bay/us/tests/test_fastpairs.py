"""The compiled neighbour search (fastpairs.py) against the KD-tree one: the same pairs.npz, byte for byte, on
synthetic traffic, with no clock, a given clock and mode C's windows; and the count known beforehand is exact."""
import hashlib
import re

import numpy as np
import pytest
import step2_pairs as s2
from test_step2_windows import EVS, T0, Flat, _pass

fastpairs = pytest.importorskip("fastpairs")
pytest.importorskip("numba")


def traffic(n, seed):
    """n straight passes over a 30 km square within 40 minutes, any heading: crossing and near-parallel pairs."""
    r = np.random.default_rng(seed)
    P = [_pass(r.uniform(0, 2400), r.uniform(48, 84), r.uniform(0, 360), r.uniform(-9000, 9000), r.uniform(150, 1500),
               r.uniform(-15000, 15000), r.uniform(-15000, 15000)) for _ in range(n)]
    S = {k: np.concatenate([p[k] for p in P]) for k in P[0]}
    S["fid"] = np.concatenate([np.full(p["t"].size, i, np.int32) for i, p in enumerate(P)])
    S["src"] = np.arange(n)
    return S


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(s2, "load_cache", lambda: (None, None))
    monkeypatch.setattr(s2, "Terrain", Flat)
    monkeypatch.setattr(s2, "events", lambda: (EVS, None, None))

    def go(S, mode, clock=None, windows=()):
        work = tmp_path / mode
        work.mkdir(exist_ok=True)
        monkeypatch.setenv("STEP2_MODE", mode)
        monkeypatch.setattr(s2, "day_samples", lambda z, cls, classes: S)
        monkeypatch.setattr(s2, "WORK", work)
        monkeypatch.setattr(s2, "CLOCK", clock)
        monkeypatch.setattr(s2, "WINDOWS", windows)
        s2.main()
        out = capsys.readouterr().out
        n = [int(re.search(p, out)[1]) for p in (r"(\d+) nearby sample pairs to check", r"(\d+) nearby sample pairs "
                                                 r"checked", r"checked, (\d+) flight pairs survive")]
        return {f: hashlib.sha256((work / f).read_bytes()).hexdigest() for f in ("pairs.npz", "pairs_diag.json")}, n
    return go


@pytest.mark.parametrize("kw", [{}, {"clock": {"rec_start_utc": T0, "tol_s": 600.0}},
                                {"windows": ((T0, 900.0), (T0 + 3600, 60.0))}])
def test_the_compiled_search_gives_the_same_pairs(run, kw):
    S = traffic(70, 3)
    ref, n_ref = run(S, "reference", **kw)
    fast, n_fast = run(S, "fast", **kw)
    assert ref == fast and n_ref == n_fast
    assert n_ref[0] == n_ref[1] > 100_000 and n_ref[2] > 20            # counted before = checked after; a real test


def test_no_traffic_that_fits(run):
    S = traffic(3, 1)
    S["gs"][:] = 10.0                                                   # nothing fast enough for either fly-over
    ref, fast = run(S, "reference"), run(S, "fast")
    assert ref == fast and ref[1] == [0, 0, 0]


def test_mode_of():
    assert fastpairs.mode_of({}) == "fast" and fastpairs.mode_of({"STEP2_MODE": "reference"}) == "reference"
    with pytest.raises(SystemExit, match="STEP2_MODE"):
        fastpairs.mode_of({"STEP2_MODE": "quick"})
