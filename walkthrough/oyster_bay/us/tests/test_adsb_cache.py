"""The day's extract (flyloc.adsb, v3.3): written without holding the day in memory, the same bytes np.savez wrote
before, and read back with the points left on disk."""
import gzip
import io
import json
import tarfile
from concurrent.futures import Future

import numpy as np
import pytest

from flyloc import adsb

BOX = (24.0, -125.0, 50.0, -66.0)
DATE = "2026-09-08"


def trace(icao, n, lat=40.0, **kw):
    pts = [[4.0 * i, lat + .001 * i, -75.0, 5000 + i, 120.0, 45.0, 0, 64, None, "adsb_icao", 5100 if i % 3 else None]
           for i in range(n)]
    pts[0][3] = "ground"                                 # never kept
    return dict({"icao": icao, "timestamp": 1.7e9, "trace": pts, "t": "C172", "desc": "CESSNA 172"}, **kw)


@pytest.fixture
def day(tmp_path, monkeypatch):
    monkeypatch.setattr(adsb, "day_dir", lambda date, variant="prod": tmp_path)
    monkeypatch.setattr(adsb, "ProcessPoolExecutor", Now)
    return tmp_path


class Now:
    """An executor that runs each task on the spot."""
    def __init__(self, workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def submit(self, f, x):
        done = Future()
        done.set_result(f(x))
        return done


def archive(folder, traces):
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w") as t:
        for d in traces:
            raw = gzip.compress(json.dumps(d).encode())
            m = tarfile.TarInfo(f"./traces/{d['icao'][-2:]}/trace_full_{d['icao']}.json")
            m.size = len(raw)
            t.addfile(m, io.BytesIO(raw))
    b = blob.getvalue()
    (folder / "day.tar.aa").write_bytes(b[: len(b) // 2])      # split anywhere, as the release is
    (folder / "day.tar.ab").write_bytes(b[len(b) // 2:])


def test_the_extract_is_what_np_savez_wrote(day):
    traces = [trace(f"a{i:05x}", 3 + i % 7, r=f"N{i}") for i in range(450)]      # over two batches
    traces += [trace("abcdef", 9, lat=60.0), trace("ab0001", 2)]                 # outside the box; one point left
    archive(day, traces)
    out = adsb.extract(DATE, BOX, workers=2)
    rows = [f for d in traces for f in adsb._filter_batch(([json.dumps(d).encode()], BOX))]
    assert len(rows) == 450
    lens = np.array([len(f[5]) for f in rows])
    old = day / "old.npz"
    np.savez(old, box=np.array(BOX), icao=np.array([f[0] for f in rows]), reg=np.array([f[1] for f in rows]),
             type=np.array([f[2] for f in rows]), desc=np.array([f[3] for f in rows]),
             cat=np.array([f[4] for f in rows]), start=np.concatenate([[0], np.cumsum(lens)[:-1]]), length=lens,
             pts=np.concatenate([f[5] for f in rows]))
    assert out.read_bytes() == old.read_bytes()
    assert sorted(p.name for p in day.iterdir()) == sorted(["day.tar.aa", "day.tar.ab", "old.npz", out.name])


def test_no_aircraft_in_the_box_leaves_nothing_behind(day):
    archive(day, [trace("abcdef", 9, lat=60.0)])
    with pytest.raises(RuntimeError, match="no aircraft"):
        adsb.extract(DATE, BOX, workers=2)
    assert sorted(p.name for p in day.iterdir()) == ["day.tar.aa", "day.tar.ab"]


@pytest.mark.parametrize("save", [np.savez, np.savez_compressed])
def test_read_cache_gives_what_is_stored(tmp_path, save):
    p = tmp_path / "region.npz"
    pts = np.arange(90.0).reshape(10, 9)
    save(p, icao=np.array(["a", "bcd"]), start=np.array([0, 4]), length=np.array([4, 6]), pts=pts)
    z = adsb.read_cache(p)
    assert sorted(z) == ["icao", "length", "pts", "start"] and list(z["icao"]) == ["a", "bcd"]
    assert np.array_equal(z["pts"], pts) and type(z["pts"]) is np.ndarray and z["pts"].dtype == pts.dtype
    if save is np.savez:
        assert not z["pts"].flags.writeable and not z["pts"].flags.owndata          # a map of the file, not a copy
