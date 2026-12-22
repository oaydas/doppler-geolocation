"""flyloc.adsb.extract on a fake day archive (two aircraft, one tar part): the day's region cache is an npz stored
without compression (written in seconds, loaded without decompressing; the arrays are the same), and np.load reads
it as before."""
import gzip
import io
import json
import tarfile
import zipfile

import numpy as np
from conftest import US  # noqa: F401 (puts flyloc on sys.path)

from flyloc import adsb

DATE, BOX = "2024-01-01", (24.0, -125.0, 50.0, -66.0)


def _trace(icao, lat, lon, cat="A1"):
    rows = [[t, lat + 0.01 * t, lon, 3000, 60.0, 90.0, 0, 0.0, {"category": cat} if t == 0 else None]
            for t in range(0, 40, 4)]
    return gzip.compress(json.dumps({"icao": icao, "r": "N1", "t": "C172", "desc": "", "timestamp": 1704067200.0,
                                     "trace": rows}).encode())


def test_the_region_cache_is_stored_uncompressed_and_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("FLYLOC_DATA", str(tmp_path))
    d = adsb.day_dir(DATE)
    d.mkdir(parents=True)
    with tarfile.open(d / f"{adsb.tag_for(DATE)[1]}.tar", "w") as tf:
        for name, blob in (("traces/23/trace_full_a12345.json", _trace("a12345", 40.0, -100.0)),
                           ("traces/45/trace_full_c0ffee.json", _trace("c0ffee", 10.0, 10.0))):   # outside the box
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tf.addfile(info, io.BytesIO(blob))
    out = adsb.extract(DATE, BOX, workers=1)
    assert out == adsb.cache_path(DATE, BOX)
    with zipfile.ZipFile(out) as zf:
        assert {i.compress_type for i in zf.infolist()} == {zipfile.ZIP_STORED}
    with np.load(out, allow_pickle=False) as z:
        assert z["icao"].tolist() == ["a12345"] and z["length"].tolist() == [10] and z["pts"].shape == (10, 9)
        assert np.allclose(z["pts"][:, 1], 40.0 + 0.01 * np.arange(0, 40, 4))
