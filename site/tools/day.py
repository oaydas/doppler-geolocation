"""Build the website's US map from one real run: site/data/tracks.webp and site/data/day.json.

    WALK_DATA=... python site/tools/day.py [NAME]          NAME: the run's folder in $WALK_DATA/us (default oyster_bay)

Reads the day's flight extract (step 1) and what steps 2 to 5 left in $WALK_DATA/us/NAME. The map is the Albers
projection of us-atlas' states-albers-10m.json (975 x 610), so points and outlines share one plane. The tracks become
one density picture: no single aircraft can be picked out of it.
"""
import ast
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SITE = Path(__file__).resolve().parents[1]
US = SITE.parent / "walkthrough" / "oyster_bay" / "us"
sys.path[:0] = [str(US), str(SITE.parent / "flyover-locate")]
W, H, ZOOM = 975, 610, 2


def albers(lat, lon):
    """d3.geoAlbers at scale 1300, moved to (487.5, 305): the projection us-atlas uses for the lower 48 states."""
    p0, p1 = np.radians(29.5), np.radians(45.5)
    n = (np.sin(p0) + np.sin(p1)) / 2
    c = np.cos(p0) ** 2 + 2 * n * np.sin(p0)
    r0 = np.sqrt(c) / n

    def raw(la, lo):
        r = np.sqrt(np.maximum(c - 2 * n * np.sin(la), 0)) / n
        return r * np.sin(n * lo), r0 - r * np.cos(n * lo)

    x, y = raw(np.radians(lat), np.radians(np.asarray(lon) + 96))
    x0, y0 = raw(np.radians(38.7), np.radians(-0.6))
    return 487.5 + 1300 * (x - x0), 305 - 1300 * (y - y0)


def points(cache, chunk=4_000_000):
    """The extract's positions, a slice of rows at a time: the whole array can be larger than memory."""
    with zipfile.ZipFile(cache) as z, z.open("pts.npy") as f:
        version = np.lib.format.read_magic(f)
        head = f.read(int.from_bytes(f.read(2 if version[0] == 1 else 4), "little"))
        meta = ast.literal_eval(head.decode("latin1"))
        dtype, (rows, cols) = np.dtype(meta["descr"]), meta["shape"]
        assert not meta["fortran_order"]
        for i in range(0, rows, chunk):
            n = min(chunk, rows - i)
            yield np.frombuffer(f.read(n * cols * dtype.itemsize), dtype).reshape(n, cols)


def tracks(cache, out, lat_col, lon_col):
    hits = np.zeros(W * ZOOM * H * ZOOM)
    total = 0
    for p in points(cache):
        x, y = albers(p[:, lat_col].astype(float), p[:, lon_col].astype(float))
        i, j = np.floor(x * ZOOM), np.floor(y * ZOOM)
        ok = (i >= 0) & (i < W * ZOOM) & (j >= 0) & (j < H * ZOOM)
        hits += np.bincount((j[ok] * W * ZOOM + i[ok]).astype(np.int64), minlength=len(hits))
        total += len(p)
    v = np.log1p(hits.reshape(H * ZOOM, W * ZOOM))
    v = np.clip(v / np.percentile(v[v > 0], 99.5), 0, 1)
    rgba = np.full((*v.shape, 4), 255, np.uint8)
    rgba[..., 3] = (v * 255).astype(np.uint8)
    Image.fromarray(rgba).save(out, quality=60, alpha_quality=60, method=6)
    print(out, out.stat().st_size, total, "positions")
    return total


def main():
    from common import CONUS, DATE

    from flyloc import adsb, geo
    name = sys.argv[1] if len(sys.argv) > 1 else "oyster_bay"
    work = Path(os.environ["WALK_DATA"]) / "us" / name
    cache = adsb.cache_path(DATE, CONUS)
    with np.load(cache, allow_pickle=False) as z:
        aircraft = len(z["icao"])
    seen = tracks(cache, SITE / "data" / "tracks.webp", 1, 2)
    with np.load(work / "pairs.npz") as p, np.load(work / "pairs_quiet.npz") as q:
        kept = set(zip(q["lat"].tolist(), q["lon"].tolist()))
        spots = list(zip(p["lat"].tolist(), p["lon"].tolist()))
    x, y = albers(np.array([s[0] for s in spots]), np.array([s[1] for s in spots]))
    pairs = [[round(float(a), 1), round(float(b), 1), int(s in kept)] for a, b, s in zip(x, y, spots)]
    run = json.loads((work / "holdout.json").read_text())
    key = json.loads((US / "recordings" / "oyster_bay" / "answer_key.json").read_text())      # public: colsto's video
    prim = [i for i, r in enumerate(run["candidates"]) if r["search"] == 0][:15]
    top = []
    for i in sorted({*prim, *run["finalists"]}):
        r = run["candidates"][i]
        i_x, i_y = albers(np.array([r["lat"]]), np.array([r["lon"]]))
        top.append({"x": round(float(i_x[0]), 1), "y": round(float(i_y[0]), 1), "lat": r["lat"], "lon": r["lon"],
                    "start": r["rec_start_utc"], "score": r["total"], "explains": r.get("explains", []),
                    "km": round(geo.dist_m(r["lat"], r["lon"], key["lat"], key["lon"]) / 1000, 2),
                    "final": i in run["finalists"]})
    data = {"date": DATE, "aircraft": aircraft, "positions": seen, "pairs": pairs, "verdict": run["verdict"],
            "top": top}
    out = SITE / "data" / "day.json"
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(out, out.stat().st_size, aircraft, "aircraft", len(pairs), "pairs", sum(p[2] for p in pairs),
          "after the quiet check;", run["verdict"])


if __name__ == "__main__":
    main()
