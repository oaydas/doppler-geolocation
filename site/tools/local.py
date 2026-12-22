"""Build the website's files that need no flight archive: site/data/local.json, hour.webp and us.json.

    python site/tools/local.py SPEC.npz ATLAS LANDS

SPEC.npz: `afg_cli.py spectrogram audio/oyster_bay.webm --out ob` (afg's default settings).
ATLAS: the folder of the npm package us-atlas 3.0.1 (US Census Bureau outlines, public domain).
LANDS: map.geo.json from the npm package @geo-maps/earth-lands-100m 0.6.0 (OpenStreetMap contributors, ODbL).
"""
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

SITE = Path(__file__).resolve().parents[1]
OB = SITE.parent / "walkthrough" / "oyster_bay"
LAT0, LON0 = 40.876466, -73.524951            # the answer colsto gives in the video: the map's origin
START = 1788898650.0                          # the recording's start, UTC
BOX = (-32000.0, -25000.0, 32000.0, 21000.0)  # m east and north of the origin: the part of the map that is drawn
PLANES = [("a1dfeb", "E1.csv", "Pilatus PC-12", 2155.7), ("ace391", "E2.csv", "King Air 350", 3078.6)]
FMIN, FMAX = 60.0, 210.0


def east_north(lat, lon):
    return (lon - LON0) * 111320 * math.cos(math.radians(LAT0)), (lat - LAT0) * 110950


def track(hexid, heard):
    """[seconds into the recording, east, north, height] (m) of one aircraft around the time it was heard."""
    d = json.loads(gzip.decompress((OB / "adsb" / f"trace_full_{hexid}.json.gz").read_bytes()))
    out = []
    for p in d["trace"]:
        t = d["timestamp"] + p[0] - START
        alt = p[10] if len(p) > 10 and p[10] is not None else p[3]
        if abs(t - heard) < 260 and isinstance(alt, (int, float)):
            x, y = east_north(p[1], p[2])
            out.append([round(t, 1), round(x), round(y), round(alt * 0.3048 - 32)])     # above the sea: geoid -32 m
    return out


def curve(name):
    with open(OB / "us" / "recordings" / "oyster_bay" / name) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    return [[round(float(r["t"]), 1), round(float(r["f"]), 2)] for r in rows][::4]


def clip(line, box):
    """The runs of a line's points inside the box, each with one point outside at either end."""
    runs, cur = [], []
    inside = [box[0] <= x <= box[2] and box[1] <= y <= box[3] for x, y in line]
    for i, p in enumerate(line):
        if inside[i] or (i and inside[i - 1]) or (i + 1 < len(line) and inside[i + 1]):
            cur.append([round(p[0]), round(p[1])])
        elif cur:
            runs.append(cur)
            cur = []
    return runs + ([cur] if cur else [])


def shore(path):
    """The land inside the map, as rings in m from the origin."""
    pad = (BOX[0] - 500, BOX[1] - 500, BOX[2] + 500, BOX[3] + 500)
    rings = []
    world = json.loads(Path(path).read_text())
    shapes = world["geometries"] if "geometries" in world else [f["geometry"] for f in world.get("features", [world])]
    for g in shapes:
        for poly in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            q = np.array(poly[0])
            x, y = east_north(q[:, 1], q[:, 0])
            if x.max() < pad[0] or x.min() > pad[2] or y.max() < pad[1] or y.min() > pad[3]:
                continue
            ring = [(round(a), round(b)) for a, b in cut(list(zip(x.tolist(), y.tolist())), pad)]
            if len(ring) > 3:
                rings.append(ring)
    return rings


def cut(ring, box):
    """Sutherland-Hodgman: the ring clipped to the box."""
    for axis, limit, sign in ((0, box[0], 1), (0, box[2], -1), (1, box[1], 1), (1, box[3], -1)):
        out = []
        for a, b in zip(ring, ring[1:] + ring[:1]):
            ia, ib = sign * (a[axis] - limit) >= 0, sign * (b[axis] - limit) >= 0
            if ia:
                out.append(a)
            if ia != ib:
                u = (limit - a[axis]) / (b[axis] - a[axis])
                out.append((a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])))
        ring = out
        if not ring:
            break
    return ring


def nation(path):
    """The lower 48 as two SVG paths in us-atlas' own Albers plane: the outline, and the lines between states."""
    topo = json.loads(Path(path).read_text())
    s, t = topo["transform"]["scale"], topo["transform"]["translate"]
    used = {}
    for g in topo["objects"]["states"]["geometries"]:
        if g["properties"]["name"] in ("Alaska", "Hawaii") or int(g["id"]) > 56:
            continue
        for poly in g["arcs"] if g["type"] == "MultiPolygon" else [g["arcs"]]:
            for ring in poly:
                for i in ring:
                    used[i if i >= 0 else ~i] = used.get(i if i >= 0 else ~i, 0) + 1
    paths = {1: [], 2: []}
    for i, n in used.items():
        q = np.cumsum(np.array(topo["arcs"][i]), axis=0) * s + t
        keep = [q[0]]
        for p in q[1:-1]:
            if np.hypot(*(p - keep[-1])) > 0.9:
                keep.append(p)
        paths[n].append("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in [*keep, q[-1]]))
    return {"outline": "".join(paths[1]), "states": "".join(paths[2])}


def picture(spec, out):
    """The hour's spectrogram as one 8-bit image: brightness above the background, steady tones taken out."""
    with np.load(spec) as z:
        f, s = z["f"], z["W"]
    s = np.nan_to_num(s[(f >= FMIN) & (f <= FMAX)].astype(np.float32))
    s = s - np.maximum(median_filter(s, size=(1, 101)), 0)     # 20 s running median: a held tone goes, a sweep stays
    n = s.shape[1] // 9 * 9
    s = s[:, :n].reshape(len(s), -1, 9).mean(2)                    # 1.8 s a column
    s = s[: len(s) // 2 * 2].reshape(-1, 2, s.shape[1]).mean(1)[::-1]
    lo, hi = 1.0, np.percentile(s, 99.5)
    img = (np.clip((s - lo) / (hi - lo), 0, 1) ** 0.6 * 255).astype(np.uint8)
    rgba = np.full((*img.shape, 4), 255, np.uint8)
    rgba[..., 3] = img
    Image.fromarray(rgba).save(out, quality=70, alpha_quality=70, method=6)
    print(out, img.shape, out.stat().st_size)


def main():
    atlas = Path(sys.argv[2])
    planes = [{"name": n, "track": track(h, t), "heard": curve(c), "closest": t} for h, c, n, t in PLANES]
    data = {"origin": [LAT0, LON0], "box": BOX, "fmin": FMIN, "fmax": FMAX, "planes": planes,
            "land": shore(sys.argv[3])}
    p = SITE / "data" / "local.json"
    p.write_text(json.dumps(data, separators=(",", ":")))
    print(p, p.stat().st_size, [len(x["track"]) for x in planes], len(data["land"]))
    us = SITE / "data" / "us.json"
    us.write_text(json.dumps(nation(atlas / "states-albers-10m.json"), separators=(",", ":")))
    print(us, us.stat().st_size)
    picture(sys.argv[1], SITE / "data" / "hour.webp")


if __name__ == "__main__":
    main()
