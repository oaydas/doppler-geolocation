"""Terrain heights from the public AWS Terrain Tiles 'skadi' set (SRTM-class 1 arc-second .hgt tiles).

Heights are metres above the EGM96 geoid; add the local geoid undulation to get WGS84 ellipsoidal height.
"""
from __future__ import annotations

import gzip
import math

import numpy as np

from flyloc import data_root, net

URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{ns}/{name}.hgt.gz"


def tile_name(lat_floor, lon_floor):
    ns = f"{'N' if lat_floor >= 0 else 'S'}{abs(lat_floor):02d}"
    ew = f"{'E' if lon_floor >= 0 else 'W'}{abs(lon_floor):03d}"
    return ns, ns + ew


def _tile(lat_floor, lon_floor):
    ns, name = tile_name(lat_floor, lon_floor)
    path = data_root() / "dem" / f"{name}.hgt.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  terrain tile {name}: downloading")
        net.download(URL.format(ns=ns, name=name), path, connections=1)
    raw = gzip.decompress(path.read_bytes())
    n = int(math.isqrt(len(raw) // 2))
    a = np.frombuffer(raw, ">i2").reshape(n, n).astype(np.float32)
    a[a < -1000] = 0.0      # voids (rare in this merged set) -> sea level
    return a


class DEM:
    """Bilinear terrain lookup over a bounding box. flat=<metres> skips downloads (tests, open water)."""

    def __init__(self, bbox, flat=None):
        self.flat = flat
        self.tiles = {}
        if flat is None:
            lat_min, lon_min, lat_max, lon_max = bbox
            for la in range(math.floor(lat_min), math.floor(lat_max) + 1):
                for lo in range(math.floor(lon_min), math.floor(lon_max) + 1):
                    self.tiles[(la, lo)] = _tile(la, lo)

    def __call__(self, lat, lon):
        lat = np.asarray(lat, float)
        lon = np.asarray(lon, float)
        if self.flat is not None:
            return np.full(np.broadcast(lat, lon).shape, float(self.flat))
        lat, lon = np.broadcast_arrays(lat, lon)
        out = np.zeros(lat.shape)
        la_f = np.floor(lat).astype(int)
        lo_f = np.floor(lon).astype(int)
        for (la, lo), a in self.tiles.items():
            m = (la_f == la) & (lo_f == lo)
            if not m.any():
                continue
            n = a.shape[0] - 1
            r = (la + 1 - lat[m]) * n          # row 0 = north edge
            c = (lon[m] - lo) * n
            r0 = np.clip(np.floor(r).astype(int), 0, n - 1)
            c0 = np.clip(np.floor(c).astype(int), 0, n - 1)
            dr, dc = r - r0, c - c0
            out[m] = ((1 - dr) * (1 - dc) * a[r0, c0] + (1 - dr) * dc * a[r0, c0 + 1]
                      + dr * (1 - dc) * a[r0 + 1, c0] + dr * dc * a[r0 + 1, c0 + 1])
        return out
