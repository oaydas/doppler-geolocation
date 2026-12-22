"""WGS84 geometry: geodetic <-> ECEF, local east/north offsets, and the search grid."""
from __future__ import annotations

import numpy as np

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)
FT = 0.3048
KT = 0.514444


def ecef(lat, lon, h):
    """Geodetic degrees + ellipsoidal height (m) -> ECEF metres, shape (..., 3)."""
    lat = np.radians(np.asarray(lat, float))
    lon = np.radians(np.asarray(lon, float))
    h = np.asarray(h, float)
    s, c = np.sin(lat), np.cos(lat)
    n = A / np.sqrt(1 - E2 * s * s)
    x = (n + h) * c * np.cos(lon)
    y = (n + h) * c * np.sin(lon)
    z = (n * (1 - E2) + h) * s
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def enu_basis(lat, lon):
    """Unit east, north, up vectors in ECEF at each point, each shape (..., 3)."""
    lat = np.radians(np.asarray(lat, float))
    lon = np.radians(np.asarray(lon, float))
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    z = np.zeros_like(sl * so)
    east = np.stack(np.broadcast_arrays(-so, co, z), axis=-1)
    north = np.stack(np.broadcast_arrays(-sl * co, -sl * so, cl), axis=-1)
    up = np.stack(np.broadcast_arrays(cl * co, cl * so, sl), axis=-1)
    return east, north, up


def radii(lat):
    """Meridional (M) and prime-vertical (N) radii of curvature, metres."""
    s = np.sin(np.radians(np.asarray(lat, float)))
    w = 1 - E2 * s * s
    return A * (1 - E2) / w ** 1.5, A / np.sqrt(w)


def offset(lat, lon, de, dn):
    """Move (lat, lon) by de metres east and dn metres north (fine for <~20 km)."""
    m, n = radii(lat)
    lat2 = np.asarray(lat, float) + np.degrees(np.asarray(dn, float) / m)
    lon2 = np.asarray(lon, float) + np.degrees(np.asarray(de, float) / (n * np.cos(np.radians(lat))))
    return lat2, lon2


def dist_m(lat1, lon1, lat2, lon2):
    """Approximate ground distance in metres (local flat-earth, fine under ~50 km)."""
    m, n = radii((np.asarray(lat1) + np.asarray(lat2)) / 2)
    dn = np.radians(np.asarray(lat2) - np.asarray(lat1)) * m
    de = np.radians(np.asarray(lon2) - np.asarray(lon1)) * n * np.cos(np.radians(lat1))
    return np.hypot(de, dn)


class Grid:
    """Regular lat/lon grid with roughly `step` metre cells over a bounding box."""

    def __init__(self, bbox, step):
        self.lat_min, self.lon_min, self.lat_max, self.lon_max = map(float, bbox)
        self.step = float(step)
        latc = (self.lat_min + self.lat_max) / 2
        m, n = radii(latc)
        self.dlat = np.degrees(step / m)
        self.dlon = np.degrees(step / (n * np.cos(np.radians(latc))))
        self.ny = int(np.ceil((self.lat_max - self.lat_min) / self.dlat))
        self.nx = int(np.ceil((self.lon_max - self.lon_min) / self.dlon))

    @property
    def size(self):
        return self.nx * self.ny

    def cell_of(self, lat, lon):
        """Cell index for each point, -1 outside the box."""
        iy = np.floor((np.asarray(lat) - self.lat_min) / self.dlat).astype(np.int64)
        ix = np.floor((np.asarray(lon) - self.lon_min) / self.dlon).astype(np.int64)
        ok = (iy >= 0) & (iy < self.ny) & (ix >= 0) & (ix < self.nx)
        return np.where(ok, iy * self.nx + ix, -1)

    def center(self, cell):
        cell = np.asarray(cell, np.int64)
        iy, ix = np.divmod(cell, self.nx)
        return self.lat_min + (iy + 0.5) * self.dlat, self.lon_min + (ix + 0.5) * self.dlon
