"""Small, dependency-free writers for the map layers: GeoPackage (QGIS), GeoJSON (QGIS, live
layers) and KML (Google Earth Pro). Coordinates are WGS84 lon/lat; altitudes are metres.

GeoPackage support is the minimal subset QGIS needs: one feature table per file layer, an R-tree
spatial index, EPSG:4326. Written with the standard-library sqlite3 module.
"""
from __future__ import annotations

import json
import os
import sqlite3
import struct
import tempfile
import time
from datetime import datetime, timezone
from xml.sax.saxutils import escape

# ---------------------------------------------------------------- GeoPackage

_WGS84_WKT = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
              'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]')
_GEOM_CODES = {"POINT": 1, "LINESTRING": 2}


def _gpkg_blob(kind, coords):
    """GeoPackage geometry blob: 'GP' header + envelope + little-endian WKB."""
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    header = b"GP" + bytes([0, 0b011]) + struct.pack("<i", 4326)       # v0, LE, xy-envelope
    header += struct.pack("<4d", min(xs), max(xs), min(ys), max(ys))
    if kind == "POINT":
        wkb = struct.pack("<BIdd", 1, 1, coords[0][0], coords[0][1])
    else:
        wkb = struct.pack("<BII", 1, 2, len(coords)) + b"".join(struct.pack("<dd", x, y) for x, y in coords)
    return header + wkb, (min(xs), max(xs), min(ys), max(ys))


class GeoPackageLayer:
    """Write one feature layer. fields: list of (name, sqlite type), e.g. ("icao", "TEXT")."""

    def __init__(self, path, layer, kind, fields, description=""):
        if kind not in _GEOM_CODES:
            raise ValueError(kind)
        self.path, self.layer, self.kind, self.fields = path, layer, kind, fields
        tmp_dir = os.path.dirname(os.path.abspath(path))
        fd, self.tmp = tempfile.mkstemp(suffix=".gpkg", dir=tmp_dir)
        os.close(fd)
        os.remove(self.tmp)
        self.db = sqlite3.connect(self.tmp)
        self.db.execute("PRAGMA application_id = 1196444487")   # 'GPKG'
        self.db.execute("PRAGMA user_version = 10300")
        self.db.executescript("""
            CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY,
              organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
              definition TEXT NOT NULL, description TEXT);
            CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
              identifier TEXT UNIQUE, description TEXT DEFAULT '', last_change DATETIME NOT NULL,
              min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER);
            CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL,
              geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL,
              m TINYINT NOT NULL, CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name));
            CREATE TABLE gpkg_extensions (table_name TEXT, column_name TEXT, extension_name TEXT NOT NULL,
              definition TEXT NOT NULL, scope TEXT NOT NULL);
        """)
        self.db.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)", [
            ("Undefined cartesian SRS", -1, "NONE", -1, "undefined", None),
            ("Undefined geographic SRS", 0, "NONE", 0, "undefined", None),
            ("WGS 84 geodetic", 4326, "EPSG", 4326, _WGS84_WKT, None)])
        cols = ", ".join(f'"{n}" {t}' for n, t in fields)
        self.db.execute(f'CREATE TABLE "{layer}" (fid INTEGER PRIMARY KEY AUTOINCREMENT, '
                        f'geom {kind}{", " + cols if cols else ""})')
        self.db.execute(f'CREATE VIRTUAL TABLE "rtree_{layer}_geom" USING rtree(id, minx, maxx, miny, maxy)')
        self.db.execute("INSERT INTO gpkg_extensions VALUES (?,?,?,?,?)",
                        (layer, "geom", "gpkg_rtree_index",
                         "http://www.geopackage.org/spec120/#extension_rtree", "write-only"))
        self.description = description
        self.bounds = [180.0, 90.0, -180.0, -90.0]
        self.n = 0
        self._insert = (f'INSERT INTO "{layer}" (geom{"".join(", " + chr(34) + n + chr(34) for n, _ in fields)}) '
                        f'VALUES (?{", ?" * len(fields)})')

    def add(self, coords, values):
        """coords: [(lon, lat), ...] (one pair for a point). values: tuple matching fields."""
        if (self.kind == "LINESTRING" and len(coords) < 2) or not coords:
            return
        blob, (x0, x1, y0, y1) = _gpkg_blob(self.kind, coords)
        cur = self.db.execute(self._insert, (blob, *values))
        self.db.execute(f'INSERT INTO "rtree_{self.layer}_geom" VALUES (?,?,?,?,?)', (cur.lastrowid, x0, x1, y0, y1))
        b = self.bounds
        b[0], b[1], b[2], b[3] = min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)
        self.n += 1

    def close(self):
        b = self.bounds if self.n else [None] * 4
        self.db.execute("INSERT INTO gpkg_contents VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (self.layer, "features", self.layer, self.description,
                         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                         b[0], b[1], b[2], b[3], 4326))
        self.db.execute("INSERT INTO gpkg_geometry_columns VALUES (?,?,?,?,?,?)",
                        (self.layer, "geom", self.kind, 4326, 0, 0))
        self.db.commit()
        self.db.close()
        try:
            replace_with_retry(self.tmp, self.path)
        except PermissionError:
            os.remove(self.tmp)
            raise SystemExit(f"{self.path} is open in another program (QGIS?). Close it there, "
                             f"or export to a different --out folder.") from None
        return self.n


# ---------------------------------------------------------------- GeoJSON

def replace_with_retry(src, dst, tries=20):
    """os.replace, retried: on Windows the target can be briefly locked by QGIS reading it."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(0.25 * (i + 1))
    os.replace(src, dst)


def write_geojson(path, features):
    """features: list of (kind, coords, properties). Written atomically (safe for live refresh)."""
    out = []
    for kind, coords, props in features:
        if kind == "POINT":
            geom = {"type": "Point", "coordinates": list(coords[0])}
        else:
            if len(coords) < 2:
                continue
            geom = {"type": "LineString", "coordinates": [list(c) for c in coords]}
        out.append({"type": "Feature", "geometry": geom, "properties": props})
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": out}, f)
    replace_with_retry(tmp, path)
    return len(out)


# ---------------------------------------------------------------- KML (Google Earth Pro)

def _iso(t):
    return datetime.fromtimestamp(float(t), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Kml:
    """Build a KML document of folders, placemarks and time-stamped tracks (gx:Track), so
    Google Earth's time slider can animate the aircraft."""

    def __init__(self, name):
        self.name = name
        self.styles = []
        self.folders = []          # (name, visible, [xml...])
        self.camera = None

    def look_at(self, lon, lat, range_m=60000.0, tilt=45.0):
        """Where Google Earth flies when the file opens."""
        self.camera = _look_at(lon, lat, range_m, tilt)

    def style(self, sid, color_abgr, width=2.0, icon_scale=1.0,
              icon="http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png"):
        self.styles.append(
            f'<Style id="{sid}"><LineStyle><color>{color_abgr}</color><width>{width}</width></LineStyle>'
            f'<PolyStyle><color>40{color_abgr[2:]}</color></PolyStyle>'
            f'<IconStyle><color>{color_abgr}</color><scale>{icon_scale}</scale><Icon><href>{icon}</href></Icon>'
            f'</IconStyle><LabelStyle><scale>0.8</scale></LabelStyle></Style>')

    def folder(self, name, visible=True):
        items = []
        self.folders.append((name, visible, items))
        return items

    @staticmethod
    def point(items, name, lon, lat, style, description="", alt=0.0):
        items.append(f'<Placemark><name>{escape(name)}</name><description>{escape(description)}</description>'
                     f'<styleUrl>#{style}</styleUrl><Point><coordinates>{lon:.6f},{lat:.6f},{alt:.1f}'
                     f'</coordinates></Point></Placemark>')

    @staticmethod
    def line(items, name, coords, style, description="", absolute=False):
        """coords: [(lon, lat, alt_m)]"""
        mode = "absolute" if absolute else "clampToGround"
        c = " ".join(f"{x:.6f},{y:.6f},{z:.0f}" for x, y, z in coords)
        items.append(f'<Placemark><name>{escape(name)}</name><description>{escape(description)}</description>'
                     f'<styleUrl>#{style}</styleUrl><LineString><extrude>0</extrude><tessellate>1</tessellate>'
                     f'<altitudeMode>{mode}</altitudeMode><coordinates>{c}</coordinates></LineString></Placemark>')

    @staticmethod
    def track(items, name, times, coords, style, description=""):
        """Time-stamped 3D track: times [unix s], coords [(lon, lat, alt_m)]."""
        whens = "".join(f"<when>{_iso(t)}</when>" for t in times)
        gx = "".join(f"<gx:coord>{x:.6f} {y:.6f} {z:.0f}</gx:coord>" for x, y, z in coords)
        items.append(f'<Placemark><name>{escape(name)}</name><description>{escape(description)}</description>'
                     f'<styleUrl>#{style}</styleUrl><gx:Track><altitudeMode>absolute</altitudeMode>'
                     f'{whens}{gx}</gx:Track></Placemark>')

    def write(self, path):
        parts = ['<?xml version="1.0" encoding="UTF-8"?>',
                 '<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:gx="http://www.google.com/kml/ext/2.2">',
                 f"<Document><name>{escape(self.name)}</name>", self.camera or "", *self.styles]
        for name, visible, items in self.folders:
            parts.append(f"<Folder><name>{escape(name)}</name><visibility>{int(visible)}</visibility>"
                         f"<open>0</open>")
            if not visible:      # children need visibility 0 too, or Google Earth shows them
                items = [i.replace("<Placemark>", "<Placemark><visibility>0</visibility>", 1) for i in items]
            parts.extend(items)
            parts.append("</Folder>")
        parts.append("</Document></kml>")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(parts))
        replace_with_retry(tmp, path)


def _look_at(lon, lat, range_m=60000.0, tilt=45.0):
    return (f"<LookAt><longitude>{lon:.6f}</longitude><latitude>{lat:.6f}</latitude><altitude>0</altitude>"
            f"<heading>0</heading><tilt>{tilt:.0f}</tilt><range>{range_m:.0f}</range>"
            f"<altitudeMode>relativeToGround</altitudeMode></LookAt>")


def write_network_link(path, target_name, seconds, center=None, range_m=60000.0):
    """A KML that Google Earth re-reads every `seconds` - open this one for a live view.
    center=(lon, lat) is where Google Earth flies when the file is opened."""
    cam = _look_at(center[0], center[1], range_m) if center else ""
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2">'
           f'<NetworkLink><name>Live: {escape(target_name)}</name><open>1</open>{cam}'
           f'<Link><href>{escape(target_name)}</href><refreshMode>onInterval</refreshMode>'
           f'<refreshInterval>{seconds}</refreshInterval></Link></NetworkLink></kml>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
