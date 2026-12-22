"""Export flight tracks and geolocation results as map layers for QGIS and Google Earth Pro.

  python viz/export_layers.py --out OUT_DIR \
      [--traces TRACE_DIR] [--bbox LAT0,LON0,LAT1,LON1] [--classes prop,rotor,unknown] [--step 30] \
      [--result NAME=PATH ...] [--clip oyster_bay] [--show-truth] [--kml] [--watch SECONDS]

Inputs
  --traces   a folder of adsb.lol / readsb `trace_full_*.json` files (any depth, gzip or plain), e.g.
             the US-wide extract from scripts/fetch_data.py. Optional: without it only results are drawn.
  --result   a result file from one of the pipelines, auto-detected:
               audio-flyover-geolocation `score` output (result.json),
               flyloc `locate` output (YYYY-MM-DD_run*.json),
               dopplertrack ranked CSV (lat, lon, icao1, icao2, score),
               walkthrough ranked.json / checked*.json,
               or any CSV / JSON list with lat, lon (and optionally score, label).
  --clip     a key of audio/clips.json; adds the answer key as a layer that starts HIDDEN (grading only).

Outputs (in OUT_DIR)
  tracks.gpkg            all flight tracks as lines (QGIS), field `class` = prop / rotor / jet / unknown
  matched_tracks.geojson the aircraft each tool's best answer used, full resolution
  candidates.geojson     every ranked candidate, field `tool`, `rank`, `score`, `label`
  best.geojson           each tool's top answer
  truth.geojson          answer key (only with --clip)
  google_earth.kml       3D, time-stamped tracks near the answers + candidates (Google Earth Pro)
  google_earth_live.kml  open THIS in Google Earth for a live view (re-reads google_earth.kml)
  layers.json            manifest read by viz/qgis_load.py

--watch N keeps running and rewrites the candidate layers and the KML whenever a result file
changes, so QGIS (auto-refresh) and Google Earth (network link) update while a search runs.
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flyover-locate"))
from geo_writers import GeoPackageLayer, Kml, write_geojson, write_network_link

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES_URL = "https://raw.githubusercontent.com/wiedehopf/tar1090-db/master/db/icao_aircraft_types2.js"
FT = 0.3048
CLASS_COLORS_KML = {"prop": "ffff00ff", "rotor": "ff0099ff", "jet": "ff999999", "unknown": "ff00ff66"}
TOOL_COLORS_KML = ["ff0000ff", "ffff8800", "ff00ffff", "ffff00ff", "ff00ff00", "ffffffff", "ff0088ff",
                   "ff8800ff", "ff88ff00", "ff0044aa"]


def data_root():
    return os.environ.get("FLYOVER_DATA") or os.path.join(os.path.expanduser("~"), "flyover-data")


# ---------------------------------------------------------------- aircraft classes

def type_table():
    path = os.path.join(data_root(), "icao_aircraft_types2.json")
    if not os.path.exists(path):
        os.makedirs(data_root(), exist_ok=True)
        from flyloc import net  # every download goes through aria2c
        raw = net.read(TYPES_URL)
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        with open(path, "wb") as f:
            f.write(raw)
    with open(path, encoding="utf-8") as f:
        return {k: v[1] for k, v in json.load(f).items()}


def classify(type_code, category, table):
    """Same rule as flyover-locate: ICAO Doc 8643 description, then emitter category."""
    desc = table.get(type_code or "", "")
    if len(desc) == 3:
        if desc[0] in "HG":
            return "rotor"
        return "jet" if desc[2] == "J" else "prop"
    if category == "A7":
        return "rotor"
    if category in ("A3", "A4", "A5", "A6"):
        return "jet"
    return "unknown"


# ---------------------------------------------------------------- tracks

def _read_trace(path):
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    except (EOFError, OSError, ValueError, zlib.error):
        return None


def _segments(d, step, bbox, max_gap=300.0):
    """Split a trace into airborne segments of (t, lon, lat, alt_m), thinned to `step` seconds."""
    t0 = float(d.get("timestamp") or 0.0)
    segs, cur, last_t, last_kept = [], [], None, None
    for p in d.get("trace") or []:
        t = t0 + float(p[0])
        lat, lon, alt_baro = p[1], p[2], p[3]
        geom = p[10] if len(p) > 10 else None
        airborne = lat is not None and lon is not None and alt_baro != "ground"
        inside = airborne and (bbox is None or (bbox[0] <= lat <= bbox[2] and bbox[1] <= lon <= bbox[3]))
        if not inside or (last_t is not None and t - last_t > max_gap):
            if len(cur) >= 2:
                segs.append(cur)
            cur, last_kept = [], None
            if not inside:
                last_t = None
                continue
        alt_ft = geom if isinstance(geom, (int, float)) else (alt_baro if isinstance(alt_baro, (int, float)) else 0)
        if last_kept is None or t - last_kept >= step:
            gs = p[4] if len(p) > 4 and isinstance(p[4], (int, float)) else None
            cur.append((t, lon, lat, alt_ft * FT, gs * 0.514444 if gs is not None else None))   # gs in m/s
            last_kept = t
        last_t = t
    if len(cur) >= 2:
        segs.append(cur)
    return segs


def _category(d):
    for p in d.get("trace") or []:
        if len(p) > 8 and isinstance(p[8], dict) and p[8].get("category"):
            return p[8]["category"]
    return ""


_TABLE = {}


def _init_worker(table):
    global _TABLE
    _TABLE = table


def _work(args):
    path, step, bbox, classes, highlight = args
    table = _TABLE
    d = _read_trace(path)
    if not d:
        return None
    icao = (d.get("icao") or "").lower()
    reg = (d.get("r") or "").upper()
    typ = d.get("t") or ""
    cls = classify(typ, _category(d), table)
    hl = icao in highlight or (reg and reg in highlight)
    if cls not in classes and not hl:
        return None
    meta = {"icao": icao, "reg": reg, "type": typ, "desc": d.get("desc") or "", "class": cls}
    return meta, _segments(d, step, bbox), (_segments(d, 1.0, None) if hl else None)


def load_tracks(trace_dir, step, bbox, classes, highlight, workers):
    files = glob.glob(os.path.join(trace_dir, "**", "trace_full_*.json"), recursive=True)
    table = type_table()
    jobs = [(f, step, bbox, classes, highlight) for f in files]
    flights, matched = [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(table,)) as ex:
        for i, r in enumerate(ex.map(_work, jobs, chunksize=64)):
            if r is None:
                continue
            meta, segs, full = r
            if meta["class"] in classes:
                flights.extend((meta, s) for s in segs)
            if full:
                matched.extend((meta, s) for s in full)
            if (i + 1) % 5000 == 0:
                print(f"  {i + 1}/{len(files)} traces read, {len(flights)} segments, {time.time() - t0:.0f}s",
                      flush=True)
    print(f"tracks: {len(files)} trace files -> {len(flights)} segments "
          f"({', '.join(sorted(classes))}), {len(matched)} matched-aircraft segments, {time.time() - t0:.0f}s")
    return flights, matched


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None


def write_tracks_gpkg(path, flights, membership=None, events=None):
    """One line per airborne segment. Extra fields make the narrowing-down filterable in QGIS:
      gs_med_mps   median ground speed of the segment (m/s)
      ev_fit       which measured fly-overs' speed range that speed falls in (e.g. "A,B")
      cand_tools / n_cand_tools   tools that put this aircraft in a candidate pair (top N)
      best_tools   tools whose best answer used this aircraft"""
    membership = membership or {}
    events = events or []
    lay = GeoPackageLayer(path, "tracks", "LINESTRING",
                          [("icao", "TEXT"), ("reg", "TEXT"), ("type", "TEXT"), ("desc", "TEXT"),
                           ("class", "TEXT"), ("t_start", "TEXT"), ("t_end", "TEXT"),
                           ("max_alt_m", "REAL"), ("gs_med_mps", "REAL"), ("ev_fit", "TEXT"),
                           ("cand_tools", "TEXT"), ("n_cand_tools", "INTEGER"), ("best_tools", "TEXT")],
                          "Flight tracks (adsb.lol), thinned")
    for meta, s in flights:
        gs = _median(p[4] if len(p) > 4 else None for p in s)
        fit = ",".join(e["name"] for e in events if gs is not None and e["v"][0] <= gs <= e["v"][1])
        by_icao = membership.get(meta["icao"]) or {}         # tools name aircraft by ICAO hex ...
        by_reg = membership.get(meta["reg"]) or {}           # ... or by registration
        cand = sorted(set(by_icao.get("cand", ())) | set(by_reg.get("cand", ())))
        best = sorted(set(by_icao.get("best", ())) | set(by_reg.get("best", ())))
        lay.add([(p[1], p[2]) for p in s],
                (meta["icao"], meta["reg"], meta["type"], meta["desc"], meta["class"],
                 _iso(s[0][0]), _iso(s[-1][0]), max(p[3] for p in s),
                 round(gs, 1) if gs is not None else None, fit, ",".join(cand), len(cand), ",".join(best)))
    return lay.close()


def membership_from_results(results, top_n):
    """{aircraft id: {"cand": {tools}, "best": {tools}}}; ids are lower-case ICAO hex or upper-case registration."""
    def norm(x):
        return x.lower() if len(x) == 6 and all(c in "0123456789abcdefABCDEF" for c in x) else x.upper()
    mem = {}
    for tool, (_, cands) in results.items():
        for i, c in enumerate(cands[:top_n]):
            for ac in c["aircraft"]:
                m = mem.setdefault(norm(ac), {"cand": set(), "best": set()})
                m["cand"].add(tool)
                if i == 0:
                    m["best"].add(tool)
    return mem


# ---------------------------------------------------------------- results

def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _icao_from(s):
    """'aba17b/?/N849CA#6029' -> 'aba17b';  'N22NY PC12' -> 'N22NY'."""
    if not s:
        return None
    s = str(s)
    return s.split("/")[0].lower() if "/" in s else s.split()[0].upper()


def read_result(path):
    """Return (kind, candidates) with candidates = [{lat, lon, score, rank, label, aircraft:[...]}]."""
    cands = []
    if path.lower().endswith(".csv"):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for i, r in enumerate(rows):
            lat, lon = _num(r.get("lat")), _num(r.get("lon"))
            if lat is None or lon is None:
                continue
            ac = [r[k].lower() for k in ("icao1", "icao2", "icao_1", "icao_2") if r.get(k)]
            cands.append({"lat": lat, "lon": lon, "score": _num(r.get("score")),
                          "rank": int(_num(r.get("rank")) or i + 1),
                          "label": " + ".join(ac) or r.get("label", ""), "aircraft": ac})
        return "csv", cands
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict) and "best" in d and "lat" in (d.get("best") or {}):      # audio-flyover-geolocation
        items = [d["best"]] + [t for t in (d.get("top") or []) if isinstance(t, dict) and "lat" in t]
        seen = set()
        for t in items:
            key = (round(t["lat"], 5), round(t["lon"], 5))
            if key in seen:
                continue
            seen.add(key)
            ac = [a for a in (_icao_from(t.get("flight1")), _icao_from(t.get("flight2"))) if a]
            cands.append({"lat": t["lat"], "lon": t["lon"], "score": _num(t.get("total")),
                          "rank": len(cands) + 1, "aircraft": ac,
                          "label": " + ".join(str(t.get(k, "")).split("#")[0] for k in ("flight1", "flight2")),
                          "verdict": d.get("verdict") if not cands else None})
        return "audio-flyover-geolocation", cands
    if isinstance(d, dict) and "results" in d:                                          # flyover-locate
        for i, r in enumerate(d["results"]):
            ac = [a for a in (_icao_from(r.get("label_a")), _icao_from(r.get("label_b"))) if a]
            cands.append({"lat": r["lat"], "lon": r["lon"], "score": _num(r.get("score")), "rank": i + 1,
                          "aircraft": ac, "label": f'{r.get("label_a", "")} + {r.get("label_b", "")}'})
        return "flyover-locate", cands
    rows = d if isinstance(d, list) else d.get("candidates") or d.get("ranked") or []
    if rows and isinstance(rows[0], dict) and "rms_hz" in rows[0]:                       # walkthrough
        rows = sorted(rows, key=lambda r: r["rms_hz"])
        for i, r in enumerate(rows):
            if r.get("passes") is False:
                continue
            ac = [r[k].lower() for k in ("icao_1", "icao_2") if r.get(k)]
            cands.append({"lat": r["lat"], "lon": r["lon"], "score": -r["rms_hz"], "rank": i + 1,
                          "aircraft": ac, "label": f'{r.get("plane_1", "")} + {r.get("plane_2", "")}'})
        return "walkthrough", cands
    for i, r in enumerate(rows):                                                         # generic
        if isinstance(r, dict) and "lat" in r and "lon" in r:
            cands.append({"lat": r["lat"], "lon": r["lon"], "score": _num(r.get("score")), "rank": i + 1,
                          "aircraft": [], "label": str(r.get("label", ""))})
    return "generic", cands


# ---------------------------------------------------------------- geometry helpers

def _iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(t)))


def dist_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371000.0 * math.asin(math.sqrt(a))


def closest_point(seg, lat, lon):
    return min(seg, key=lambda p: dist_m(lat, lon, p[2], p[1]))


# ---------------------------------------------------------------- outputs

def write_result_layers(out, results, truth, show_truth, top_n):
    cand_feats, best_feats = [], []
    for name, (kind, cands) in results.items():
        for c in cands[:top_n]:
            cand_feats.append(("POINT", [(c["lon"], c["lat"])],
                               {"tool": name, "kind": kind, "rank": c["rank"], "score": c["score"],
                                "label": c["label"]}))
        if cands:
            b = cands[0]
            props = {"tool": name, "kind": kind, "score": b["score"], "label": b["label"]}
            if b.get("verdict"):
                props["verdict"] = str(b["verdict"])[:200]
            if truth:
                # the graded error is written (and labelled) only with --show-truth; null otherwise
                props["error_m"] = (round(dist_m(b["lat"], b["lon"], truth["lat"], truth["lon"]))
                                    if show_truth else None)
            best_feats.append(("POINT", [(b["lon"], b["lat"])], props))
    write_geojson(os.path.join(out, "candidates.geojson"), cand_feats)
    write_geojson(os.path.join(out, "best.geojson"), best_feats)
    if truth:
        write_geojson(os.path.join(out, "truth.geojson"),
                      [("POINT", [(truth["lon"], truth["lat"])],
                        {"name": "answer key (grading only)", "rec_start_utc": truth.get("rec_start_utc", "")})])
    return len(cand_feats), len(best_feats)


def write_kml(out, name, results, flights, matched, truth, show_truth, radius_km, top_n):
    k = Kml(name)
    for cls, col in CLASS_COLORS_KML.items():
        k.style(f"cls_{cls}", col, width=1.5)
    k.style("matched", "ff00ffff", width=3.0)
    k.style("sight", "ff00ccff", width=1.5)
    k.style("truth", "ff00ff00", icon_scale=1.4, icon="http://maps.google.com/mapfiles/kml/paddle/grn-stars.png")
    for i, _tool in enumerate(results):
        k.style(f"tool{i}", TOOL_COLORS_KML[i % len(TOOL_COLORS_KML)], icon_scale=1.2,
                icon="http://maps.google.com/mapfiles/kml/shapes/target.png")
        k.style(f"tool{i}c", TOOL_COLORS_KML[i % len(TOOL_COLORS_KML)], icon_scale=0.6)

    best_pts = []
    fb = k.folder("Best answer per tool")
    fc = k.folder(f"Candidates (top {top_n} per tool)", visible=False)
    for i, (tool, (_kind, cands)) in enumerate(results.items()):
        if not cands:
            continue
        b = cands[0]
        best_pts.append((b["lat"], b["lon"]))
        err = f", {dist_m(b['lat'], b['lon'], truth['lat'], truth['lon']):.0f} m from answer key" \
            if truth and show_truth else ""
        Kml.point(fb, f"{tool}: #1", b["lon"], b["lat"], f"tool{i}", f"{b['label']}  score {b['score']}{err}")
        for c in cands[1:top_n]:
            Kml.point(fc, f"{tool} #{c['rank']}", c["lon"], c["lat"], f"tool{i}c", f"{c['label']}  score {c['score']}")

    # Aircraft used by the best answers: 3D time-stamped tracks + sight lines at closest approach.
    fm = k.folder("Matched aircraft (3D, time slider)")
    fs = k.folder("Sight lines at closest approach")
    for meta, seg in matched:
        lab = f'{meta["reg"] or meta["icao"]} {meta["type"]}'
        Kml.track(fm, lab, [p[0] for p in seg[::5]], [(p[1], p[2], p[3]) for p in seg[::5]], "matched",
                  f'{meta["desc"]} ({meta["class"]})')
        for lat, lon in best_pts:
            p = closest_point(seg, lat, lon)
            if dist_m(lat, lon, p[2], p[1]) < radius_km * 1000:
                Kml.line(fs, f"{lab} closest at {_iso(p[0])}", [(lon, lat, 0), (p[1], p[2], p[3])], "sight",
                         absolute=True)

    # Other flights near the answers, so you can see what else was in the air.
    fn = k.folder(f"Other flights within {radius_km:g} km of an answer", visible=False)
    centres = best_pts + ([(truth["lat"], truth["lon"])] if truth and show_truth else [])
    n_near = 0
    for meta, seg in flights:
        if n_near >= 3000:
            break
        if any(dist_m(lat, lon, p[2], p[1]) < radius_km * 1000 for lat, lon in centres for p in seg[::4]):
            Kml.track(fn, f'{meta["reg"] or meta["icao"]} {meta["type"]}', [p[0] for p in seg],
                      [(p[1], p[2], p[3]) for p in seg], f'cls_{meta["class"]}', meta["desc"])
            n_near += 1
    if best_pts:      # open the file looking at the answers (their centre, ~60 km up, tilted)
        k.look_at(sum(p[1] for p in best_pts) / len(best_pts), sum(p[0] for p in best_pts) / len(best_pts))
    if truth:
        ft = k.folder("Answer key (grading only)", visible=show_truth)
        Kml.point(ft, "answer key", truth["lon"], truth["lat"], "truth", truth.get("rec_start_utc", ""))
    k.write(os.path.join(out, "google_earth.kml"))
    return n_near


def write_web(out, flights, matched, funnel_path, step):
    """Browser viewer data: one set of binary arrays per aircraft class (positions lon/lat/alt and
    timestamps as float32, path start indices as uint32), a metadata JSON, the funnel, and the page."""
    import shutil
    from array import array
    web = os.path.join(out, "web")
    os.makedirs(web, exist_ok=True)
    all_t = [s[0][0] for _, s in flights] or [time.time()]
    day0 = math.floor(min(all_t) / 86400) * 86400
    meta = {"day0": day0, "day0_iso": _iso(day0), "step_s": step, "classes": {}}
    by_cls = {}
    for m, s in flights:
        by_cls.setdefault(m["class"], []).append((m, s))
    by_cls["matched"] = matched
    for cls, items in by_cls.items():
        pos, ts, idx, info = array("f"), array("f"), array("I", [0]), []
        for m, s in items:
            last = None
            for p in s:
                if cls != "matched" and last is not None and p[0] - last < step:
                    continue
                pos.extend((p[1], p[2], p[3]))
                ts.append(p[0] - day0)
                last = p[0]
            if len(idx) and len(ts) - idx[-1] < 2:          # need 2+ points for a path
                del pos[idx[-1] * 3:]
                del ts[idx[-1]:]
                continue
            idx.append(len(ts))
            info.append([m["icao"], m["reg"], m["type"]])
        for name, arr in (("pos", pos), ("t", ts), ("idx", idx)):
            with open(os.path.join(web, f"{cls}.{name}.bin"), "wb") as f:
                arr.tofile(f)
        meta["classes"][cls] = {"paths": len(info), "points": len(ts), "info": info}
        print(f"  web {cls}: {len(info)} paths, {len(ts)} points")
    with open(os.path.join(web, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    if funnel_path and os.path.exists(funnel_path):
        shutil.copyfile(funnel_path, os.path.join(web, "funnel.json"))
    shutil.copyfile(os.path.join(REPO, "viz", "web", "index.html"), os.path.join(out, "index.html"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--traces")
    ap.add_argument("--bbox", help="LAT0,LON0,LAT1,LON1 (default: everything in --traces)")
    ap.add_argument("--classes", default="prop,rotor,unknown", help="comma list, or 'all'")
    ap.add_argument("--step", type=float, default=30.0, help="seconds between kept track points")
    ap.add_argument("--result", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--top", type=int, default=50, help="candidates kept per tool")
    ap.add_argument("--events", help="fly-over measurements from the audio, flyloc events.json format "
                                     '({"a": {"v": [vmin, vmax], ...}, "b": ...}); adds the ev_fit field')
    ap.add_argument("--clip", help="key in audio/clips.json; adds its answer key (hidden layer)")
    ap.add_argument("--show-truth", action="store_true", help="make the answer key visible")
    ap.add_argument("--kml", action="store_true", help="also write Google Earth files")
    ap.add_argument("--kml-radius", type=float, default=15.0, help="km around answers for KML flights")
    ap.add_argument("--watch", type=float, default=0, help="re-export results every N s when they change")
    ap.add_argument("--web", action="store_true",
                    help="also write the browser viewer (index.html + web/); use --classes all to show jets too")
    ap.add_argument("--web-step", type=float, default=60.0, help="seconds between points in the web tracks")
    ap.add_argument("--gpkg-classes", default="all",
                    help="classes written to tracks.gpkg for QGIS ('all' for every class)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    classes = {"prop", "rotor", "jet", "unknown"} if a.classes == "all" else set(a.classes.split(","))
    bbox = tuple(float(x) for x in a.bbox.split(",")) if a.bbox else None
    truth = None
    if a.clip:
        with open(os.path.join(REPO, "audio", "clips.json"), encoding="utf-8") as f:
            truth = json.load(f)[a.clip]["truth"]
    sources = dict(r.split("=", 1) for r in a.result)

    def load_results():
        return {n: read_result(p) for n, p in sources.items() if os.path.exists(p)}

    results = load_results()
    for n, (kind, c) in results.items():
        print(f"result {n}: {kind}, {len(c)} candidates")
    highlight = set()
    for _, cands in results.values():
        if cands:
            highlight.update(x.lower() if len(x) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in x) else x.upper()
                             for x in cands[0]["aircraft"])

    flights, matched = [], []
    manifest = {"out": os.path.abspath(a.out), "layers": []}
    if a.traces:
        flights, matched = load_tracks(a.traces, a.step, bbox, classes, highlight, a.workers)
        gpkg_classes = {"prop", "rotor", "jet", "unknown"} if a.gpkg_classes == "all" \
            else set(a.gpkg_classes.split(","))
        events = []
        if a.events:
            with open(a.events, encoding="utf-8") as f:
                ev = json.load(f)
            events = [{"name": k.upper(), "v": v["v"]} for k, v in ev.items() if isinstance(v, dict) and "v" in v]
        n = write_tracks_gpkg(os.path.join(a.out, "tracks.gpkg"),
                              [(m, s) for m, s in flights if m["class"] in gpkg_classes],
                              membership_from_results(results, a.top), events)
        print(f"wrote tracks.gpkg ({n} lines)")
        manifest["layers"].append({"file": "tracks.gpkg", "layer": "tracks", "role": "tracks"})
    write_geojson(os.path.join(a.out, "matched_tracks.geojson"),
                  [("LINESTRING", [(p[1], p[2]) for p in s],
                    {"icao": m["icao"], "reg": m["reg"], "type": m["type"], "class": m["class"],
                     "t_start": _iso(s[0][0]), "t_end": _iso(s[-1][0])}) for m, s in matched])
    nc, nb = write_result_layers(a.out, results, truth, a.show_truth, a.top)
    print(f"wrote candidates.geojson ({nc}), best.geojson ({nb}), matched_tracks.geojson ({len(matched)})")
    manifest["layers"] += [{"file": "matched_tracks.geojson", "role": "matched"},
                           {"file": "candidates.geojson", "role": "candidates", "live": True},
                           {"file": "best.geojson", "role": "best", "live": True}]
    if truth:
        manifest["layers"].append({"file": "truth.geojson", "role": "truth", "visible": a.show_truth})
    if a.kml:
        near = write_kml(a.out, "Flyover geolocation", results, flights, matched, truth, a.show_truth,
                         a.kml_radius, a.top)
        firsts = [c[0] for _, c in results.values() if c]
        center = ((sum(c["lon"] for c in firsts) / len(firsts), sum(c["lat"] for c in firsts) / len(firsts))
                  if firsts else None)
        write_network_link(os.path.join(a.out, "google_earth_live.kml"), "google_earth.kml",
                           max(2, int(a.watch or 5)), center)
        print(f"wrote google_earth.kml ({near} nearby flights) and google_earth_live.kml")
    if a.web:
        funnel = os.path.join(REPO, "evaluations", f"funnels_{a.clip}.json") if a.clip else None
        write_web(a.out, flights, matched, funnel, a.web_step)
        print(f"wrote index.html + web/ (serve the folder: python -m http.server -d {a.out})")
    manifest["refresh_s"] = a.watch or 5
    with open(os.path.join(a.out, "layers.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)

    if a.watch:
        print(f"watching {len(sources)} result file(s) every {a.watch:g} s (Ctrl+C to stop)")
        stamp = {p: os.path.getmtime(p) if os.path.exists(p) else 0 for p in sources.values()}
        while True:
            time.sleep(a.watch)
            now = {p: os.path.getmtime(p) if os.path.exists(p) else 0 for p in sources.values()}
            if now == stamp:
                continue
            stamp = now
            try:
                results = load_results()
            except (ValueError, OSError) as e:          # a file caught mid-write: try next tick
                print(f"  skipped a partial result: {e}")
                continue
            nc, nb = write_result_layers(a.out, results, truth, a.show_truth, a.top)
            if a.kml:
                write_kml(a.out, "Flyover geolocation", results, flights, matched, truth, a.show_truth,
                          a.kml_radius, a.top)
            print(f"  {time.strftime('%H:%M:%S')} updated: {nc} candidates, {nb} best", flush=True)


if __name__ == "__main__":
    main()
