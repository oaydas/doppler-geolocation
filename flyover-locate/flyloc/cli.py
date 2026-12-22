"""Command line: python -m flyloc <command> ...

  fetch    DATE                        download one UTC day of ADS-B history (adsb.lol)
  extract  DATE --box LAT0,LON0,LAT1,LON1
                                        cache the day's tracks inside the box
  measure  AUDIO --start S --end E [--band FMIN,FMAX]
                                        fit Doppler fly-past curves in a time window of a recording
  locate   DATE --box ... --audio WAV --events EVENTS.json [--gap S] [--top N]
                                        search the box for observers consistent with the event pair

EVENTS.json:
  {"a": {"th": 2155.1, "f0": 113.4, "v": [115, 160], "d": [3500, 9000]},
   "b": {"th": 3072.6, "f0": 134.2, "v": [75, 110],  "d": [1000, 3500]}}
  th = recording time of closest approach, f0 = fundamental (Hz), v = speed range (m/s) and
  d = slant distance range (m) at closest approach.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from flyloc import adsb, audio, data_root, doppler, locate

SEARCH_MARGIN = 0.12   # degrees: search box is the extraction box shrunk by this (>= the 8 km radius)


def _box(s):
    b = tuple(float(x) for x in s.split(","))
    if len(b) != 4:
        raise argparse.ArgumentTypeError("box must be LAT0,LON0,LAT1,LON1")
    return b


def _band(s):
    lo, hi = (float(x) for x in s.split(","))
    return lo, hi


def cmd_fetch(a):
    adsb.fetch(a.date)


def cmd_extract(a):
    print(adsb.extract(a.date, a.box))


def cmd_measure(a):
    spec = audio.spectrogram(a.audio, a.start, a.end, a.band[0], a.band[1], win=1.0, hop=0.25)
    c = doppler.sound_speed()
    tt, ff, zz = doppler.track_ridge(spec, a.start, a.end, a.band[0], a.band[1],
                                     max_slope=a.max_slope, penalty=0.2)
    fit = doppler.fit_line(tt, ff, zz, c, zmin=a.zmin)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                      for k, v in fit.items() if k != "points"}, indent=2))


def _search_box(box):
    lat0, lon0, lat1, lon1 = box
    m = SEARCH_MARGIN
    return (lat0 + m, lon0 + m, lat1 - m, lon1 - m)


def cmd_locate(a):
    with open(a.events, encoding="utf-8") as fh:
        ev = json.load(fh)
    ea = locate.Event.from_dict("A", ev["a"])
    eb = locate.Event.from_dict("B", ev["b"])
    gap = a.gap if a.gap is not None else (eb.th - ea.th)
    log = print
    log(f"events: A th={ea.th:.2f}s f0={ea.f0:.1f}Hz v={ea.v} d={ea.d} | "
        f"B th={eb.th:.2f}s f0={eb.f0:.1f}Hz v={eb.v} d={eb.d} | gap {gap:.2f}s +- {a.gap_tol}s")

    cache = adsb.cache_path(a.date, a.box)
    if not cache.exists():
        raise SystemExit(f"no cached region for this box; run: python -m flyloc extract {a.date} --box ...")
    t0 = time.time()
    classes = tuple(a.classes.split(","))
    flights = adsb.load(cache, classes=classes)
    log(f"loaded {len(flights)} {'/'.join(classes)} flights ({time.time() - t0:.0f}s)")

    t_lo = min(ea.th, eb.th) - 150
    t_hi = max(ea.th, eb.th) + 150
    spec = audio.spectrogram(a.audio, t_lo, t_hi, 40, 700, win=1.0, hop=0.25)
    sbox = a.search or _search_box(a.box)
    t0 = None
    if a.t0:
        from datetime import datetime, timezone
        t0 = datetime.strptime(f"{a.date} {a.t0}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    anchors = {}
    for key, lab in (("only_a", a.flight_a), ("only_b", a.flight_b)):
        if lab:
            idx = [i for i, f in enumerate(flights) if lab.lower() in f.label.lower()]
            if not idx:
                raise SystemExit(f"no loaded flight matches {lab!r}")
            log(f"event {key[-1].upper()} anchored to {', '.join(sorted({flights[i].label for i in idx}))}")
            anchors[key] = idx
    results = locate.run(flights, spec, ea, eb, sbox, gap=gap, gap_tol=a.gap_tol,
                         radius=a.radius, audible=a.audible, coarse_step=a.step,
                         fine_step=a.fine_step, max_pairs=a.max_pairs, refine=a.refine,
                         t0=t0, t_tol=a.t_tol, log=log, **anchors)

    out = data_root() / "locate" / f"{a.date}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results[: a.top]:
        fa, fb = flights[r["flight_a"]], flights[r["flight_b"]]
        rows.append({**r, "label_a": fa.label, "label_b": fb.label})
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"date": a.date, "box": a.box, "classes": a.classes, "gap": gap, "events": ev, "results": rows},
                  fh, indent=2)
    print(f"\n{len(results)} scored pairs; top {len(rows)} (written to {out}):")
    for i, r in enumerate(rows, 1):
        print(f" {i:2d}. score={r['score']:6.3f} (A {r['score_a']:.2f} B {r['score_b']:.2f}) at "
              f"{r['lat']:.5f}, {r['lon']:.5f}  shift={r['shift_s']:+.1f}/{r['shift_b_s']:+.1f}s "
              f"kA={r['k_a']:.2f} kB={r['k_b']:.2f}  "
              f"A: {r['label_a']} @{_utc(r['heard_a'])}  B: {r['label_b']} @{_utc(r['heard_b'])}")


def _utc(t):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M:%SZ")


def cmd_plot(a):
    """Overlay the modeled curves of the top results of a locate run on the recording's spectrogram."""
    from flyloc.dem import DEM
    with open(a.results, encoding="utf-8") as fh:
        res = json.load(fh)
    ea = locate.Event.from_dict("A", res["events"]["a"])
    eb = locate.Event.from_dict("B", res["events"]["b"])
    flights = adsb.load(adsb.cache_path(res["date"], tuple(res["box"])), classes=tuple(res["classes"].split(",")))
    spec = audio.spectrogram(a.audio, min(ea.th, eb.th) - 150, max(ea.th, eb.th) + 150, 40, 700, win=1.0, hop=0.25)
    dem = DEM(tuple(res["box"]))
    out_dir = data_root() / "locate" / (a.results.rsplit(".", 1)[0].rsplit("\\", 1)[-1].rsplit("/", 1)[-1] + "_plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(res["results"][: a.n], 1):
        out = out_dir / f"{i:02d}_{r['label_a']}_{r['label_b']}.png".replace(" ", "_")
        locate.plot_result(spec, flights, r, ea, eb, dem, out)
        print(out)


def cmd_passes(a):
    """List every flight's closest approaches within --radius of a point, and pairs matching --gap."""
    from flyloc import geo, synth
    from flyloc.dem import DEM
    lat, lon = a.at
    flights = adsb.load(adsb.cache_path(a.date, a.box), classes=tuple(a.classes.split(",")))
    dem = DEM((lat - 0.02, lon - 0.02, lat + 0.02, lon + 0.02))
    obs = geo.ecef(lat, lon, dem(lat, lon) - 30.0)
    rows = synth.passes_at(flights, obs, radius=a.radius, min_speed=0.0)
    print(f"{len(rows)} passes within {a.radius:.0f} m of {lat:.5f},{lon:.5f}")
    for h, d, v, k in rows:
        fl = flights[k]
        print(f"  {_utc(h)} d={d:6.0f}m v={v:5.1f}m/s {fl.cls:7s} {fl.label}  (fid {k})")
    if a.gap is not None:
        print(f"\npairs {a.gap:.1f} +- {a.gap_tol:.1f} s apart:")
        for i, (ha, da, va, ka) in enumerate(rows):
            for hb, db, vb, kb in rows[i + 1:]:
                if abs((hb - ha) - a.gap) <= a.gap_tol:
                    print(f"  {_utc(ha)} {flights[ka].label} ({da:.0f}m, {va:.0f}m/s) -> "
                          f"{_utc(hb)} {flights[kb].label} ({db:.0f}m, {vb:.0f}m/s)  gap {hb - ha:.1f}s")


def cmd_selftest(a):
    from flyloc import synth
    from flyloc.dem import DEM
    cache = adsb.cache_path(a.date, a.box)
    flights = adsb.load(cache, classes=("prop", "unknown"))
    rng = np.random.default_rng(a.seed)
    lat0, lon0, lat1, lon1 = _search_box(a.box)
    lat = float(rng.uniform(lat0 + 0.15, lat1 - 0.15)) if a.at is None else a.at[0]
    lon = float(rng.uniform(lon0 + 0.15, lon1 - 0.15)) if a.at is None else a.at[1]
    sbox = (lat - a.half, lon - a.half / np.cos(np.radians(lat)), lat + a.half, lon + a.half / np.cos(np.radians(lat)))
    dem = DEM(sbox)
    results, _ = synth.selftest(flights, dem, sbox, lat, lon, seed=a.seed, refine=a.refine, audible=a.audible)
    print(f"\n{len(results)} scored pairs; top 10:")
    for i, r in enumerate(results[:10], 1):
        print(f" {i:2d}. score={r['score']:6.3f} {'TRUTH' if r['is_truth'] else '     '} "
              f"{r['dist_m']:7.0f} m from truth  A={flights[r['flight_a']].label} B={flights[r['flight_b']].label}")
    rank = next((i for i, r in enumerate(results, 1) if r["is_truth"]), None)
    if rank is None:
        raise SystemExit("FAIL: true pair not among scored results")
    err = results[rank - 1]["dist_m"]
    print(f"\ntrue pair ranked #{rank}, best point {err:.0f} m from truth")
    if rank != 1 or err > 250:
        raise SystemExit("FAIL")
    print("PASS")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m flyloc")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fetch", help="download one UTC day of ADS-B history")
    s.add_argument("date", help="YYYY-MM-DD")
    s.set_defaults(fn=cmd_fetch)

    s = sub.add_parser("extract", help="cache a day's tracks inside a box")
    s.add_argument("date")
    s.add_argument("--box", type=_box, required=True, help="LAT0,LON0,LAT1,LON1")
    s.set_defaults(fn=cmd_extract)

    s = sub.add_parser("measure", help="fit a fly-past curve in a window of a recording")
    s.add_argument("audio")
    s.add_argument("--start", type=float, required=True)
    s.add_argument("--end", type=float, required=True)
    s.add_argument("--band", type=_band, default=(40.0, 500.0), help="FMIN,FMAX Hz")
    s.add_argument("--max-slope", type=float, default=12.0)
    s.add_argument("--zmin", type=float, default=1.0)
    s.set_defaults(fn=cmd_measure)

    s = sub.add_parser("locate", help="search a box for observers matching an event pair")
    s.add_argument("date")
    s.add_argument("--box", type=_box, required=True, help="extraction box LAT0,LON0,LAT1,LON1")
    s.add_argument("--search", type=_box, default=None,
                   help="sub-box to search (default: the extraction box shrunk by the radius)")
    s.add_argument("--classes", default="prop,unknown", help="aircraft classes to use (prop,unknown,jet,rotor)")
    s.add_argument("--refine", type=int, default=300, help="pairs to refine on the fine grid")
    s.add_argument("--t0", default=None, help="UTC time HH:MM:SS of recording time 0 on DATE, if known")
    s.add_argument("--flight-a", default=None, help="anchor event A to flights whose label contains this")
    s.add_argument("--flight-b", default=None, help="anchor event B to flights whose label contains this")
    s.add_argument("--t-tol", type=float, default=20.0, help="seconds of slack on --t0")
    s.add_argument("--audio", required=True)
    s.add_argument("--events", required=True, help="JSON with keys a and b")
    s.add_argument("--gap", type=float, default=None, help="seconds between the events' closest approaches")
    s.add_argument("--gap-tol", type=float, default=15.0,
                   help="seconds: pairing tolerance on the gap (each event's placement is also swept +-6 s)")
    s.add_argument("--radius", type=float, default=8000.0, help="metres: max slant distance considered")
    s.add_argument("--audible", type=float, default=3000.0,
                   help="metres: a plane passing nearer than this between the events disqualifies the point")
    s.add_argument("--step", type=float, default=500.0, help="coarse grid, metres")
    s.add_argument("--fine-step", type=float, default=100.0, help="fine grid, metres")
    s.add_argument("--max-pairs", type=int, default=20000)
    s.add_argument("--top", type=int, default=20)
    s.set_defaults(fn=cmd_locate)

    s = sub.add_parser("plot", help="overlay modeled curves of a locate run's top results on the spectrogram")
    s.add_argument("results", help="JSON written by locate")
    s.add_argument("--audio", required=True)
    s.add_argument("-n", type=int, default=5)
    s.set_defaults(fn=cmd_plot)

    s = sub.add_parser("passes", help="list flight passes (and gap-matched pairs) at a point")
    s.add_argument("date")
    s.add_argument("--box", type=_box, required=True, help="extraction box (must be cached)")
    s.add_argument("--at", type=lambda v: tuple(float(x) for x in v.split(",")), required=True, help="LAT,LON")
    s.add_argument("--radius", type=float, default=10000.0)
    s.add_argument("--classes", default="prop,unknown,jet,rotor")
    s.add_argument("--gap", type=float, default=None)
    s.add_argument("--gap-tol", type=float, default=12.0)
    s.set_defaults(fn=cmd_passes)

    s = sub.add_parser("selftest", help="plant a known pair in synthetic audio and check the search finds it")
    s.add_argument("date")
    s.add_argument("--box", type=_box, required=True, help="extraction box (must be cached)")
    s.add_argument("--at", type=lambda v: tuple(float(x) for x in v.split(",")), default=None, help="LAT,LON of truth")
    s.add_argument("--half", type=float, default=0.12, help="half-size of the search box, degrees")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--refine", type=int, default=100)
    s.add_argument("--audible", type=float, default=3000.0)
    s.set_defaults(fn=cmd_selftest)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
