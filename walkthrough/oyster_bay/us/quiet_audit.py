"""Audit of the quiet check at one known spot: which aircraft were near, and was each one heard?

For a site and a recording start (from the command line, the recording's answer_key.json, or a
test-suite clip), list every non-jet aircraft that came within --range-km during the recording:
registration, type, class, closest slant range, elevation angle, the recording second it is heard
closest, and the heard test's verdict (heard / masked / skipped / unheard) with z and the best rest
pitch. This is how the heard test is graded against a known answer: at the true site, aircraft the
ear can follow should say "heard", and nothing inside the quiet radius should say "unheard".

    RECORDING=recordings/oyster_bay SPEC=... WALK_DATA=... python quiet_audit.py
    ... python quiet_audit.py --lat 40.8765 --lon -73.5250 --start 2026-09-08T20:17:30Z --range-km 6
    ... DEV_TRUTH=/outside/the/repo/truth.json python quiet_audit.py --suite-clip TS03   # a dev clip, TS01-TS06

--suite-clip is for the dev clips TS01-TS06 only (development data, the clips of dev/clips.json); every other
clip is sealed and refused. Its site and start come from DEV_TRUTH (or --truth), the dev harness's truth file, under
the harness's custody rule: refused if it resolves inside the repository or holds a clip outside the dev set
(dev/regress.py load_truth). Only that clip's site and start are used; its ground height comes from the terrain
tiles, as for --lat/--lon. The site is never printed. A session that made or used DEV_TRUTH never runs a blind test.

By default every pass is tested on the whole recording (the search fly-overs' own aircraft included:
they are the control and should say "heard") with the same settings as step 3. --quiet step3 leaves
the search fly-overs' spans out, as step 3 does; --offsets 0:1 tests the exact spot only.
Loads the day's flights: run it under  flock ~/flyover-data/heavy.lock  like the walkthrough steps.
"""
import argparse
import datetime as dt
import os
import sys

import numpy as np
from step3_quiet import BALL_MARGIN, heard_settings, load_map, load_tracks

import quiet_heard as qh
from common import (
    GEOID_N,
    GUARD,
    HERE,
    QUIET_R,
    REC_LEN,
    Terrain,
    check_env,
    events,
    quiet_intervals,
    truth,
    write_json,
)

from flyloc import geo

DEV_CLIPS = tuple(f"TS0{k}" for k in range(1, 7))   # the dev clips (dev/clips.json); every other clip is sealed


def epoch(s):
    """UTC seconds from an epoch number or an ISO time such as 2026-09-08T20:17:30Z."""
    try:
        return float(s)
    except ValueError:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def site_from_args(a):
    """(lat, lon, ground height above sea level or None, UTC of recording second 0, where it came from)."""
    if a.suite_clip:                                   # only this clip's entry is used; coordinates stay in memory
        return (*suite_site(a.suite_clip, a.truth or os.environ.get("DEV_TRUTH")), a.suite_clip)
    if a.lat is not None or a.lon is not None or a.start is not None:
        if a.lat is None or a.lon is None or a.start is None:
            raise SystemExit("--lat, --lon and --start go together: give all three")
        return a.lat, a.lon, None, epoch(a.start), "command line"
    key = truth()
    if key is None or "rec_start_utc" not in key:
        raise SystemExit("no site: give --lat --lon --start, --suite-clip, or a recording with an answer_key.json")
    return float(key["lat"]), float(key["lon"]), None, float(key["rec_start_utc"]), "answer_key.json"


def regress():
    """dev/regress.py, the dev harness: its custody rule (load_truth, refuse_inside) is the one used here."""
    if str(HERE / "dev") not in sys.path:
        sys.path.insert(0, str(HERE / "dev"))
    import regress as rg
    return rg


def suite_site(clip, path):
    """(lat, lon, None, UTC of recording second 0) of a dev clip from DEV_TRUTH, read under the harness's custody
    rule (dev/regress.py load_truth). The ground height is left to the terrain tiles."""
    if clip not in DEV_CLIPS:
        raise SystemExit(f"{clip}: only the dev clips {', '.join(DEV_CLIPS)} may be audited; every other clip is "
                         "sealed, and auditing it would unseal it")
    if not path:
        raise SystemExit("--suite-clip needs DEV_TRUTH (or --truth): the dev harness's truth file, outside the "
                         "repository")
    rg = regress()
    e = rg.load_truth(path, rg.load_clips()[0]).get(clip)
    if e is None:
        raise SystemExit(f"DEV_TRUTH has no entry for {clip}")
    return float(e["lat"]), float(e["lon"]), None, float(e["rec_start_utc"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--start", help="UTC of recording second 0 (epoch seconds or ISO)")
    ap.add_argument("--suite-clip", help="a dev clip, TS01-TS06; its site and start come from DEV_TRUTH (or --truth)")
    ap.add_argument("--truth", help="the dev harness's truth file (default: DEV_TRUTH), kept outside the repository")
    ap.add_argument("--range-km", type=float, default=10.0, help="list aircraft that came within this slant range")
    ap.add_argument("--quiet", choices=("all", "step3"), default="all",
                    help="all: test every pass over the whole recording; step3: leave out the search fly-overs' spans")
    ap.add_argument("--offsets", help="site offsets as radius_m:points rings, e.g. 0:1 for the exact spot only")
    ap.add_argument("--json", help="also write the table to this file")
    a = ap.parse_args()
    check_env()
    if a.suite_clip and a.json:                        # a dev clip's table names its aircraft: keep it out of git,
        a.json = str(regress().refuse_inside(a.json, "--json"))   # under the same rule as DEV_TRUTH and DEV_OUT
    lat, lon, ground, rec0, source = site_from_args(a)
    evs, _, _ = events()
    st = heard_settings()
    if a.offsets:
        rings = [tuple(float(x) for x in r.split(":")) for r in a.offsets.split(",")]
        st = qh.Settings(**{**st.__dict__, "offsets": tuple(map(tuple, qh.ring_offsets(rings)))})
    tr, tree, label = load_tracks()
    if ground is None:
        ground = float(Terrain().sample(np.array([lat]), np.array([lon]))[0])
    mic = geo.ecef(lat, lon, ground + GEOID_N + 2.0)              # as step 3: sea level -> ellipsoid, plus microphone
    hm = load_map()
    tc = hm.t0 + hm.dt * np.arange(len(hm.ok))
    spans = qh.event_spans(evs, GUARD)
    null_ok = ~qh.inside(tc, spans) & (tc >= 0) & (tc <= REC_LEN)
    quiet = quiet_intervals(evs, mode="heard") if a.quiet == "step3" else [(0.0, REC_LEN)]
    radius = a.range_km * 1000.0
    idx = tree.query_ball_point(mic, radius + BALL_MARGIN)
    lst = qh.check_spot(tr, idx, mic, qh.enu_axes(lat, lon), rec0, REC_LEN, hm, quiet, null_ok, st, None, None, radius)
    print(f"site from {source}; recording {REC_LEN:.0f} s; {len(lst)} non-jet aircraft within {a.range_km:g} km; "
          f"quiet time {'as step 3' if a.quiet == 'step3' else 'the whole recording'}; {len(st.offsets)} site offsets; "
          f"heard needs z >= {st.z:g}")
    print(f"search fly-over spans (s): {[(round(x), round(y)) for x, y in spans]}")
    print(f"{'aircraft':24s} {'range m':>8s} {'elev':>5s} {'heard s':>8s} {'in R':>5s}  {'verdict':8s} {'z':>6s} "
          f"{'f0 Hz':>6s} {'part':9s} note")
    rows = []
    for c in lst:
        cls = label[c["piece"]].rsplit(" ", 1)[-1]
        inside_r = c["r"] <= QUIET_R.get(cls, 0.0)
        z = f"{c['z']:6.1f}" if np.isfinite(c["z"]) else "     -"
        f0 = f"{c['f0']:6.1f}" if np.isfinite(c["f0"]) else "     -"
        note = c.get("why", "") + (f" (test tone found {c['injected']})" if c.get("injected") else "")
        print(f"{label[c['piece']]:24s} {c['r']:8.0f} {c['elev_deg']:5.0f} {c['heard']:8.1f} "
              f"{'yes' if inside_r else '':>5s}  {c['verdict']:8s} {z} {f0} {c.get('part', ''):9s} {note}")
        others = [p for p in c.get("passes", ()) if p["heard"] != c["heard"]]
        for p in others:                                  # the airframe's other passes, each tested on its own
            pz = f"{p['z']:6.1f}" if np.isfinite(p["z"]) else "     -"
            print(f"{'  another pass':24s} {p['r']:8.0f} {p['elev_deg']:5.0f} {p['heard']:8.1f} {'':>5s}  "
                  f"{p['verdict'] or 'not tested':8s} {pz} {'':6s} {p.get('part', ''):9s} {p.get('why', '')}")
        rows.append({"aircraft": str(label[c["piece"]]), "range_m": c["r"], "elev_deg": c["elev_deg"],
                     "heard_s": c["heard"], "inside_quiet_radius": bool(inside_r), "verdict": c["verdict"],
                     "z": c["z"], "f0": c["f0"], "part": c.get("part", ""), "note": note,
                     "usable_s": c.get("usable_s"), "n_null": c.get("n_null"),
                     "passes": [{"range_m": p["r"], "heard_s": p["heard"], "verdict": p["verdict"], "z": p["z"],
                                 "why": p.get("why", "")} for p in c.get("passes", ())]})
    n, _ = qh.pair_verdict([c["verdict"] for c in lst])
    bad = sum(r["verdict"] == qh.UNHEARD and r["inside_quiet_radius"] for r in rows)
    print(f"heard {n[qh.HEARD]}, masked {n[qh.MASKED]}, skipped {n[qh.SKIPPED]}, unheard {n[qh.UNHEARD]}; "
          f"unheard inside the quiet radius: {bad}")
    if a.json:
        write_json(a.json, rows, indent=1, default=float)


if __name__ == "__main__":
    main()
