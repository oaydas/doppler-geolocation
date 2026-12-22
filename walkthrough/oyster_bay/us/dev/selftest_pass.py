"""v3.2 PR-5f: the pass test's check without the key. pass_test.py claims that, at a wrong spot or a wrong clock, a
tested pass's q_rank is a p-value (P(q_rank <= x) <= x) and "found" happens with chance at most PT_ALPHA. This runs
pass_test.test_spot at random wrong hypotheses on a real recording and reports how often that holds. Truth-free and
report-only: it needs no answer key, writes nothing into the run folders and prints no site and no absolute time.

The recording is the pipeline's: RECORDING and WALK_DATA (or FLYOVER_DATA) as for run.sh, its spectrogram (common.SPEC,
the .local.spec.npz beside it when there is one: pass_test.build_map), the ADS-B day's heard-mode tracks
(step3_quiet.load_tracks: non-jet airframes below 7 km), the picker's kept fly-overs' traces from config.json (events
and hold-outs with a fit file: the test-tone level, pass_test.tone_level) and the config's search fly-overs as the
own stretches (as at a finalist of the first search; choice: a wrong hypothesis is masked as a real finalist is).

Each draw is one wrong hypothesis (draw_specs):
  - a spot: with --near LAT,LON (never printed), uniform in area on the ring 50-200 km from it (NEAR_KM: far enough
    that it shares no audible traffic with a spot there, HOLD_R is 10 km; choice); without it, uniform in the CONUS
    box (settings.CONUS; lat/lon uniform, sea included: a spot at sea simply has few passes; choice, "simpler");
    ground height 0 m (choice: a height error bends every curve a little and touches no rule of the test);
  - a clock: uniform over the ADS-B day, the recording's start anywhere in [00:00, 24:00 - rec_len) UTC of the
    config's date.
The clock slack is --slack (default the pass test's C slack, 6 s; K's would be its tau). Every pass test_spot tests
(its hold-outs: found / not found / unheard / masked) counts once. The report gives, for x in X_LEVELS, the share of
tested passes with q_rank <= x against x + 3 binomial sigmas sqrt(x (1 - x) / n), and the found rate against PT_ALPHA
and against the mean of the passes' exact q (pass_test.rank_test: what the hold-out model charges). The passes of one
draw share audio and are not independent, so the sigma is a guide, never a pass or fail. An excess says the
predicted placement of a wrong hypothesis is not just one more placement on this recording (e.g. a clock-locked
tone), and the pass test must not be trusted there before it is understood.

    RECORDING=... WALK_DATA=... python3 dev/selftest_pass.py [--n 50] [--seed 1] [--near LAT,LON] [--slack 6]
                                                              [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
US = HERE.parent
if str(US) not in sys.path:
    sys.path.insert(0, str(US))

import settings

X_LEVELS = (0.01, 0.02, 0.05, 0.1)       # the p-levels reported (task)
SIGMAS = 3.0                             # the bound's binomial sigmas (as v3.2's dev/selftest_shift.py, now removed)
NEAR_KM = (50.0, 200.0)                  # km, the ring of wrong spots round --near (choice, see the docstring)
N_DRAWS = 50                             # wrong hypotheses per run (choice: about a minute each on a 40 min clip)
SEED = 1                                 # the draw's seed (choice: any fixed number, so a report can be repeated)
DAY_S = 86400.0


def draw_specs(rng, n, day0, rec_len, near=None, evs=(), slack_s=None, conus=settings.CONUS, near_km=NEAR_KM):
    """n wrong hypotheses as pass_test specs {lat, lon, elev 0, rec0, slack_s, evs}: spots on the ring near_km round
    near (lat, lon), uniform in area, else uniform in the conus box (lat_min, lon_min, lat_max, lon_max); starts
    uniform in [day0, day0 + 86400 - rec_len)."""
    from afg.geo import offset_latlon
    out = []
    for _ in range(int(n)):
        if near is not None:
            r = 1000.0 * np.sqrt(rng.uniform(near_km[0] ** 2, near_km[1] ** 2))
            b = rng.uniform(0.0, 2.0 * np.pi)
            la, lo = offset_latlon(float(near[0]), float(near[1]), r * np.sin(b), r * np.cos(b))
        else:
            la, lo = rng.uniform(conus[0], conus[2]), rng.uniform(conus[1], conus[3])
        rec0 = float(day0 + rng.uniform(0.0, max(DAY_S - float(rec_len), 1.0)))
        out.append({"lat": float(la), "lon": float(lo), "elev": 0.0, "rec0": rec0, "slack_s": slack_s,
                    "evs": [dict(e) for e in evs]})
    return out


def run(pm, tr, tree, specs, kept, rec_len, st=None):
    """test_spot at every spec (one masked map per own-stretch set, one tone level): the tested passes' (q_rank,
    found, q) and how many draws had any."""
    import pass_test as pt
    st = st or pt.PassSettings()
    level = pt.tone_level(pm, kept, st.tone_slack_rows)
    fms, ranks, found, qs, with_pass = {}, [], [], [], 0
    for sp in specs:
        key = tuple((float(e["t_rec"]), float(e.get("half_span_s", 60.0))) for e in sp["evs"])
        if key not in fms:
            fms[key] = pt.finalist_map(pm, sp["evs"], rec_len)
        res = pt.test_spot(pm, tr, tree, sp, [], st, rec_len, fm=fms[key], level=level)
        with_pass += bool(res["holdouts"])
        for h in res["holdouts"]:
            ranks.append(float(h["p_rank"]))
            found.append(bool(h["conf"]))
            qs.append(float(h["q"]))
    return {"draws": len(specs), "draws_with_pass": with_pass, "p_rank": ranks, "found": found, "q": qs}


def bound(n, x, sigmas=SIGMAS):
    """x + sigmas binomial sigmas over n trials (inf without trials)."""
    return float(x + sigmas * np.sqrt(x * (1.0 - x) / n)) if n else float("inf")


def summarize(stats, levels=X_LEVELS, alpha=settings.PT_ALPHA):
    """Per level x: share of tested passes with q_rank <= x, its bound and whether it is above; the found rate
    against alpha and against the mean exact q."""
    r = np.asarray(stats["p_rank"], float)
    n = int(r.size)
    rows = [{"x": float(x), "share": float((r <= x).mean()) if n else None, "bound": bound(n, x),
             "above": bool(n and (r <= x).mean() > bound(n, x))} for x in levels]
    fr = float(np.mean(stats["found"])) if n else None
    mq = float(np.mean(stats["q"])) if n else None
    return {"draws": stats["draws"], "draws_with_pass": stats["draws_with_pass"], "passes": n, "levels": rows,
            "found_rate": fr, "found_bound": bound(n, alpha), "alpha": float(alpha), "mean_q": mq,
            "found_above": bool(n and fr > bound(n, alpha))}


def text(summary):
    """The report: counts, shares and bounds only (no site, no time)."""
    s = summary
    out = [f"pass test self-check: {s['draws']} wrong hypotheses (spot and clock), {s['draws_with_pass']} with a "
           f"tested pass, {s['passes']} tested pass(es)"]
    if not s["passes"]:
        out.append("  no pass was tested: nothing to report (try --near, or more draws)")
        return "\n".join(out)
    for row in s["levels"]:
        out.append(f"  q_rank <= {row['x']:<5g}: {row['share'] * 100:5.1f} % of passes (bound "
                   f"{row['bound'] * 100:5.1f} %, x + {SIGMAS:g} sigma)" + ("  ABOVE" if row["above"] else ""))
    out.append(f"  found (q_rank <= PT_ALPHA {s['alpha']:.4f}): {s['found_rate'] * 100:.2f} % (bound "
               f"{s['found_bound'] * 100:.2f} %; mean exact q {s['mean_q'] * 100:.2f} %)"
               + ("  ABOVE" if s["found_above"] else ""))
    out.append("  report only: the passes of one draw share audio, so the sigma is a guide, not a test")
    return "\n".join(out)


def kept_traces(cfg, rec):
    """The picker's kept fly-overs' traces (t recording s, f Hz) from config.json: its events and its hold-outs with
    a fit file."""
    from common import read_json, read_trace
    out = []
    for path in list(cfg.get("events", [])) + [h["fit"] for h in cfg.get("holdouts") or [] if h.get("fit")]:
        e = read_json(Path(rec) / path)
        tf = read_trace((Path(rec) / path).parent / e["trace_csv"])
        out.append((tf[:, 0], tf[:, 1]))
    return out


def load():
    """The recording as the pipeline sees it: (pass map, tracks, tree, kept traces, own stretches, day0, rec_len)."""
    import step3_quiet as s3

    import common
    import pass_test as pt
    tr, tree, _label = s3.load_tracks()
    pm = pt.build_map(common.SPEC)
    evs = [{"t_rec": float(e["t_rec"]), "half_span_s": float(e["half_span_s"])} for e in common.events()[0]]
    day0 = float(np.datetime64(common.DATE, "s").astype("int64"))
    return pm, tr, tree, kept_traces(common.CFG, common.REC), evs, day0, float(common.REC_LEN)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=N_DRAWS, help=f"wrong hypotheses (default {N_DRAWS})")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--near", help="LAT,LON: draw spots 50-200 km from here (never printed)")
    ap.add_argument("--slack", type=float, default=None, help="clock slack, s (default the pass test's C slack, 6 s)")
    ap.add_argument("--json", help="also write the summary as JSON here")
    a = ap.parse_args(argv)
    near = tuple(float(x) for x in a.near.split(",")) if a.near else None
    pm, tr, tree, kept, evs, day0, rec_len = load()
    specs = draw_specs(np.random.default_rng(a.seed), a.n, day0, rec_len, near, evs, a.slack)
    summary = summarize(run(pm, tr, tree, specs, kept, rec_len))
    print(text(summary))
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
