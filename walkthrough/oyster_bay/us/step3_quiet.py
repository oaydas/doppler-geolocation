"""Step 3: the quiet check. Outside the two measured fly-overs the recording hears no propeller
plane, so at the right spot no propeller plane (3 km) or helicopter (2.5 km) passed closer than
that while it was quiet. Jets are not counted: an airliner on approach roars but makes no
propeller tone (Oyster Bay itself is under the LaGuardia approach, with 22 jets inside 3.5 km).

Each pair fixes the recording clock (E1's plane is heard closest at E1's recording time), so
"while it was quiet" is a fixed UTC window per pair. Output: $WALK_DATA/us/<name>/pairs_checked.npz and pairs_quiet.npz.

Two modes (QUIET_MODE, see QUIET.md):
  v2     (default, the frozen baseline) quiet = between the two fly-overs, minus hold-outs and every
         detection box; any 4 s sample of a non-jet inside the radius then rejects the pair.
  heard  quiet = the whole recording minus the two fly-overs' spans; each aircraft inside the radius is
         asked whether its own Doppler curve is in the spectrogram (quiet_heard.py). Heard aircraft
         are excused, untestable ones do not count, and only an aircraft that should show and does
         not rejects the pair.
"""
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

import quiet_heard as qh
from common import (
    EVENT_EXEMPT_S,
    GEOID_N,
    GUARD,
    HEARD_INJECT_DB,
    HEARD_MIN_S,
    HEARD_SITE_OFFSETS,
    HEARD_STEADY_S,
    HEARD_TONE,
    HEARD_Z,
    KC_ONLY_OVERRIDES,
    QUIET_KEEP_V2,
    QUIET_MIN_ELEV_DEG,
    QUIET_MIN_UNHEARD,
    QUIET_MODE,
    QUIET_R,
    QUIET_WORKERS,
    REC_LEN,
    RUN,
    SPEC,
    UNKNOWN_JET_GS,
    WORK,
    C,
    Terrain,
    check_env,
    day_samples,
    ecef_day,
    events,
    frozen_overrides,
    load_cache,
    quiet_intervals,
)

from afg.audio import remove_steady
from flyloc import adsb, geo

import limit
from modes import not_in_k

BALL_MARGIN = 100.0        # m beyond the radius in the sample search: a pass can dip inside between two 4 s samples
G = {}                     # read-only state the worker processes inherit when they fork


def overrides_text():
    """The quiet-check settings overridden from the environment, as NAME=value text ("" when none). The K/C-only
    names (common.KC_ONLY_OVERRIDES) are left out: mode A never reads them, so its log and quiet.npz never name
    them (v3.2 PR-5f review)."""
    return ", ".join(f"{k}={os.environ[k]}" for k in frozen_overrides() if k not in KC_ONLY_OVERRIDES)


def main():
    not_in_k(RUN, "step3_quiet.py")                  # v3.2: mode K has no step 3
    check_env()                                    # an unreadable override stops here, never silently defaulted
    over = overrides_text()
    if over:                                       # never printed on a default run: the v2 log stays as it was
        print(f"settings overridden from the environment: {over}")
    if frozen_overrides() and os.environ.get("FROZEN") == "1":   # every override, the K/C-only ones too
        raise SystemExit("FROZEN=1: a frozen run takes no quiet-check setting from the environment; "
                         f"unset {' '.join(frozen_overrides())}")
    with np.load(WORK / "pairs.npz") as P:
        if not limit.fits("quiet", len(P["lat"])):     # v3.3: this search would take the run past its limit
            return
    if QUIET_MODE == "heard":
        main_heard()
    elif QUIET_MODE == "v2":
        main_v2()
    else:
        raise SystemExit(f"QUIET_MODE={QUIET_MODE!r}: use v2 or heard")


def main_v2():
    evs, _, _ = events()
    quiet = quiet_intervals(evs)
    print("quiet stretches (recording s):", [(round(a), round(b)) for a, b in quiet])
    P = dict(np.load(WORK / "pairs.npz"))
    n = len(P["lat"])
    t0 = time.time()
    elev, rec0, viol, first = v2_violations(P, evs, quiet, t0)
    keep = viol == 0
    print(f"quiet check: {keep.sum()} of {n} pairs pass ({time.time() - t0:.0f} s)")
    P.update(elev=elev, rec0=rec0, quiet_violations=viol, first_violator=np.array(first))
    np.savez(WORK / "pairs_checked.npz", **P)
    np.savez(WORK / "pairs_quiet.npz", **{k: v[keep] for k, v in P.items()})


def near(tree, spots, r, block=2000):
    """(i, the samples within r of spots[i]) for every spot, a block at a time: near a busy airport a spot has
    thousands, and the lists of all 100,000 spots of a loose pair of fly-overs came to more than 14 GB."""
    for i0 in range(0, len(spots), block):
        for i, idx in enumerate(tree.query_ball_point(spots[i0:i0 + block], r), i0):
            yield i, np.asarray(idx, dtype=np.int64)


def v2_violations(P, evs, quiet, t0, say=print):
    """The v2 rule for every pair: how many non-jet aircraft were inside the radius while `quiet` (recording s)
    says nothing was heard, and the closest one. Heard mode calls it too, so it never passes a pair v2 rejects."""
    n = len(P["lat"])
    z, cls = load_cache()
    S = day_samples(z, cls, tuple(QUIET_R))
    S.pop("trk", None)                         # not used here, and a day of it is a quarter of a GB
    low = S["h"] < 7000.0                      # higher than this is never within 3 km of the ground
    for k in ("t", "lat", "lon", "h", "gs", "fid"):
        S[k] = S[k][low]
    X = ecef_day(S.pop("lat"), S.pop("lon"), S.pop("h"))
    tree = cKDTree(X)
    rcls = cls[S["src"]]
    say(f"{len(S['src'])} non-jet pieces, {len(X)} samples below 7 km ({time.time() - t0:.0f} s)")
    ter = Terrain()
    ter.prefetch(P["lat"], P["lon"])
    elev = ter.sample(P["lat"], P["lon"])
    mic = geo.ecef(P["lat"], P["lon"], elev + GEOID_N + 2.0)       # sea level -> ellipsoid, plus microphone
    rec0 = P["t_a"] + P["d_a"] / C - evs[0]["t_rec"]               # UTC of recording t = 0, per pair
    thr = np.array([QUIET_R[c] for c in rcls])
    viol = np.zeros(n, int)
    first = [""] * n
    for i, idx in near(tree, mic, max(QUIET_R.values())):
        if idx.size == 0:
            continue
        src = S["src"][S["fid"][idx]]
        idx = idx[(src != P["row_a"][i]) & (src != P["row_b"][i])]     # the event planes themselves
        if idx.size == 0:
            continue
        r = np.linalg.norm(X[idx] - mic[i], axis=1)
        heard = S["t"][idx] + r / C - rec0[i]
        bad = (r <= thr[S["fid"][idx]]) & np.any([(heard >= a) & (heard <= b) for a, b in quiet], axis=0)
        if bad.any():
            j = idx[bad][np.argmin(r[bad])]
            viol[i] = np.unique(S["fid"][idx[bad]]).size
            row = S["src"][S["fid"][j]]
            first[i] = f"{z['reg'][row] or z['icao'][row]} {z['type'][row]} {rcls[S['fid'][j]]}"
    return elev, rec0, viol, first


# ---- heard mode ---------------------------------------------------------------------------------------

def heard_settings():
    """common.py's settings as quiet_heard.Settings."""
    rings = [tuple(float(x) for x in ring.split(":")) for ring in HEARD_SITE_OFFSETS.split(",")]
    return qh.Settings(z=HEARD_Z, inject_db=HEARD_INJECT_DB, min_s=HEARD_MIN_S, exempt_s=EVENT_EXEMPT_S,
                       tone=HEARD_TONE, min_elev_deg=QUIET_MIN_ELEV_DEG,
                       offsets=tuple(map(tuple, qh.ring_offsets(rings))))


def load_tracks():
    """Non-jet flights below 7 km as quiet_heard.Tracks, the KD-tree over their samples, and per-piece labels.
    Gliders, balloons, drones and ground vehicles are taken out first: they make no propeller tone."""
    z, cls = load_cache()
    table = adsb.type_table()
    silent = np.array([qh.makes_no_tone(t, c, table.get(str(t), "")) for t, c in zip(z["type"], z["cat"])])
    counted = np.isin(cls, tuple(QUIET_R))
    cls = np.where(silent, "silent", cls)
    unk = np.flatnonzero(cls == "unknown")
    gs = np.full(len(cls), np.nan)
    gs[unk] = qh.median_speeds(z["start"], z["length"], z["pts"], unk) * geo.KT       # knots -> m/s, whole day
    fast = qh.fast_unknown(cls, gs, UNKNOWN_JET_GS)
    cls = np.where(fast, "fast-unknown", cls)
    S = day_samples(z, cls, tuple(QUIET_R))
    low = S["h"] < 7000.0                      # higher than this is never within 3 km of the ground
    for k in ("t", "lat", "lon", "h", "gs", "trk", "fid"):
        S[k] = S[k][low]
    X = geo.ecef(S["lat"], S["lon"], S["h"])
    rcls = cls[S["src"]]
    label = np.array([f"{z['reg'][r] or z['icao'][r]} {z['type'][r]} {c}" for r, c in zip(S["src"], rcls)])
    tr = qh.Tracks(t=S["t"], X=X, gs=S["gs"], trk=S["trk"], h=S["h"], fid=S["fid"], src=S["src"],
                   radius=np.array([QUIET_R[c] for c in rcls]))
    print(f"{len(S['src'])} non-jet pieces, {len(X)} samples below 7 km; "
          f"{int((silent & counted).sum())} gliders, balloons, drones and vehicles left out; "
          f"{int(fast.sum())} of {unk.size} 'unknown' aircraft left out as jets (median ground speed over "
          f"{UNKNOWN_JET_GS:.0f} m/s)")
    return tr, cKDTree(X), label


def load_map(**kw):
    """The heard map of the recording's spectrogram: afg's whitened W in the view its detector and tracer use
    (steady tones over HEARD_STEADY_S removed), so engines, pumps and hum do not pose as flat Doppler curves."""
    with np.load(SPEC, allow_pickle=False) as z:
        W, t = z["W"], z["t"]
        steady_s = kw.pop("steady_s", HEARD_STEADY_S)
        if steady_s:
            W = remove_steady(W, float(t[1] - t[0]), steady_s)
        return qh.build_map(W, z["f"], t, z["gated"] if "gated" in z.files else None, steady_s, **kw)


def _check(i):
    """One pair in a worker: (index, check_spot's list)."""
    idx = G["tree"].query_ball_point(G["mic"][i], G["r_max"] + BALL_MARGIN)
    ev = G["evs"]
    exempt = {}
    for row, e in ((int(G["row_a"][i]), ev[0]), (int(G["row_b"][i]), ev[1])):
        exempt.setdefault(row, []).append((e["t_rec"], G["st"].exempt_s))
    return i, qh.check_spot(G["tr"], idx, G["mic"][i], G["axes"][i], G["rec0"][i], REC_LEN, G["hm"], G["quiet"],
                            G["null_ok"], G["st"], exempt, QUIET_MIN_UNHEARD)


def describe(c, label):
    """One aircraft of a pair's list as short text: who, how close, the verdict."""
    z = f" z{c['z']:.1f}" if np.isfinite(c["z"]) else ""
    k = len(c.get("passes", ()))
    return f"{label} {c['r'] / 1000:.1f}km {c['verdict'] or 'not tested'}{z}" + (f" ({k} passes)" if k > 1 else "")


def rejections(keep, n_unheard, v2_viol, first, v2_first):
    """Heard mode's quiet_violations and first_violator, read like v2's: quiet_violations > 0 exactly when the pair
    is rejected (slides.py and step 4 read it that way). It is the number of unheard airframes, or the v2 rule's
    count where that rule alone rejects the pair (QUIET_KEEP_V2), and first_violator then names v2's closest
    aircraft. n_unheard and v2_violations keep each rule's own count."""
    viol = np.where(keep, 0, np.maximum(np.maximum(n_unheard, v2_viol), 1))
    return viol, [f or ("" if k else g) for f, g, k in zip(first, v2_first, keep)]


def main_heard():
    evs, _, _ = events()
    st = heard_settings()
    quiet = quiet_intervals(evs)
    print("quiet stretches (recording s):", [(round(a), round(b)) for a, b in quiet])
    P = dict(np.load(WORK / "pairs.npz"))
    n = len(P["lat"])
    t0 = time.time()
    v2_viol, v2_first = np.zeros(n, int), [""] * n
    if QUIET_KEEP_V2:                                              # first, and freed before the tracks load
        q2 = quiet_intervals(evs, mode="v2")
        _, _, v2_viol, v2_first = v2_violations(P, evs, q2, t0, say=lambda *a: None)
        print(f"v2 rule first (quiet {[(round(a), round(b)) for a, b in q2]}): it rejects "
              f"{int((v2_viol > 0).sum())} of {n} pairs; heard mode keeps every one of those rejections")
    tr, tree, label = load_tracks()
    print(f"flights ready ({time.time() - t0:.0f} s)")
    ter = Terrain()
    ter.prefetch(P["lat"], P["lon"])
    elev = ter.sample(P["lat"], P["lon"])
    mic = geo.ecef(P["lat"], P["lon"], elev + GEOID_N + 2.0)       # sea level -> ellipsoid, plus microphone
    rec0 = P["t_a"] + P["d_a"] / C - evs[0]["t_rec"]               # UTC of recording t = 0, per pair
    hm = load_map()
    tc = hm.t0 + hm.dt * np.arange(len(hm.ok))
    null_ok = ~qh.inside(tc, qh.event_spans(evs, GUARD)) & (tc >= 0) & (tc <= REC_LEN)
    print(f"heard map {hm.raw.shape[0]} s x {hm.raw.shape[1]} pitches from {SPEC.name}; {len(st.offsets)} site "
          f"offsets, {QUIET_WORKERS} workers ({time.time() - t0:.0f} s)")
    G.update(tr=tr, tree=tree, hm=hm, st=st, quiet=quiet, null_ok=null_ok, mic=mic, rec0=rec0, evs=evs,
             axes=[qh.enu_axes(a, b) for a, b in zip(P["lat"], P["lon"])], row_a=P["row_a"], row_b=P["row_b"],
             r_max=max(QUIET_R.values()))
    order = np.argsort(P["lat"] * 1000 + P["lon"])                 # neighbours together: they share tree pages
    if QUIET_WORKERS > 1 and "fork" in mp.get_all_start_methods():     # Windows has no fork: one process there
        with mp.get_context("fork").Pool(QUIET_WORKERS) as pool:
            res = dict(pool.imap_unordered(_check, order, chunksize=16))
    else:
        res = dict(map(_check, order))
    counts = {k: np.zeros(n, int) for k in ("n_near", "n_heard", "n_masked", "n_skipped", "n_unheard", "n_passes")}
    first, detail = [""] * n, [""] * n
    why = Counter()
    for i, lst in res.items():
        nv, _ = qh.pair_verdict([c["verdict"] for c in lst])
        tried = [p for c in lst for p in c.get("passes", [c]) if p["verdict"]]
        why.update((p["verdict"], p["why"]) for p in tried if p["why"])
        counts["n_near"][i] = len(lst)
        counts["n_passes"][i] = len(tried)
        for v in (qh.HEARD, qh.MASKED, qh.SKIPPED, qh.UNHEARD):
            counts[f"n_{v}"][i] = nv[v]
        first[i] = next((label[c["piece"]] for c in lst if c["verdict"] == qh.UNHEARD), "")
        detail[i] = "; ".join(describe(c, label[c["piece"]]) for c in lst)[:400]
    keep_heard = counts["n_unheard"] < QUIET_MIN_UNHEARD
    keep = keep_heard & (v2_viol == 0)
    tested = counts["n_heard"] + counts["n_masked"] + counts["n_skipped"] + counts["n_unheard"]
    print(f"heard check: {n} pairs in, {int((counts['n_near'] > 0).sum())} with an aircraft in range in quiet time, "
          f"{int(tested.sum())} aircraft tested over {int(counts['n_passes'].sum())} passes (every pass of each)")
    print(f"  heard {int(counts['n_heard'].sum())}, masked {int(counts['n_masked'].sum())}, "
          f"skipped {int(counts['n_skipped'].sum())}, unheard {int(counts['n_unheard'].sum())} "
          f"(z >= {st.z:g}, test tone {st.inject_db:g} dB on {st.tone}, steady tones over {HEARD_STEADY_S:g} s "
          f"removed, reject at {QUIET_MIN_UNHEARD} unheard)")
    for (v, reason), k in why.most_common():
        print(f"  {v} {k} passes: {reason}")
    if QUIET_KEEP_V2:
        print(f"  heard test alone would pass {int(keep_heard.sum())}; the v2 rule removes "
              f"{int((keep_heard & (v2_viol > 0)).sum())} more")
    print(f"quiet check: {keep.sum()} of {n} pairs pass ({time.time() - t0:.0f} s)")
    viol, first = rejections(keep, counts["n_unheard"], v2_viol, first, v2_first)
    P.update(elev=elev, rec0=rec0, quiet_violations=viol, first_violator=np.array(first),
             quiet_detail=np.array(detail), quiet_mode=np.full(n, "heard"), v2_violations=v2_viol,
             quiet_overrides=np.full(n, overrides_text()), **counts)
    np.savez(WORK / "pairs_checked.npz", **P)
    np.savez(WORK / "pairs_quiet.npz", **{k: v[keep] for k, v in P.items()})


if __name__ == "__main__":
    main()
