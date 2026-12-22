"""PARKED (v3.3 PR-A, PARKED_MODE_K.md): mode K is documentation, not practice, until the user says otherwise; nothing
runs this file (modes.py never selects K, and run.sh has no K branch: parked/mode_k/run_k.sh.txt).

v3.2 mode K, seeds (PLAN_v3.2 §1.2 step 1, PR-5b): where each fly-over, heard at a known time, puts the microphone.

A known start (tau <= 15 s) removes the clock, so one fly-over is a search on its own: the picker's "needs two" stop
does not apply. Every usable fit (kt_fits.load_fits: the picker's kept fits and every other traced, falling
detection K admits) seeds its own search, and each searched clock window (the given start, and alternatives whose
tolerance selects K) is searched apart.

For one seed and one window (start, tau), in step 2's style (its prefilter, terrain and pick tests, reused):
  - the candidate ADS-B pieces: propeller/unknown samples whose ground speed is in the fit's v window, whose nominal
    slant gs^2 / k fits its d window, whose height above the ground is more than 30 m and below d_max, and that are
    heard (emission time + d / c) within the window's clock test, step 2's: start + t_rec +- (tau + t_tol +
    CLOCK_SLACK), any slant in the d window;
  - per piece, the sample heard nearest start + t_rec (at step 2's nominal slant gs^2 / k_mid), moved along its
    track to the time it would be heard exactly then: the plane's reference point t_c = start + t_rec - d_nom / c;
  - at closest approach the microphone is abeam the plane, so it lies in two patches, left and right of the track, at
    the horizontal offset r = sqrt(d^2 - h_agl^2) for every d the fit allows at the plane's own speed (step 2's strip
    windows: max(gs^2 / k_max, d_min) .. min(gs^2 / k_min, d_max), across at most R_MAX). A microphone at slant d is
    abeam the plane at start + t_rec - d / c, so each across row is centred on its own slant, gs (d_nom - d) / c
    along the track from t_c (PR-5b review: a row at d far from d_nom sat outside a patch centred on t_c), and spans
    +-gs (tau + t_tol) along it: the start's tolerance plus afg search_constraints' closest-approach window t_tol =
    max(3 sigma_t, 4 s), whose 4 s floor (PLAN_v3.2 PR-5: "keep afg's existing window floors") also holds the ~1 s
    of ADS-B timing of PLAN §1 at the committed fits' median sigma_t;
  - each patch is laid with spots at most NODE_STEP apart (step 4's grid step) along and across, edges included;
  - with a region in inputs.json, every spot is still kept and flagged in_region (counted): the region is applied at
    the verdict (PR-5c), so the best site outside it can be reported (PLAN §1) and a wrong region (an input to test,
    §1.4) removes nothing from the search.
This is analytic placement (afg's run_search corridors exceed its node limit at CONUS scale: PLAN_v3.2 §1.2).

Output (the K folder, WALK_DATA/us/NAME/K-<hash>/): seeds_k.json (fits, dropped rows, hold-out groups, counts per
seed and window, the falling boxes the picker never tried) and patches_k.npz (every spot: its seed, window, patch,
cache row, plane time at closest approach, lat/lon, slant, in_region). kt_score.py scores them. Mode K only
(common.RUN, an inputs.json with tol_s <= 15 s).
"""
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))   # v3.3 PR-A, parked: the walkthrough's modules (us/)

import time

import numpy as np
import step2_pairs

from common import (
    CFG,
    DATA,
    K_GROUP_GAP,
    NAME,
    NODE_STEP,
    PAIR_CLASSES,
    R_MAX,
    REC,
    REPO,
    RUN,
    WINDOWS,
    WORK,
    C,
    load_cache,
    resample,
    write_json,
)

from flyloc import geo

from kt_fits import group_holdouts, in_region, load_fits, measure_dir, read_measured, seed_reasons, untried_falling
from modes import describe, heard_in_windows

PICK_WORK = REPO / "work"                        # the picker's folder: NAME.candidates.json and each box's fit/trace


def searched_windows(run):
    """The run's searched windows (the order of common.WINDOWS), as dicts with their labels."""
    return [w for w in run["windows"] if w.get("searched", True)]


def nearest_heard(S, idx, th, t_heard):
    """Per piece among the samples idx (heard at th), the one heard nearest t_heard: (sample indices, t_heard - its
    heard time)."""
    if idx.size == 0:
        return idx, np.zeros(0)
    fid = S["fid"][idx]
    o = np.lexsort((np.abs(th - t_heard), fid))
    first = np.r_[True, fid[o][1:] != fid[o][:-1]]
    j = o[first]
    return idx[j], t_heard - th[j]


def seed_patches(S, hagl, idx, th, e, start, tau, region=None):
    """One seed's patches in one clock window. S: common.resample's samples; hagl: their heights above the ground
    (step2_pairs.heights_above_ground); idx, th: step2_pairs.pick's samples for the fit's constraints e (its t_tol:
    the along-track window) and when each would be heard; (start, tau): the window; region: inputs.json's, which only
    flags spots. Returns (patches, spots, counts): patches a dict of arrays per patch (piece, side +1 left / -1 right
    of the track, the plane's reference point: lat, lon, t_c, gs, trk, hagl; across r_lo, r_hi, r_nom; along half),
    spots a dict of arrays per spot (patch, lat, lon, t_cpa: the plane's time abeam that spot, d: its slant, along:
    from the reference point, across, in_region)."""
    t_heard = start + e["t_rec"]
    m = heard_in_windows(S["t"][idx], e, [(start, tau)])
    pieces = int(np.unique(S["fid"][idx[m]]).size)
    j, dt = nearest_heard(S, idx[m], th[m], t_heard)
    gs, trk, h = S["gs"][j], S["trk"][j], hagl[j]
    ue, un = np.sin(trk), np.cos(trk)
    lat_c, lon_c = geo.offset(S["lat"][j], S["lon"][j], gs * dt * ue, gs * dt * un)
    t_c = S["t"][j] + dt
    dlo = np.maximum(gs ** 2 / e["k_max"], e["d_min"])          # step 2's strip windows (abeam_spots' r_range)
    dhi = np.minimum(gs ** 2 / e["k_min"], e["d_max"])
    ok = (dhi >= dlo) & (dhi > h)
    rlo = np.sqrt(np.maximum(dlo ** 2 - h ** 2, 0.0))
    rhi = np.minimum(np.sqrt(np.maximum(dhi ** 2 - h ** 2, 0.0)), R_MAX)
    ok &= rhi >= rlo
    dnom = np.clip(gs ** 2 / (0.5 * (e["k_min"] + e["k_max"])), dlo, dhi)
    rnom = np.clip(np.sqrt(np.maximum(dnom ** 2 - h ** 2, 0.0)), rlo, rhi)
    half = gs * (tau + float(e["t_tol"]))
    P = {k: [] for k in ("fid", "side", "lat", "lon", "t_c", "gs", "trk", "hagl", "r_lo", "r_hi", "r_nom", "half")}
    Q = {k: [] for k in ("patch", "lat", "lon", "t_cpa", "d", "along", "across", "in_region")}
    n_out = 0
    for i in np.flatnonzero(ok):
        a = np.linspace(-half[i], half[i], int(np.ceil(2 * half[i] / NODE_STEP)) + 1)
        r = np.linspace(rlo[i], rhi[i], int(np.ceil((rhi[i] - rlo[i]) / NODE_STEP)) + 1)
        a_off, Rr = (x.ravel() for x in np.meshgrid(a, r))
        d = np.hypot(Rr, h[i])
        t_cpa = t_heard - d / C + a_off / gs[i]  # abeam the plane at start + t_rec - d / c, +-(tau + t_tol)
        A = gs[i] * (t_cpa - t_c[i])             # along the track from the reference point
        for side in (1.0, -1.0):                 # left of the track is (-cos trk, sin trk) east/north
            de = A * ue[i] - side * Rr * un[i]
            dn = A * un[i] + side * Rr * ue[i]
            la, lo = geo.offset(np.full(A.size, lat_c[i]), np.full(A.size, lon_c[i]), de, dn)
            inr = in_region(la, lo, region)
            n_out += int((~inr).sum())
            k = len(P["fid"])
            for key, val in (("fid", S["fid"][j[i]]), ("side", side), ("lat", lat_c[i]), ("lon", lon_c[i]),
                             ("t_c", t_c[i]), ("gs", gs[i]), ("trk", trk[i]), ("hagl", h[i]), ("r_lo", rlo[i]),
                             ("r_hi", rhi[i]), ("r_nom", rnom[i]), ("half", half[i])):
                P[key].append(val)
            Q["patch"].append(np.full(A.size, k))
            Q["lat"].append(la)
            Q["lon"].append(lo)
            Q["t_cpa"].append(t_cpa)
            Q["d"].append(d)
            Q["along"].append(A)
            Q["across"].append(side * Rr)
            Q["in_region"].append(inr)
    P = {k: np.asarray(v, np.int64 if k == "fid" else float) for k, v in P.items()}
    Q = {k: (np.concatenate(v) if v else np.zeros(0)).astype({"patch": np.int64, "in_region": bool}.get(k, float))
         for k, v in Q.items()}
    counts = {"pieces": pieces, "planes": int(ok.sum()), "patches": len(P["fid"]), "spots": len(Q["lat"]),
              "spots_outside_region": n_out}
    return P, Q, counts


def main():
    if RUN is None or RUN["mode"] != "K":
        raise SystemExit("kt_seed.py is mode K's (v3.2.1: the fallback when the picker stops): set INPUTS to an "
                         "inputs.json with tol_s <= 15 s, and INPUTS_MODE=K when the recording has a config.json")
    wins = searched_windows(RUN)
    region = RUN["inputs"].get("region")
    base = "config.json" if (REC / "config.json").exists() else "k_base.json"
    mdir = measure_dir(DATA, NAME, RUN["tag"])     # v3.2 PR-5d: kt_measure.py's list, when it ran (the tag folder's)
    measured = read_measured(mdir, PICK_WORK / f"{NAME}.boxes.json")
    fits, dropped = load_fits(CFG, REC, PICK_WORK, NAME, measured=measured)
    for f in fits:                               # PR-5d: the picker's speed and distance cuts, sigma-aware, for seeds
        f["seed_why"] = seed_reasons(f["fit"])
        f["seed"] = not f["seed_why"]
    untried = untried_falling(PICK_WORK, NAME)
    print(("measurement: kt_measure.py's list (plain re-trace, physical merge), " if measured else
           "measurement: the picker's (candidates.json; kt_measure.py has not run), ") + f"{mdir}")
    print(f"mode K: {len(fits)} usable fly-over fit(s) "
          f"({sum(f['source'] == 'kept' for f in fits)} kept by the picker, "
          f"{sum(f['source'] == 'admitted' for f in fits)} admitted by K's rule), {len(dropped)} detection(s) not "
          f"used; {len(wins)} clock window(s): " + ", ".join(f"{w['label']} +- {w['tol']:g} s" for w in wins))
    for f in fits:
        fi = f["fit"]
        print(f"  {f['name']} ({f['source']}): heard closest {fi['t_cpa_rx']:.1f} s, {fi['v']:.0f} m/s, "
              f"{fi['d']:.0f} m, residual {fi['rms_hz'] / fi['f0'] * 100:.2f} %, "
              f"n_eff {fi.get('n_eff', float('nan')):.1f}"
              + ("" if f["seed"] else f"; hold-out only, no seed ({', '.join(f['seed_why'])})"))
    for d in dropped:
        print(f"  {d['tag']}{' (kept by the picker)' if d.get('source') == 'kept' else ''}: not used "
              f"({', '.join(d['why'])})")
    if untried and untried["untried"]:
        print(f"  {untried['untried']} falling box(es) beyond the picker's {untried['max_try']} strongest were never "
              "traced: no seed or hold-out from them")
    groups = group_holdouts(fits)
    for g, members in enumerate(groups):
        for i in members:
            fits[i]["group"] = g
    print(f"hold-out groups (heard within {K_GROUP_GAP:g} s of each other: one test): "
          + "; ".join("+".join(fits[i]["name"] for i in g) for g in groups))
    out = {"run": describe(RUN), "region": region, "base": base, "falling_boxes": untried,
           "measured": str(mdir / "measure_k.json") if measured else None,
           "fits": fits, "dropped": dropped,
           "groups": [[fits[i]["name"] for i in g] for g in groups], "seeds": []}
    arrays = {k: [] for k in ("seed", "win", "patch", "row", "fid", "side", "lat", "lon", "t_cpa", "d", "along",
                              "across", "in_region", "plane_lat", "plane_lon")}
    if fits:
        t0 = time.time()
        z, cls = load_cache()
        S = resample(z, cls, PAIR_CLASSES)
        del z, cls
        print(f"{len(S['src'])} propeller/unknown flight pieces, {len(S['t'])} samples at 4 s "
              f"({time.time() - t0:.0f} s)")
        need = np.zeros(S["t"].shape, bool)
        for f in (f for f in fits if f["seed"]):   # one fit at a time: a day of samples x every fit would not fit
            need |= step2_pairs.needs_terrain(S, step2_pairs.prefilter(S, f["constraints"]))
        hagl, n_ter, n_tiles, dt = step2_pairs.heights_above_ground(S, need)
        print(f"terrain under {n_ter} samples ({n_tiles} tiles, {dt:.0f} s)")
        n_patch = 0
        for s, f in enumerate(fits):
            if not f["seed"]:                    # PR-5d: a hold-out only (seed_reasons), no patches of its own
                print(f"seed {f['name']}: not a seed ({', '.join(f['seed_why'])})")
                continue
            e = f["constraints"]
            idx, th = step2_pairs.pick(S, e, hagl, step2_pairs.prefilter(S, e))
            for w, ((start, tau), lab) in enumerate(zip(WINDOWS, wins, strict=True)):
                t1 = time.time()
                P, Q, cnt = seed_patches(S, hagl, idx, th, e, start, tau, region)
                n = len(Q["lat"])
                arrays["seed"].append(np.full(n, s))
                arrays["win"].append(np.full(n, w))
                arrays["patch"].append(Q["patch"] + n_patch)
                arrays["fid"].append(P["fid"][Q["patch"]] if n else np.zeros(0, np.int64))
                arrays["row"].append(S["src"][P["fid"][Q["patch"]]] if n else np.zeros(0, np.int64))
                arrays["side"].append(P["side"][Q["patch"]] if n else np.zeros(0))
                arrays["plane_lat"].append(P["lat"][Q["patch"]] if n else np.zeros(0))
                arrays["plane_lon"].append(P["lon"][Q["patch"]] if n else np.zeros(0))
                for k in ("lat", "lon", "t_cpa", "d", "along", "across", "in_region"):
                    arrays[k].append(Q[k])
                n_patch += cnt["patches"]
                cnt.update(seed=f["name"], group=f["group"], window=lab["label"], half_along_m=[
                           float(P["half"].min()), float(P["half"].max())] if cnt["patches"] else None,
                           t_tol_s=float(e["t_tol"]), seconds=round(time.time() - t1, 1))
                out["seeds"].append(cnt)
                print(f"seed {f['name']}, window {lab['label']}: {cnt['pieces']} pieces airborne at the heard time, "
                      f"{cnt['planes']} within the fit's windows, {cnt['patches']} patches, {cnt['spots']} spots"
                      + (f" ({cnt['spots_outside_region']} outside the region, kept and flagged)" if region else ""))
    else:
        print("no usable fly-over: nothing to seed")
    A = {k: np.concatenate(v) if v else np.zeros(0) for k, v in arrays.items()}
    for k in ("seed", "win", "patch", "row", "fid"):
        A[k] = A[k].astype(np.int64)
    A["in_region"] = A["in_region"].astype(bool)
    np.savez(WORK / "patches_k.npz", **A)
    out["spots"] = len(A["lat"])
    write_json(WORK / "seeds_k.json", out, indent=1, default=float)
    print(f"{len(A['lat'])} spots in all; wrote {WORK / 'seeds_k.json'} and {WORK / 'patches_k.npz'}")


if __name__ == "__main__":
    main()
