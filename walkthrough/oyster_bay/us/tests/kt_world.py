"""A synthetic world for mode K's tests (v3.2 PR-5b): a fake ADS-B day, a spectrogram that hears one plane, and the
picker's files for a recording on which it kept one fly-over (so it stopped: "the search needs two"). With
config=True (PR-5b review), a second heard plane, a config.json whose one event is the kept fly-over, the second pass
as a dropped (admitted) row, a merged box's replaced part, and a second clock window (an alternative 600 s earlier).

Nothing here is real: the site, the planes and the times are made up (2024-01-01, the mode tests' synthetic day).
build(root) writes everything under root and returns a dict of paths and truths; kt_e2e.py runs mode K on it in a
fresh interpreter (common.py reads its recording at import)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LAT, LON = 40.0, -100.0                  # the synthetic microphone (flat ground at sea level)
REC0 = float(np.datetime64("2024-01-01T12:00:00", "s").astype("int64"))
REC_LEN = 600.0
GEOID_N = -30.0                          # settings.GEOID_N: heights in the cache are ellipsoidal
C = 343.0
TRUE = {"t_rec": 300.0, "v": 60.0, "trk": 90.0, "r_side": 1500.0, "h": 400.0, "f0": 100.0}   # r_side > 0: left
SECOND = {"t_rec": 450.0, "v": 55.0, "trk": 200.0, "r_side": -1800.0, "h": 500.0, "f0": 140.0}   # config=True only
THIRD = {"t_rec": 150.0, "v": 65.0, "trk": 330.0, "r_side": 1200.0, "h": 450.0, "f0": 120.0}     # third=True only
ALT_OFFSET = -600.0                      # s, config=True: the alternative window's offset


def straight(t_heard, v, trk_deg, r_side, h, dt=2.0, t_span=500.0):
    """A straight, level pass heard closest at recording time t_heard by the microphone, which lies r_side m to the
    LEFT of the track (negative: right). Returns (t, lat, lon, h_ell, gs, trk)."""
    from flyloc import geo
    d = np.hypot(r_side, h - GEOID_N)                # slant to a microphone at sea level (ellipsoidal GEOID_N)
    t_emit = REC0 + t_heard - d / C
    t = np.arange(t_emit - t_span, t_emit + t_span, dt)
    th = np.radians(trk_deg)
    u = np.array([np.sin(th), np.cos(th)])
    left = np.array([-u[1], u[0]])
    s = v * (t - t_emit)
    e = s * u[0] - r_side * left[0]                  # the plane is r_side to the RIGHT of the microphone's abeam
    n = s * u[1] - r_side * left[1]
    lat, lon = geo.offset(np.full(t.size, LAT), np.full(t.size, LON), e, n)
    return t, lat, lon, np.full(t.size, h), np.full(t.size, v), np.full(t.size, trk_deg % 360.0)


def cache(planes):
    """The flyloc cache dict (common.load_cache's z) and classes for [(icao, (t, lat, lon, h, gs, trk)), ...]."""
    from flyloc import geo
    start, length, pts = [], [], []
    for _, (t, la, lo, hh, gs, trk) in planes:
        p = np.full((t.size, 9), np.nan)
        p[:, 0], p[:, 1], p[:, 2] = t, la, lo
        p[:, 4] = hh / geo.FT                        # geometric (ellipsoidal) height, ft
        p[:, 3] = p[:, 4] - 100.0                    # baro, ft
        p[:, 5], p[:, 6], p[:, 7], p[:, 8] = gs / geo.KT, trk, 0.0, 0
        start.append(sum(length))
        length.append(t.size)
        pts.append(p)
    z = {"start": np.array(start), "length": np.array(length), "pts": np.concatenate(pts),
         "icao": np.array([p[0] for p in planes]), "reg": np.array([f"SYN{k}" for k in range(len(planes))]),
         "type": np.array(["C172"] * len(planes)), "cat": np.array(["A1"] * len(planes)),
         "desc": np.array([""] * len(planes))}
    return z, np.array(["prop"] * len(planes))


def heard_curve(track, t_rec):
    """The pitch ratio the microphone hears from a track at recording times t_rec (afg's emission-time model, heights
    above sea level, the microphone 2 m above the ground: afg's datum)."""
    from afg.geo import geodetic_to_ecef
    from afg.physics import doppler_from_track
    t, la, lo, hh = track[:4]
    X = geodetic_to_ecef(la, lo, hh - GEOID_N)
    V = np.gradient(X, t, axis=0)
    t_rx, ratio, _ = doppler_from_track(t, X, V, geodetic_to_ecef(LAT, LON, 2.0), 1.0, C)
    return np.interp(t_rec + REC0, t_rx, ratio, left=np.nan, right=np.nan)


def spectrogram(tones, path, hop=0.5, df=0.5, seed=5):
    """A whitened spectrogram (afg's npz keys t, f, W, duration) with noise and each plane's tone and 2nd harmonic.
    tones: [(track, f0), ...]."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, REC_LEN, hop)
    f = np.arange(20.0, 400.0, df)
    W = rng.normal(0.0, 1.5, (f.size, t.size))
    for track, f0 in tones:
        r = heard_curve(track, t)
        for h in (1, 2):
            fc = h * f0 * r
            ok = np.isfinite(fc)
            W[:, ok] += 15.0 * np.exp(-0.5 * ((f[:, None] - fc[None, ok]) / 0.8) ** 2)
    np.savez(path, t=t, f=f, W=W.astype(np.float32), duration=np.float64(REC_LEN))


def fit_files(track, f0, t_rec, work, name, tag, half=70.0, noise=0.15, scale=1.0, seed=6):
    """The picker's files for one box: work/NAME.TAG.csv (afg trace) and .json (afg fit: fit, fit_split,
    constraints, as afg_cli's cmd_fit writes them). Returns (fit json, number of points)."""
    from afg import physics
    rng = np.random.default_rng(seed)
    tt = np.arange(t_rec - half, t_rec + half, 0.5)
    ff = scale * f0 * heard_curve(track, tt) + rng.normal(0, noise, tt.size)
    ok = np.isfinite(ff)
    tt, ff = tt[ok], ff[ok]
    csv = Path(work) / f"{name}.{tag}.csv"
    csv.write_text("# afg trace win_s=1.0 hop_s=0.5\nt,f\n" + "".join(f"{a:.3f},{b:.4f}\n" for a, b in zip(tt, ff)))
    corr = np.sqrt(1.0 / 0.5)
    fit = physics.fit_linear(tt, ff, c=C, corr_factor=corr)
    split = physics.fit_split(tt, ff, fit, c=C, corr_factor=corr)
    cons = physics.search_constraints(fit, alt=split)
    out = {"name": tag, "trace_csv": str(csv), "fit": {k: v for k, v in fit.items() if k != "cov"},
           "fit_split": split, "constraints": cons, "half_span_s": float(half), "notes": [],
           "implausible": physics.plausibility(fit)}
    js = json.loads(json.dumps(out, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))
    (Path(work) / f"{name}.{tag}.json").write_text(json.dumps(js, indent=1))
    return js, int(tt.size)


def build(root, n_traffic=24, seed=9, config=False, third=False):
    """The world under root: walk/ (WALK_DATA), recs/syn/ (a recording folder with no config.json), work/ (the
    picker's: spectrogram, boxes, candidates.json, the kept box c1 and a junk box c2), inputs.json (the start 2 s
    off, tol 3 s) and world.npz (the cache). config=True: also the second plane (heard, box c4, a dropped row K
    admits), a replaced part c5, recs/syn/config.json with E1 (c1) as its one event (candidates.json at the picked
    stage, c1 marked kept as E1), and an alternative at ALT_OFFSET. third=True (with config, PR-5c review): a third
    heard plane (THIRD), its box c6 another dropped row K admits, so the true site has two hold-outs per seed.
    Returns paths and truths."""
    root = Path(root)
    for d in ("walk", "recs/syn", "work"):
        (root / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tr = TRUE
    true = straight(tr["t_rec"], tr["v"], tr["trk"], tr["r_side"], tr["h"])
    planes = [("t00", true)]
    for k in range(n_traffic):                   # traffic: half of it airborne, at a matching speed, at the heard time
        near = k % 2 == 0
        de, dn = rng.uniform(-40000, 40000, 2)
        t_h = tr["t_rec"] + (rng.uniform(-8, 8) if near else rng.uniform(-3000, 3000))
        v = rng.uniform(50, 75) if near else rng.uniform(40, 90)
        t, la, lo, hh, gs, trk = straight(t_h, v, rng.uniform(0, 360), rng.uniform(-3000, 3000),
                                          rng.uniform(300, 900))
        from flyloc import geo
        la, lo = geo.offset(la, lo, np.full(la.size, de), np.full(la.size, dn))
        planes.append((f"t{k + 1:02d}", (t, la, lo, hh, gs, trk)))
    tones = [(true, tr["f0"])]
    if config:
        s2 = SECOND
        second = straight(s2["t_rec"], s2["v"], s2["trk"], s2["r_side"], s2["h"])
        planes.append(("t50", second))
        tones.append((second, s2["f0"]))
    if config and third:
        s3 = THIRD
        third_tr = straight(s3["t_rec"], s3["v"], s3["trk"], s3["r_side"], s3["h"])
        planes.append(("t51", third_tr))
        tones.append((third_tr, s3["f0"]))
    z, cls = cache(planes)
    np.savez(root / "world.npz", cls=cls, **z)
    work = root / "work"
    spectrogram(tones, work / "syn.spec.npz")
    boxes = [{"core_t0": 260.0, "core_t1": 330.0, "trend": "descending", "score_z": 12.0}]
    if config:
        boxes.append({"core_t0": 410.0, "core_t1": 490.0, "trend": "descending", "score_z": 10.0})
    if config and third:
        boxes.append({"core_t0": 110.0, "core_t1": 190.0, "trend": "descending", "score_z": 9.0})
    (work / "syn.boxes.json").write_text(json.dumps(boxes))
    kept, n1 = fit_files(true, tr["f0"], tr["t_rec"], work, "syn", "c1")
    rows = [{"tag": "c1", "status": "kept", "drop": [], "fit": kept["fit"], "points": n1},
            {"tag": "c2", "status": "dropped", "drop": ["implausible", "residual 9.0 %"],
             "fit": dict(kept["fit"], v=0.7 * C, n_eff=3.0, d=60000.0, t_cpa_rx=500.0), "points": 12},
            {"tag": "c3", "status": "failed", "error": "afg trace failed"}]
    inputs = {"start_utc": REC0 + 2.0, "tol_s": 3.0}
    if config:
        rows[0]["name"] = "E1"
        sec, n4 = fit_files(second, SECOND["f0"], SECOND["t_rec"], work, "syn", "c4", seed=7)
        rows.append({"tag": "c4", "status": "dropped", "drop": ["residual 1.2 %"], "fit": sec["fit"], "points": n4})
        rows.append({"tag": "c5", "status": "replaced", "replaced_by": "c1+c5", "drop": [],
                     "fit": dict(kept["fit"], t_cpa_rx=kept["fit"]["t_cpa_rx"] + 9.0), "points": n1})
        if third:
            th, n6 = fit_files(third_tr, THIRD["f0"], THIRD["t_rec"], work, "syn", "c6", seed=8)
            rows.append({"tag": "c6", "status": "dropped", "drop": ["residual 1.5 %"], "fit": th["fit"],
                         "points": n6})
        rec = root / "recs" / "syn"
        e1 = dict(kept, name="E1", trace_csv="E1.csv")
        (rec / "E1.csv").write_text(Path(kept["trace_csv"]).read_text())
        (rec / "E1.json").write_text(json.dumps(e1, indent=1))
        (rec / "config.json").write_text(json.dumps({
            "name": "syn", "date": "2024-01-01", "rec_len": REC_LEN, "spec": "work/syn.spec.npz",
            "events": ["E1.json"], "holdouts": [], "holdout_s": [],
            "detections": [[b["core_t0"], b["core_t1"]] for b in boxes], "note": "kt_world: synthetic"}, indent=1))
        inputs["alternatives"] = [{"offset_s": ALT_OFFSET, "why": "synthetic second window"}]
    (work / "syn.candidates.json").write_text(json.dumps({"name": "syn", "stage": "picked" if config else "measured",
                                                          "falling": len(boxes), "max_try": 25, "kept": 1,
                                                          "candidates": rows}, indent=1))
    (root / "inputs.json").write_text(json.dumps(inputs))
    return {"root": root, "walk": root / "walk", "rec": root / "recs" / "syn", "work": work,
            "inputs": root / "inputs.json", "world": root / "world.npz", "fit": kept}


def load_world(path):
    """build()'s cache back, as common.load_cache returns it: (z, cls)."""
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    cls = d.pop("cls")
    return d, cls
