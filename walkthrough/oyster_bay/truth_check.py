"""How clearly does a spectrogram show the true aircraft of the Oyster Bay recording?

The answer is known for this recording (colsto's challenge clip, audio/oyster_bay.webm), so the
curve each true aircraft must make at the true spot can be modelled from its real ADS-B track
with afg's own physics (emission-time Doppler, afg.physics.doppler_from_track). This script
lays those curves on a spectrogram and asks how much brighter each is than the same curve at
random wrong times and fundamentals:

  * for each pass, the fundamental f0 and a clock shift of +-4 s are fitted by brightness
    (mean whitened dB along the curve, clipped to 0-30, as afg's scorer samples it);
  * the null is the same curve shape moved to N random times (150-3400 s away) with the
    fundamental scaled by 0.6-1.6, each given the same local search;
  * z = (true - null mean) / null sd, plus the best null placement. A null that beats the true
    curve means a scorer could prefer a wrong place on this spectrogram.

The null placements are drawn from a fixed seed per spectrogram, so two spectrograms are
compared on the same placements.

    python walkthrough/oyster_bay/truth_check.py SPEC.spec.npz [SPEC2 ...] [--steady S [S2 ...]] [--plot out.png]

One --steady value applies to every spectrogram; several pair with them in order, so
`truth_check.py rec.spec.npz rec.spec.npz --steady 0 20` compares the plain and steady-tone views.

Needs only numpy/scipy/matplotlib and this repository; the three ADS-B traces are in adsb/.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.ndimage import map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "audio-flyover-geolocation", "skills", "en",
                                "audio-flyover-geolocation", "scripts"))
from afg import adsb, audio
from afg.geo import geodetic_to_ecef
from afg.physics import doppler_from_track
from afg.tracks import Flights, Resampled

TRUTH = (40.876466, -73.524951)   # camera position given in the video
OBS_H = 22.0                      # m above MSL: ground ~20 m plus the microphone
                                  # (a 30 m error moves slant ranges ~10 m)
REC0 = 1788898650.0               # 2026-09-08 20:17:30 UTC = recording t = 0 (dopplertrack and our runs agree to < 1 s)
C = 343.0
PASSES = [  # hex, f0 search range (Hz), harmonics scored, half window (s)
    ("a1dfeb", (95, 135), (1, 2), 60.0),   # N22NY PC-12, event 1, CPA heard ~2156 s
    ("ace391", (100, 170), (1,), 60.0),    # N93CQ King Air 350, event 2, ~3079 s
    ("aa61d2", (60, 120), (1,), 90.0),     # N7681Y PA-30, faint turn 8 km out, ~1408 s
]


def truth_curves():
    acc = adsb.ingest_readsb([os.path.join(HERE, "adsb", f"trace_full_{h}.json.gz") for h, *_ in PASSES],
                             REC0 - 600, REC0 + 4200, max_gap=60.0)
    cols, flights = adsb.finalize(acc)
    tmp = os.path.join(HERE, ".truth_tracks.npz")
    adsb.save_tracks(tmp, cols, flights, {})
    fl = Flights(tmp)
    R = Resampled(fl, dt=1.0)
    os.unlink(tmp)
    obs = geodetic_to_ecef(np.array([TRUTH[0]]), np.array([TRUTH[1]]), np.array([OBS_H]))[0]
    out = {}
    for fid in np.unique(R.fid):
        a, b = R.flight_slice(fid)
        t_rx, ratio, rng = doppler_from_track(R.t[a:b], R.ecef[a:b], R.vel[a:b], obs, 1.0, C)
        k = int(np.argmin(rng))
        out[str(fl.hex[fid])] = {"t": t_rx - REC0, "ratio": ratio, "reg": str(fl.reg[fid]), "type": str(fl.type[fid]),
                                 "cpa": float(t_rx[k] - REC0), "d": float(rng[k]), "gs": float(R.gs[a + k]),
                                 "alt": float(R.h[a + k])}
    return out


def sampler(spec):
    t, f, W = spec["t"], spec["f"], spec["W"]

    def s(tq, fq):
        ti = (tq - t[0]) / (t[1] - t[0])
        fi = (fq - f[0]) / (f[1] - f[0])
        v = map_coordinates(W, [np.ravel(fi), np.ravel(ti)], order=1, mode="constant", cval=0.0)
        return np.clip(v, 0, 30).reshape(np.shape(tq))
    return s


def best_fit(s, tc, rc, center, f0s, shifts, harm, half):
    tq = center + np.arange(-half, half, 0.5)
    best = (-1.0, np.nan, np.nan)
    for sh in shifts:
        r = np.interp(tq - sh, tc, rc, left=np.nan, right=np.nan)
        ok = np.isfinite(r)
        if ok.mean() < 0.6:
            continue
        F = f0s[:, None] * r[None, ok]
        T = np.broadcast_to(tq[ok], F.shape)
        sc = np.mean([s(T, h * F) for h in harm], axis=0).mean(axis=1)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), float(f0s[j]), float(sh))
    return best


def check(spec, curves, n_null=300):
    s = sampler(spec)
    rng = np.random.default_rng(1)
    rows = []
    for hx, (f_lo, f_hi), harm, half in PASSES:
        c = curves[hx]
        f0s = np.arange(f_lo, f_hi, 0.1)
        sc, f0, sh = best_fit(s, c["t"], c["ratio"], c["cpa"], f0s, np.arange(-4, 4.01, 0.5), harm, half)
        null = []
        for _ in range(n_null):
            dt = rng.uniform(150, 3400) * rng.choice([-1, 1])
            scale = rng.uniform(0.6, 1.6)
            cen = (c["cpa"] + dt) % 3500 + 50
            null.append(best_fit(s, c["t"] + (cen - c["cpa"]), c["ratio"], cen, f0s * scale,
                                 np.arange(-4, 4.01, 2.0), harm, half)[0])
        null = np.array(null)
        rows.append({"hex": hx, "reg": c["reg"], "type": c["type"], "d_km": c["d"] / 1000, "cpa_s": c["cpa"],
                     "f0": f0, "shift_s": sh, "score": sc, "null_mean": float(null.mean()),
                     "null_sd": float(null.std()), "null_max": float(null.max()),
                     "z": float((sc - null.mean()) / null.std()), "beaten_by": int((null >= sc).sum())})
    return rows


def plot(specs, labels, curves, fits, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    boxes = [(2040, 2280, 60, 400, (1, 2, 3)), (2930, 3230, 60, 300, (1, 2)), (1150, 1700, 50, 200, (1, 2))]
    fig, axs = plt.subplots(3, len(specs), figsize=(7.5 * len(specs), 10.5), dpi=80, squeeze=False)
    for j, (spec, lab) in enumerate(zip(specs, labels)):
        t, f, W = spec["t"], spec["f"], spec["W"]
        for i, ((hx, *_), (t0, t1, fa, fb, harm)) in enumerate(zip(PASSES, boxes)):
            ts, fs = (t >= t0) & (t <= t1), (f >= fa) & (f <= fb)
            ax = axs[i, j]
            ax.imshow(W[np.ix_(fs, ts)], origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=10,
                      extent=[t[ts][0], t[ts][-1], f[fs][0], f[fs][-1]], interpolation="nearest")
            c, fit = curves[hx], fits[j][i]
            for h in harm:
                ax.plot(c["t"] + fit["shift_s"], h * fit["f0"] * c["ratio"], "--", color="cyan", lw=0.9, alpha=0.7,
                        label=f"{c['reg']} {c['type']}, {c['d'] / 1000:.1f} km (ADS-B truth)" if h == 1 else None)
            ax.set_xlim(t0, t1)
            ax.set_ylim(fa, fb)
            ax.legend(loc="upper right", fontsize=7)
            ax.set_title(f"{lab}: z = {fit['z']:.1f}" + (f", beaten by {fit['beaten_by']}" if fit["beaten_by"] else ""),
                         fontsize=9)
            ax.set_xlabel("recording time (s)", fontsize=8)
            ax.set_ylabel("Hz", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("specs", nargs="+", help=".spec.npz files from afg_cli.py spectrogram")
    ap.add_argument("--steady", type=float, nargs="+", default=[0.0],
                    help="apply afg's steady-tone view (seconds) first: one value for all, or one per spectrogram")
    ap.add_argument("--null", type=int, default=300, help="random wrong placements per pass")
    ap.add_argument("--plot", help="PNG with the true curves over each spectrogram")
    ap.add_argument("--json", help="write the table as JSON")
    a = ap.parse_args()
    curves = truth_curves()
    for c in curves.values():
        print(f"truth {c['reg']:7s} {c['type']:5s} heard closest at {c['cpa']:7.1f} s, {c['d']:5.0f} m, "
              f"{c['gs']:5.1f} m/s, {c['alt']:5.0f} m")
    specs, labels, fits = [], [], []
    steady = a.steady * len(a.specs) if len(a.steady) == 1 else a.steady
    if len(steady) != len(a.specs):
        ap.error("give one --steady value, or one per spectrogram")
    for p, st in zip(a.specs, steady):
        spec = audio.steady_view(audio.load_spec(p), st)
        rows = check(spec, curves, a.null)
        specs.append(spec)
        labels.append(os.path.basename(p) + (f" --steady {st:g}" if st else ""))
        fits.append(rows)
        print(f"== {labels[-1]}")
        for r in rows:
            print(f"  {r['reg']:7s} f0 {r['f0']:6.1f} Hz shift {r['shift_s']:+4.1f} s  score {r['score']:5.2f}  "
                  f"null {r['null_mean']:4.2f} +- {r['null_sd']:4.2f} (max {r['null_max']:5.2f})  z {r['z']:5.1f}"
                  + (f"  BEATEN by {r['beaten_by']} of {a.null}" if r["beaten_by"] else ""))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(zip(labels, fits)), fh, indent=1)
    if a.plot:
        plot(specs, labels, curves, fits, a.plot)
        print(a.plot)


if __name__ == "__main__":
    main()
