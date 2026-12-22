"""Step-through trace of one pipeline run: what each step did, with its equations, the code that does it,
the numbers from this run and pictures.

    python trace_report.py --logs LOGPREFIX [--key ANSWER_KEY.json] [--kc KC_FOLDER] --out DIR
    (RECORDING=recordings/<name> and WALK_DATA as for the steps; LOGPREFIX is the path the runner wrote
     its logs to, e.g. $WALK_DATA/oyster_bay_auto -> oyster_bay_auto.pick.log, .pairs.log, ...)

Writes DIR/index.html and DIR/fig/*.png. Open index.html in a browser and step through with the buttons
or the arrow keys. Everything is read from the run's saved outputs; nothing is recomputed except the
model curves drawn on the spectrogram, which use the same afg functions the scorer used.

v3.2 PR-5e: --kc KC_FOLDER (a K/C run's $WALK_DATA/us/<name>/<mode>-<hash>/, run.sh passes it after that run's
verdict) appends the K/C run's steps to mode A's, which are unchanged (kc_steps, below). Without --kc the report is
v3.1.1's, byte for byte.
"""
import argparse
import ast
import html
import os
import re
from pathlib import Path

import matplotlib
import numpy as np

import by_hand
import common
from common import CFG, REC, REPO, WORK, C

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from afg import audio
from afg.geo import geodetic_to_ecef
from afg.physics import doppler_from_track, doppler_linear
from afg.tracks import Flights, Resampled

AFG = REPO / "audio-flyover-geolocation/skills/en/audio-flyover-geolocation/scripts"
US = Path(__file__).resolve().parent
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": "#888",
                     "savefig.bbox": "tight"})


# ---------------------------------------------------------------- source snippets ("step through the code")

def func_src(path, name):
    """(repo-relative path, first line, text) of a function definition, found with ast."""
    src = Path(path).read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            lines = src.splitlines()[node.lineno - 1:node.end_lineno]
            return os.path.relpath(path, REPO), node.lineno, "\n".join(lines)
    return os.path.relpath(path, REPO), 0, f"# {name} not found"


def block_src(path, start, end, max_lines=60):
    """Lines from the first line matching `start` up to (not including) the next matching `end`."""
    lines = Path(path).read_text().splitlines()
    i0 = next(i for i, ln in enumerate(lines) if re.search(start, ln))
    i1 = next((i for i in range(i0 + 1, len(lines)) if re.search(end, lines[i])), min(len(lines), i0 + max_lines))
    return os.path.relpath(path, REPO), i0 + 1, "\n".join(lines[i0:min(i1, i0 + max_lines)])


# ---------------------------------------------------------------- run outputs

def logs(prefix):
    out = {}
    for k in ("pick", "pairs", "quiet", "score", "holdout"):
        p = Path(f"{prefix}.{k}.log")
        out[k] = p.read_text() if p.exists() else ""
    return out


def no_holdout_page(out, L, kind):
    """Step 5 returns before writing holdout.json when no candidate reproduces the traced curves. The verdict is
    already printed, so instead of a report write a one-page note with it. Returns True if that was the case."""
    if (WORK / "holdout.json").exists():
        return False
    verdict = next((ln for ln in L["holdout"].splitlines() if ln.startswith("VERDICT")), "")
    if verdict != "VERDICT: not located: no candidate reproduces the traced curves":
        raise SystemExit(f"no holdout.json in {WORK} and no early-exit verdict in the step 5 log: run step 5 first")
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(
        f"<!doctype html><meta charset=utf-8><title>{html.escape(CFG['name'])}: no {kind}</title>"
        f"<p>{html.escape(verdict)}</p><p>Step 5 wrote no holdout.json (it stops before the hold-out check when no "
        f"candidate reproduces the traced curves), so there is no {kind} for this run.</p>\n")
    print(f"no holdout.json in {WORK}: wrote a one-page note instead of the {kind} ({verdict})")
    return True


def num(pattern, text, cast=float, default=None):
    m = re.search(pattern, text)
    return cast(m.group(1).replace(",", "")) if m else default


def load_event(path):
    e = common.read_json(REC / path)
    return e, common.read_trace((REC / path).parent / e["trace_csv"], 3)


# ---------------------------------------------------------------- figures

def spec_crop(ax, spec, t0, t1, f0, f1, vmax=12):
    t, f, W = spec["t"], spec["f"], spec["W"]
    ts, fs = (t >= t0) & (t <= t1), (f >= f0) & (f <= f1)
    A = W[np.ix_(fs, ts)]
    step = max(1, A.shape[1] // 1600)
    if step > 1:                                          # max-pool in time so thin curves stay visible
        n = A.shape[1] // step * step
        A = A[:, :n].reshape(A.shape[0], -1, step).max(axis=2)
    ax.imshow(A, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=vmax,
              extent=[t[ts][0], t[ts][-1], f[fs][0], f[fs][-1]], interpolation="nearest")
    ax.set_xlim(t0, t1)
    ax.set_ylim(f0, f1)
    ax.set_xlabel("recording time (s)")
    ax.set_ylabel("Hz")


def fig_overview(spec, view, boxes, verdicts, events, hold, out):
    fig, axs = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True)
    dur = float(spec["duration"])
    for ax, (name, sp) in zip(axs, (("plain", spec), ("steady tones removed", view))):
        spec_crop(ax, sp, 0, dur, 40, 420)
        ax.set_title(f"whole recording, {name}")
        for b in boxes:
            v = verdicts.get((round(b["core_t0"]), round(b["core_t1"])), "")
            keep = v.startswith("KEEP")
            ax.add_patch(plt.Rectangle((b["core_t0"], b["fmin"]), b["core_t1"] - b["core_t0"], b["fmax"] - b["fmin"],
                                       fill=False, lw=0.8 if keep else 0.5, ls="-" if keep else ":",
                                       ec="#7cf2a7" if keep else "#aaaaaa"))
        for k, e in enumerate(events, 1):
            ax.annotate(f"E{k}", (e["fit"]["t_cpa_rx"], 405), color="#fb8761", ha="center", fontsize=9, weight="bold")
        for k, h in enumerate(hold, 1):
            ax.annotate(f"H{k}", (h, 392), color="#5ee0ff", ha="center", fontsize=8)
    axs[0].set_xlabel("")
    fig.savefig(out)
    plt.close(fig)


def fig_event(spec, e, tr, title, out, model=None):
    fit = e["fit"]
    t0, t1 = fit["t_cpa_rx"] - 110, fit["t_cpa_rx"] + 110
    fh = fit["f_hi_asym"] if "f_hi_asym" in fit else fit["f0"] * C / (C - fit["v"])
    fl = fit["f_lo_asym"] if "f_lo_asym" in fit else fit["f0"] * C / (C + fit["v"])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    spec_crop(ax, spec, t0, t1, max(40, fl * 0.8), min(600, fh * 1.15))
    tt = np.linspace(t0, t1, 600)
    ax.plot(tr[:, 0], tr[:, 1], ".", ms=2, color="#7cf2a7", label="traced ridge")
    ax.plot(tt, doppler_linear(tt, fit["f0"], fit["v"], fit["d"], fit["t_cpa_rx"], C), "-", color="white", lw=1,
            label=f"straight pass: f0 {fit['f0']:.1f} Hz, {fit['v']:.0f} m/s, {fit['d']:.0f} m")
    if model is not None:
        ax.plot(model[0], model[1], "--", color="#5ee0ff", lw=1.2, label=model[2])
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=7)
    fig.savefig(out)
    plt.close(fig)


def fig_pairs_map(P, Q, finals, answer, key, out):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    strip = P.get("strip", np.zeros(len(P["lat"])))
    ax.scatter(P["lon"][strip == 0], P["lat"][strip == 0], s=2, c="#999",
               label=f"crossing pairs ({int((strip == 0).sum())})")
    ax.scatter(P["lon"][strip > 0], P["lat"][strip > 0], s=2, c="#4a90d9",
               label=f"strip pairs ({int((strip > 0).sum())})")
    ax.scatter(Q["lon"], Q["lat"], s=5, facecolors="none", edgecolors="#2a9d5c", lw=0.4,
               label=f"pass the quiet check ({len(Q['lat'])})")
    ax.scatter([r["lon"] for r in finals], [r["lat"] for r in finals], s=30, marker="s", facecolors="none",
               edgecolors="#fb8761", label=f"the {len(finals)} checked by the hold-out")
    if answer:
        ax.scatter([answer["lon"]], [answer["lat"]], s=140, marker="*", c="#fb8761", label="pipeline's answer")
    if key:
        ax.scatter([key["lon"]], [key["lat"]], s=80, marker="x", c="#c0392b", label="truth (grading)")
    ax.set_xlim(-125, -66)
    ax.set_ylim(24, 50)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title("every candidate flight pair: where its microphone would be")
    ax.legend(loc="lower left", fontsize=7, markerscale=2)
    ax.set_aspect(1.25)
    fig.savefig(out)
    plt.close(fig)


def fig_geometry(R, r, out):
    """The best candidate in local km: both real tracks around their closest approach, and the microphone."""
    from afg.geo import ecef_to_enu
    obs = geodetic_to_ecef(r["lat"], r["lon"], r["elev"] + 2.0)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    planes = ((r["fid1"], r["t1_cpa"], "#fb8761", "plane 1 (E1)"), (r["fid2"], r["t2_cpa"], "#5ee0ff", "plane 2 (E2)"))
    for fid, tc, col, lab in planes:
        a, b = R.flight_slice(fid, tc - 180, tc + 180)
        if b - a < 5:
            continue
        en = ecef_to_enu(R.ecef[a:b], r["lat"], r["lon"], r["elev"])
        rng = np.linalg.norm(R.ecef[a:b] - obs, axis=1)
        mins = np.flatnonzero((rng[1:-1] <= rng[:-2]) & (rng[1:-1] < rng[2:])) + 1   # every local minimum
        k = int(mins[np.argmin(np.abs(R.t[a:b][mins] - tc))]) if mins.size else int(np.argmin(rng))
        ax.plot(en[:, 0] / 1000, en[:, 1] / 1000, "-", color=col, lw=1.4, label=lab)
        ax.annotate("", xy=(en[min(k + 30, len(en) - 1), 0] / 1000, en[min(k + 30, len(en) - 1), 1] / 1000),
                    xytext=(en[k, 0] / 1000, en[k, 1] / 1000), arrowprops=dict(arrowstyle="->", color=col))
        ax.plot([0, en[k, 0] / 1000], [0, en[k, 1] / 1000], ":", color=col, lw=1)
        ax.plot(en[k, 0] / 1000, en[k, 1] / 1000, "o", color=col, ms=4)
        ax.annotate(f"{np.linalg.norm(R.ecef[a + k] - obs) / 1000:.2f} km slant\nheight {en[k, 2]:.0f} m",
                    (en[k, 0] / 1000, en[k, 1] / 1000), fontsize=7, color=col, xytext=(5, 5),
                    textcoords="offset points")
    ax.plot(0, 0, "*", ms=14, color="white", mec="black", label="microphone")
    span = max(4.0, 1.6 * max(abs(v) for ln in ax.lines for v in np.r_[ln.get_xdata()[-1:], ln.get_ydata()[-1:]]))
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_xlabel("east (km)")
    ax.set_ylabel("north (km)")
    ax.set_aspect("equal")
    ax.grid(alpha=.3)
    ax.legend(fontsize=7, loc="best")
    ax.set_title("best candidate: both planes at closest approach")
    fig.savefig(out)
    plt.close(fig)


def fig_quiet(evs, quiet, out):
    fig, ax = plt.subplots(figsize=(12, 1.9))
    for a, b in common.DETECTIONS:
        ax.axvspan(a, b, ymin=0.55, ymax=0.95, color="#aaaaaa", lw=0)
    for t in common.HOLDOUT_S:
        ax.axvspan(t - common.GUARD - common.HOLD_HALF, t + common.GUARD + common.HOLD_HALF, ymin=0.05, ymax=0.45,
                   color="#5ee0ff", alpha=.5, lw=0)
    for e in evs:
        ax.axvspan(e["t_rec"] - common.GUARD - e["half_span_s"], e["t_rec"] + common.GUARD + e["half_span_s"],
                   color="#fb8761", alpha=.6, lw=0)
    for a, b in quiet:
        ax.axvspan(a, b, ymin=0.45, ymax=0.55, color="#2a9d5c", lw=0)
    ax.set_xlim(0, common.REC_LEN)
    ax.set_yticks([])
    ax.set_xlabel("recording time (s)")
    ax.set_title("orange: the two search fly-overs; grey: every detection; blue: hold-outs; green: the quiet "
                 "stretches checked")
    fig.savefig(out)
    plt.close(fig)


def fig_scores(Cz, finals, key_rank, out):
    ps = Cz["pair_score"][np.isfinite(Cz["pair_score"])]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(ps, bins=60, color="#888")
    ax.axvline(ps.max(), color="#fb8761", lw=1.2, label=f"best {ps.max():.2f}")
    if key_rank is not None:
        ax.axvline(key_rank, color="#c0392b", lw=1, ls="--", label=f"true pair {key_rank:.2f}")
    ax.set_xlabel("coarse audio score of each pair (mean dB under both curves)")
    ax.set_ylabel("pairs")
    ax.legend(fontsize=7)
    fig.savefig(out)
    plt.close(fig)


def model_curve(R, r, k, ev):
    """The scorer's curve for event k at hypothesis r, on the recording clock (afg CurveModel physics)."""
    fid, tc = (r["fid1"], r["t1_cpa"]) if k == 0 else (r["fid2"], r["t2_cpa"])
    a, b = R.flight_slice(fid, tc - 200, tc + 200)
    obs = geodetic_to_ecef(r["lat"], r["lon"], r["elev"] + 2.0)
    t_rx, ratio, _ = doppler_from_track(R.t[a:b], R.ecef[a:b], R.vel[a:b], obs, 1.0, C)
    return t_rx - r["rec_start_utc"], ev["f0"] * r["scales"][k] * ratio


def fig_holdout_hits(spec, shown, hol_full, figdir):
    """For each hold-out a finalist confirmed: its traced ridge with the confirming plane's real-path curve, with the
    same pitch (+-8 %) and clock (+-5 s) freedom the check allows. Returns [(file name, caption, hit)]."""
    out = []
    if not shown.get("holdout_hits") or not (WORK / "tracks_holdout.npz").exists():
        return out
    F2 = Flights(WORK / "tracks_holdout.npz")
    R2 = Resampled(F2, dt=1.0)
    obs = geodetic_to_ecef(shown["lat"], shown["lon"], shown["elev"] + 2.0)
    for hit in shown["holdout_hits"]:
        j = hit["holdout"]
        if hit.get("fit"):                               # v3: any fly-over the finalist's search held out
            e, tr = load_event(hit["fit"])
        elif 0 <= j < len(hol_full):
            e, tr = hol_full[j]
        else:
            continue
        label = hit.get("name", f"H{j + 1}")
        for fid in np.flatnonzero(F2.hex == hit["icao"]):
            a, b = R2.flight_slice(fid, hit["utc"] - 200, hit["utc"] + 200)
            if b - a < 10:
                continue
            t_rx, ratio, _ = doppler_from_track(R2.t[a:b], R2.ecef[a:b], R2.vel[a:b], obs, 1.0, C)
            tt, ff = tr[:, 0], tr[:, 1]
            best = (np.inf, 1.0, 0.0)
            for dl in np.arange(-5, 5.01, 0.5):
                rr = np.interp(tt + shown["rec_start_utc"] + dl, t_rx, ratio, left=np.nan, right=np.nan)
                okk = np.isfinite(rr)
                if okk.mean() < 0.5:
                    continue
                for sc in 1 + np.linspace(-0.08, 0.08, 33):
                    rob = 1.4826 * np.median(np.abs(ff[okk] - sc * e["fit"]["f0"] * rr[okk]))
                    if rob < best[0]:
                        best = (rob, sc, dl)
            name = f"hold_{label}.png"
            fig_event(spec, e, tr, f"{label}: confirmed by {hit['plane']} ({hit['dist_m'] / 1000:.1f} km)",
                      figdir / name,
                      (t_rx - shown["rec_start_utc"] - best[2], best[1] * e["fit"]["f0"] * ratio,
                       f"{hit['plane']}: real-path curve, miss {best[0]:.2f} Hz"))
            step = (f" The check allowed a pitch step of {hit['pitch_step'] * 100:+.0f} % at closest approach (a "
                    f"power change); this figure shows one pitch.") if hit.get("pitch_step") else ""
            out.append((name, f"Hold-out {label} at the finalist: the confirming plane's real curve (cyan) on the "
                              f"hold-out's traced ridge.{step}", hit))
            break
    return out


# ---------------------------------------------------------------- the report

MATHJAX = "https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.js"


def local_mathjax(out):
    """Put a copy of MathJax (one self-contained file, cached in $WALK_DATA/vendor) next to the report, so its
    equations render offline. Returns the script's src: the local file, or the web copy if it can't be fetched."""
    cache = common.DATA / "vendor" / "mathjax-3.2.2-tex-svg.js"
    try:
        if not cache.exists():
            from flyloc import net
            net.download(MATHJAX, cache, connections=1)
        (Path(out) / "mathjax.js").write_bytes(cache.read_bytes())
        return "mathjax.js"
    except OSError:
        return MATHJAX

def tex(s):
    return html.escape(s, quote=False)


def code_block(ref):
    path, line, text = ref
    return (f'<details><summary><code>{html.escape(path)}:{line}</code></summary>'
            f'<pre><code>{html.escape(text)}</code></pre></details>')


def page(meta, steps):
    nav = "".join(f'<li><button type="button" data-i="{i}"><span class="n">{i}</span>'
                  f'{html.escape(s["title"])}</button></li>' for i, s in enumerate(steps))
    body = []
    for i, s in enumerate(steps):
        nums = "".join(f'<tr><td>{html.escape(k)}</td><td class="v">{html.escape(str(v))}</td></tr>'
                       for k, v in s["numbers"])
        eqs = "".join(f'<div class="eq">\\[{tex(e)}\\]</div>' for e in s["equations"])
        figs = "".join(f'<figure><img src="fig/{f}" alt="{html.escape(c)}" loading="lazy">'
                       f'<figcaption>{html.escape(c)}</figcaption></figure>' for f, c in s["figures"])
        code = "".join(code_block(c) for c in s["code"])
        body.append(f'''<section class="step" id="s{i}" data-i="{i}"{' hidden' if i else ''}>
<h2><span class="n">{i}</span>{html.escape(s["title"])}</h2>
<p class="plain">{s["plain"]}</p>
{('<h3>Equations</h3>' + eqs) if eqs else ''}
{('<h3>This run</h3><div class="tw"><table>' + nums + '</table></div>') if nums else ''}
{figs}
{('<h3>The code that does it</h3>' + code) if code else ''}
</section>''')
    return TEMPLATE.replace("{{TITLE}}", html.escape(meta["title"])).replace("{{QUERY}}", meta["query"]) \
        .replace("{{VERDICT}}", meta["verdict"]).replace("{{NAV}}", nav).replace("{{BODY}}", "\n".join(body))


def read_key(path):
    """The answer key for grading, or None: no --key, or a key file that does not exist (dev/regress.py points
    ANSWER_KEY at a missing file so every run stays blind; the report is then ungraded, not broken)."""
    if not path:
        return None
    if not Path(path).is_file():
        print(f"answer key {path} not found: the report is not graded")
        return None
    return common.read_json(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--key")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kc", help="v3.2: a K/C run's folder ($WALK_DATA/us/NAME/<mode>-<hash>): mode A's report, then "
                                 "the K/C section")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "fig").mkdir(parents=True, exist_ok=True)
    L = logs(a.logs)
    if a.kc and kc_without_a(a, out, L):     # v3.2: mode A stopped at the picker or has no holdout.json
        return
    if no_holdout_page(out, L, "trace report"):
        return
    key = read_key(a.key)
    spec = audio.load_spec(REPO / CFG["spec"])
    view = audio.steady_view(spec, 20.0)
    evs, _, _ = common.events()
    ev_full = [load_event(p) for p in CFG["events"]]
    hol_full = [load_event(h["fit"]) for h in CFG.get("holdouts", []) if h.get("fit")]
    boxes = common.read_json(common.PICK_WORK / f"{CFG['name']}.boxes.json")
    verdicts = {}
    for ln in L["pick"].splitlines():
        m = re.match(r"\s+c\d+ box (\d+)-(\d+) s.*-> (.*)$", ln)
        if m:
            verdicts[(int(m.group(1)), int(m.group(2)))] = m.group(3)
    P = dict(np.load(WORK / "pairs.npz"))
    Q = dict(np.load(WORK / "pairs_quiet.npz"))
    Cz = np.load(WORK / "coarse.npz")
    H = common.read_json(WORK / "holdout.json")
    finals = H["candidates"]
    fin_idx = H.get("finalists", [])
    answer = finals[fin_idx[0]] if fin_idx else None
    best = finals[0]
    R = Resampled(Flights(WORK / "tracks_pairs.npz"), dt=1.0, fids=[r[k] for r in finals for k in ("fid1", "fid2")])
    steps = []
    A = lambda name: AFG / "afg" / name

    # 0 audio and spectrogram
    fig_overview(spec, view, boxes, verdicts, [e for e, _ in ev_full], common.HOLDOUT_S, out / "fig/overview.png")
    steps.append({"title": "Audio to spectrogram",
        "plain": "The audio is cut into 1 s slices every 0.2 s. Each slice's strength at every pitch from 18 to 600 Hz "
                 "is measured with a Fourier transform. Each pitch row then has its usual level subtracted, so the "
                 "picture shows how many dB a pitch stands above normal. A second view also removes tones that hold "
                 "one pitch for more than ~10 s (engines, pumps); a plane's sweep crosses each pitch in about a second "
                 "and survives.",
        "equations": [r"X_m[k]=\sum_{n=0}^{N-1}x[mH+n]\,w[n]\,e^{-2\pi i kn/N_\mathrm{FFT}},"
                      r"\quad w[n]=\tfrac12-\tfrac12\cos\tfrac{2\pi n}{N}",
                      r"W_m[k]=10\log_{10}P_m[k]-\operatorname{median}_{120\,\mathrm s}\big(10\log_{10}P[k]\big)"
                      r"-\operatorname{median}_k(\cdot)",
                      r"S_m[k]=W_m[k]-\max\!\big(0,\operatorname{median}_{|j-m|\le 50}W_j[k]\big)"],
        "numbers": [("recording length", f"{spec['duration']:.0f} s"), ("slices (columns)", f"{spec['t'].size:,}"),
                    ("pitch rows", f"{spec['f'].size:,} ({spec['f'][1] - spec['f'][0]:.3f} Hz apart)"),
                    ("UTC date given", CFG["date"])],
        "figures": [("overview.png", "The whole recording, plain (top) and with steady tones removed (bottom). Green "
                                     "boxes: detections kept as fly-overs; dotted grey: detections dropped. E1/E2: the "
                                     "two search fly-overs; H: hold-outs.")],
        "code": [func_src(A("audio.py"), "stft_power"), func_src(A("audio.py"), "whiten"),
                 func_src(A("audio.py"), "remove_steady")]})

    # 1 detection and picking
    kept = [v for v in verdicts.values() if v.startswith("KEEP")]
    steps.append({"title": "Find the fly-overs",
        "plain": "The detector looks for falling tones in 60 s windows. The picker then traces and fits each of the "
                 "strongest falling detections and keeps it if the fit looks like a plane: a small miss (at most 1 % "
                 "of the pitch), a plane-like speed (30–150 m/s) and distance (150 m–10 km). The strongest kept "
                 "fly-over and the strongest other one within 20 min become the search events; the rest are hold-outs.",
        "equations": [r"\text{keep if}\ \ \mathrm{rms}\le 0.01\,f_0,\quad 30\le v\le 150\ \mathrm{m/s},"
                      r"\quad 150\le d\le 10\,000\ \mathrm m"],
        "numbers": [("detections", len(boxes)), ("tried (strongest falling)", len(verdicts)), ("kept", len(kept)),
                    ("search fly-overs (s)", ", ".join(f"{e['fit']['t_cpa_rx']:.1f}" for e, _ in ev_full)),
                    ("hold-outs (s)", ", ".join(f"{t:.1f}" for t in common.HOLDOUT_S) or "none")],
        "figures": [],
        "code": [block_src(US / "pick_events.py", r"^def measure\(", r"^def candidate\(", 120),
                 block_src(US / "pick_events.py", r"# v2: the strongest fly-over", r"for k, e in enumerate\(search")]})

    # 2 fitting each fly-over
    figs = []
    for k, (e, tr) in enumerate(ev_full, 1):
        fig_event(spec, e, tr, f"E{k}: traced ridge and straight-pass fit", out / f"fig/E{k}.png")
        figs.append((f"E{k}.png", f"Search fly-over E{k}."))
    for k, (e, tr) in enumerate(hol_full, 1):
        fig_event(spec, e, tr, f"H{k} (hold-out)", out / f"fig/H{k}.png")
        figs.append((f"H{k}.png", f"Hold-out H{k}."))
    nums = []
    for k, (e, _) in enumerate(ev_full, 1):
        f = e["fit"]
        nums += [(f"E{k}: heard closest / f0", f"{f['t_cpa_rx']:.1f} s / {f['f0']:.2f} Hz"),
                 (f"E{k}: speed / distance / k=v²/d",
                  f"{f['v']:.1f} m/s / {f['d']:.0f} m / {f['v'] ** 2 / f['d']:.2f}"),
                 (f"E{k}: miss (rms)", f"{f['rms_hz']:.2f} Hz"),
                 (f"E{k}: search windows", f"v {e['constraints']['v_min']:.0f}-{e['constraints']['v_max']:.0f}, "
                                          f"k {e['constraints']['k_min']:.2f}-{e['constraints']['k_max']:.2f}")]
    steps.append({"title": "Measure each fly-over",
        "plain": "The bright ridge of each fly-over is traced (best falling path through the picture), then fitted "
                 "with a straight, steady pass. The flat ends give the speed, the steep middle gives speed² ÷ "
                 "distance, and the middle is when the plane was heard closest. The fits only set generous search "
                 "windows; the final scoring uses the planes' real paths.",
        "equations": [r"f_\mathrm{heard}=\frac{f_0}{1+\dot R/c},\qquad R=\sqrt{d^2+v^2\tau^2},"
                      r"\quad \dot R=\frac{v^2\tau}{R},\quad t_r=\tau+\frac{R}{c}",
                      r"v=c\,\frac{f_\mathrm{hi}-f_\mathrm{lo}}{f_\mathrm{hi}+f_\mathrm{lo}},"
                      r"\qquad \left.\frac{df}{dt}\right|_\mathrm{CPA}=-\frac{f_0}{c}\,\frac{v^2}{d}",
                      r"v\pm[\max(3\sigma_v,0.2v)+0.04v],\qquad k\pm[\max(3\sigma_k,0.08k)+0.04k]"],
        "numbers": nums, "figures": figs,
        "code": [func_src(A("audio.py"), "track_ridge"), func_src(A("physics.py"), "doppler_linear"),
                 func_src(A("physics.py"), "search_constraints")]})

    # 3 flight data
    steps.append({"title": "All flights that day",
        "plain": "Every aircraft adsb.lol recorded over the continental US that day is loaded; jets are set aside. "
                 "Each propeller plane's path is resampled every 4 s for the search.",
        "equations": [],
        "numbers": [("propeller/unknown flight pieces", num(r"(\d+) propeller/unknown flight pieces", L["pairs"], int)),
                    ("samples at 4 s", f"{num(r'pieces over the US, ([0-9]+) samples', L['pairs'], int, 0):,}"),
                    ("samples fast enough for E1", num(r"fast enough: (\d+) samples", L["pairs"], int)),
                    ("samples fast enough for E2", num(r"for E1, (\d+) \(", L["pairs"], int))],
        "figures": [], "code": [func_src(US / "common.py", "resample")]})

    # 4 pairing
    fig_pairs_map(P, Q, finals, answer, key, out / "fig/pairs.png")
    fig_geometry(R, best, out / "fig/geometry.png")
    steps.append({"title": "Pair flights and place the microphone",
        "plain": "At closest approach a plane is abeam of the microphone, so the microphone lies on the line through "
                 "the plane at right angles to its heading. For every plane that could be E1 and every plane heard the "
                 "measured gap later that could be E2, the two lines cross at the one possible spot. Nearly parallel "
                 "tracks never cross; their spot is a strip along the shared line, bounded by both curves' steepness.",
        "equations": [r"s=\frac{\mathbf g\cdot\mathbf u_B}{\mathbf n_A\cdot\mathbf u_B},"
                      r"\quad \mathbf o=s\,\mathbf n_A,\quad d=\sqrt{r^2+h^2}",
                      r"k_A=\frac{v_A^2}{d_A}\in[k_\min,k_\max]_\mathrm{E1},"
                      r"\quad k_B=\frac{v_B^2}{d_B}\in[k_\min,k_\max]_\mathrm{E2}",
                      r"\Big|\big(t_B+\tfrac{d_B}{c}\big)-\big(t_A+\tfrac{d_A}{c}\big)-\Delta\Big|\lt 12\ \mathrm s"],
        "numbers": [("measured gap Δ", f"{evs[1]['t_rec'] - evs[0]['t_rec']:.1f} s"),
                    ("sample pairs checked", f"{num(r'([0-9]+) nearby sample pairs', L['pairs'], int, 0):,}"),
                    ("flight pairs that fit", f"{len(P['lat']):,}"),
                    ("of which strips (near-parallel)", f"{int((P.get('strip', np.zeros(1)) > 0).sum()):,}")],
        "figures": [("pairs.png", "Where each candidate pair puts the microphone."),
                    ("geometry.png", "The best-scoring candidate in local kilometres: both planes' real tracks "
                                     "and the lines to the microphone at closest approach.")],
        "code": [block_src(US / "step2_pairs.py", r"# \(1\) tracks that cross", r"^    return a, b, na_", 70)]})

    # 4b (v3.1) the given clock, when the config has one
    clk = CFG.get("clock")
    if clk:
        kept = re.search(r"(\d+) of (\d+) consistent hypotheses start within ([\d.]+) s of the given clock",
                         L["holdout"])
        steps.append({"title": "Given start time",
            "plain": "This run was told when the recording started (the given start T0, within a tolerance τ). "
                     "Step 2 then pairs only planes heard at the fly-overs' own UTC moments, and keeps a pair only if "
                     "the clock it implies is the given one. Step 5 keeps only finalists whose refined start is within "
                     "τ + 4 s of T0. The start time itself is not shown in the reports.",
            "equations": [r"\Big|\,t_\mathrm{plane}+\frac{d}{c}-t_{E_k}-T_0\Big|"
                          r"\le\tau+t_{\mathrm{tol},k}+4\ \mathrm s",
                          r"\big|\,T_{0,\mathrm{finalist}}-T_0\big|\le\tau+4\ \mathrm s"],
            "numbers": [("start time", f"given, ± {clk['tol_s']:g} s"),
                        ("step 2: flight pairs kept", f"{len(P['lat']):,}"),
                        ("step 5: consistent hypotheses within the window",
                         f"{kept.group(1)} of {kept.group(2)}" if kept else "-"),
                        ("step 5: finalists checked", f"{len(finals)}")],
            "figures": [],
            "code": [block_src(US / "step2_pairs.py", r"if CLOCK:  ", r"idx = np.flatnonzero\(m\)", 12),
                     block_src(US / "step5_holdout.py", r"if CLOCK:  ", r"seen, n0 = set\(\), len\(hyps\)", 12)]})

    # 5 quiet check
    quiet = common.quiet_intervals(evs)
    fig_quiet(evs, quiet, out / "fig/quiet.png")
    steps.append({"title": "Quiet check",
        "plain": "The recording hears no plane between the two search fly-overs, except where something was detected. "
                 "So at the right spot no propeller plane passed within 3 km (a helicopter within 2.5 km) during those "
                 "quiet stretches. Each pair fixes the recording clock, so the check uses that pair's own clock.",
        "equations": [r"T_0=t_A+\frac{d_A}{c}-t_\mathrm{rec,E1},\qquad t_\mathrm{rec}=t+\frac{r}{c}-T_0",
                      r"\text{reject if } t_\mathrm{rec}\in\text{quiet and } r\le 3\ \mathrm{km}"],
        "numbers": [("quiet stretches (s)", ", ".join(f"{a:.0f}–{b:.0f}" for a, b in quiet) or "none"),
                    ("pairs passing", f"{len(Q['lat']):,} of {len(P['lat']):,}")],
        "figures": [("quiet.png", "Which parts of the recording count as quiet.")],
        "code": [func_src(US / "common.py", "quiet_intervals"),
                 block_src(US / "step3_quiet.py", r"for i, idx in near\(tree, mic",
                           r"keep = viol == 0")]})

    # 6 scoring
    m = re.search(r"best coarse score ([\d.]+)", L["score"]) if key else None
    tp = float(m.group(1)) if m else None
    fig_scores(Cz, finals, tp, out / "fig/scores.png")
    figs = [("scores.png", "Coarse audio score of every pair.")]
    runner = next((r for r in finals[1:] if (r["hex1"], r["hex2"]) != (best["hex1"], best["hex2"])), None)
    for k, (e, tr) in enumerate(ev_full):
        m1 = model_curve(R, best, k, evs[k])
        fig_event(spec, e, tr, f"E{k + 1} under the audio's #1 candidate", out / f"fig/score_E{k + 1}.png",
                  (m1[0], m1[1], f"#1 {best['flight1' if k == 0 else 'flight2']}: real-path curve"))
        figs.append((f"score_E{k + 1}.png", f"E{k + 1}: the curve the #1 candidate's real flight path makes "
                                            f"(cyan), over the traced ridge and the straight-pass fit."))
    steps.append({"title": "Score against the audio",
        "plain": "For each candidate spot the scorer computes, from each plane's real ADS-B path, the exact pitch the "
                 "microphone would have heard every second (sound travel time, turns and climbs included), and adds up "
                 "how bright the spectrogram is along both curves. Each pitch may shift ±8 %; both events share one "
                 "clock shift of a few seconds.",
        "equations": [r"\dot R_i=\frac{(\mathbf p_i-\mathbf o)\cdot\mathbf u_i}{\lVert\mathbf p_i-\mathbf o\rVert},"
                      r"\quad t_{r,i}=\tau_i+\frac{R_i}{c},\quad \mathrm{ratio}_i=\frac{1}{1+\dot R_i/c}",
                      r"E(\sigma,\delta)=\frac{1}{2N}\sum_i\sum_{h=1}^{2}"
                      r"\operatorname{clip}\big(W(t_i,\,h\sigma f_0\,\mathrm{ratio}(t_i+T_0+\delta)),0,30\big)",
                      r"\mathrm{score}=\max_\delta\big[\max_\sigma E_1+\max_\sigma E_2\big]"],
        "numbers": [("spots scored", f"{num(r'([0-9]+) spots', L['score'], int, 0):,}"),
                    ("#1", f"{best['flight1']} + {best['flight2']}: {best['total']:.2f}"),
                    ("#1 recording start", str(np.datetime64(int(round(best['rec_start_utc'])), 's')) + " UTC"),
                    ("runner-up",
                     f"{runner['flight1']} + {runner['flight2']}: {runner['total']:.2f}" if runner else "-"),
                    ("audio lead", f"{H['margin'] * 100:.1f} %")],
        "figures": figs,
        "code": [func_src(A("physics.py"), "doppler_from_track"), func_src(A("scoring.py"), "_event_scores"),
                 func_src(A("scoring.py"), "score_point")]})

    # 7 trace check
    rows = []
    for r in finals[:5]:
        for k, ev in enumerate(r["trace_check"]["events"]):
            rows.append((f"{r['flight1'].split('/')[2]}+{r['flight2'].split('/')[2]} E{k + 1}",
                         f"miss {ev['rms_hz']:.2f} Hz, allowed {max(4 * ev['ref_hz'], ev['ref_hz'] + 1):.2f} Hz: "
                         f"{'pass' if ev['ok'] else 'FAIL'}"))
    steps.append({"title": "Trace check",
        "plain": "A wrong curve can collect brightness by crossing clutter. So a candidate's real-path curve must also "
                 "follow the traced ridge points closely.",
        "equations": [r"\mathrm{robust\ rms}\big(f_\mathrm{model}(t_i)-f_i\big)"
                      r"\le\max\big(4\,r_\mathrm{fit},\ r_\mathrm{fit}+1\ \mathrm{Hz}\big)"],
        "numbers": rows, "figures": [], "code": [func_src(A("scoring.py"), "trace_check")]})

    # 8 hold-out and verdict
    luck = H.get("luck", {})
    q = luck.get("per_holdout", [])
    rows = [("verdict", H["verdict"])]
    if luck.get("per_flyover"):                          # v3: every fly-over some search held out
        tt = {f["name"]: f["t"] for f in H.get("flyovers", [])}
        rows += [(f"{n} at {tt.get(n, 0):.1f} s", f"luck rate {qq:.4f} ({luck['tries_per_flyover'][n]} tries), a "
                  f"confirmation is worth ln(1/q) = {np.log(1 / qq):.1f}") for n, qq in luck["per_flyover"].items()]
    else:
        rows += [(f"H{j + 1} at {t:.1f} s",
                  f"luck rate {q[j]:.4f}, a confirmation is worth ln(1/q) = {np.log(1 / q[j]):.1f}")
                 for j, t in enumerate(common.HOLDOUT_S) if j < len(q)]
    rows += [(f"#{i + 1} {r['flight1'].split('/')[2]} + {r['flight2'].split('/')[2]}",
              f"{r.get('holdout_confirmed', 0)} confirmed, evidence {r.get('holdout_evidence', 0):.1f}")
             for i, r in enumerate(finals)]
    shown = finals[fin_idx[0]] if fin_idx else max(finals, key=lambda r: r.get("holdout_evidence", 0))
    figs = [(f, c) for f, c, _ in fig_holdout_hits(spec, shown, hol_full, out / "fig")]
    steps.append({"title": "Hold-out check and verdict",
        "plain": "Fly-overs the search never used test each finalist. On that finalist's own clock, a real plane must "
                 "pass within 10 km at the hold-out's moment, and its real curve at that spot must run along the "
                 "hold-out's traced ridge. To know how often luck does that, every hold-out is checked again at 20 "
                 "wrong times at every finalist. A confirmation then counts by how rare it is: a flat trace that any "
                 "distant plane can match counts little, a real sweep counts a lot.",
        "equations": [r"\Big|\,t+\frac{r}{c}-T_0-t_\mathrm{hold}\Big|\le 15\ \mathrm s,\quad r\le 10\ \mathrm{km},"
                      r"\quad \mathrm{robust\ rms}\le\max(4r_\mathrm{fit},r_\mathrm{fit}+1)",
                      r"q_j=\frac{\text{confirmations at wrong times}+1}{\text{tries}+1},"
                      r"\qquad \mathrm{evidence}_i=\sum_{j\ \mathrm{confirmed}}\ln\frac{1}{q_j}",
                      (r"p_{\mathrm{luck},g}=\sum_{S\subseteq J_g:\ \sum_{j\in S}\ln(1/q_j)\ \ge\ E_g}"
                       r"\ \prod_{j\in S}q_j\prod_{j\in J_g\setminus S}(1-q_j),\qquad"
                       r"\mathbb E[\text{others}]=\sum_{g\ne g^*}P(p_{\mathrm{luck},g}\le p^*)\ \lt\ "
                       + f"{common.E_OTHERS_MAX:g}"
                       if "best_p_luck" in H else               # only v3.1 writes it; older records: the v2 rule
                       r"\mathbb E[\text{others reaching it}]=(N-1)\sum_{S:\ \sum_{j\in S}\ln(1/q_j)\ \ge\ E^*}"
                       r"\ \prod_{j\in S}q_j\prod_{j\notin S}(1-q_j)\ \lt\ " + f"{common.E_OTHERS_MAX:g}")],
        "numbers": rows, "figures": figs,
        "code": [func_src(US / "step5_holdout.py", "curve_fits"),
                 block_src(US / "step5_holdout.py", r"# luck per hold-out", r"# finalists of different searches", 40),
                 func_src(US / "step5_holdout.py", "p_luck")]})

    if key:
        g = lambda r: common.dist_m(key["lat"], key["lon"], r["lat"], r["lon"]) / 1000
        rows = [(f"#{i + 1} {r['flight1'].split('/')[2]} + {r['flight2'].split('/')[2]}",
                 f"{g(r):.2f} km from the truth") for i, r in enumerate(finals)]
        m = re.search(r"true pair .*?: (step 2 .*?)\n", L["score"])
        steps.append({"title": "Grading (answer key)",
            "plain": "Only after the verdict: how far each finalist is from the true spot, and where the true pair was "
                     "lost if it was.",
            "equations": [], "numbers": ([("true pair", m.group(1))] if m else []) + rows, "figures": [], "code": []})

    meta = {"title": f"Trace: {CFG['name']}",
            "query": html.escape(f"{CFG['name']} · UTC date {CFG['date']} · {CFG['rec_len']:.0f} s of audio"),
            "verdict": html.escape(H["verdict"]
                                   + (f" · answer {answer['lat']:.5f}, {answer['lon']:.5f}" if answer else ""))}
    if a.kc:                                 # v3.2: mode A's steps as they are, then the K/C run's
        kc = kc_read(a.kc)
        steps += kc_steps(kc, out, key)
        meta = kc_meta(kc, meta, H["verdict"])
    (out / "index.html").write_text(page(meta, steps).replace("{{MATHJAX}}", local_mathjax(out)))
    print(out / "index.html")


# ---------------------------------------------------------------- v3.2 modes K and C (--kc)
#
# With --kc FOLDER (run.sh, after each K/C run's verdict: $WALK_DATA/us/NAME/<mode>-<hash>/) the report is mode A's,
# unchanged (when mode A has a result: v3.2.1 runs its steps 2-5 only with WITH_A=1 or a start beyond an hour),
# followed by the K/C run's steps, read from that folder's files only (inputs.json, measure/measure_k.json,
# seeds_k.json, ranked_k.json, holdout.json for C, evidence_k.json, result_k.json). A file a
# run did not get to (it stopped partway) is shown as missing; nothing is recomputed. The given start is never
# printed: it is "given", and every other start is an offset from it (as mode A's "Given start time" step does).
# Without --kc none of this is reached: main() is v3.1.1's, line for line.

KC_FILES = {"inputs": "inputs.json", "measure": "measure/measure_k.json", "seeds": "seeds_k.json",
            "ranked": "ranked_k.json", "holdout": "holdout.json", "evidence": "evidence_k.json",
            "result": "result_k.json"}
KC_WRITER = {"measure": "kt_measure.py", "seeds": "kt_seed.py", "ranked": "kt_score.py", "holdout": "step5_holdout.py",
             "evidence": "kt_evidence.py", "result": "kt_verdict.py"}
KC_TABLE = [(1, "located, offset scan not flagged", "not run, not located, ambiguous, or the same answer",
             "located (given time), A noted if it ran"),
            (2, "located", "ran and located elsewhere", "conflict: given time suspect; both listed, nothing located"),
            (3, "not located or ambiguous (or nothing to test), offset scan not flagged", "anything",
             "A's verdict if A ran, else K/C's; K/C's noted"),
            (4, "offset scan flagged", "anything",
             "A's verdict if A ran, else not located: the given time is not supported; best offset X")]


def kc_read(folder):
    """A K/C run's saved files (KC_FILES; None for each one missing or unreadable), its mode ("K" or "C", from the
    files or the folder's name), the given start (epoch s, from inputs.json: used for offsets only, never printed),
    and "missing": the files not there, with the step that writes each."""
    folder = Path(folder)
    kc = {"folder": folder, "missing": []}
    for k, rel in KC_FILES.items():
        p = folder / rel
        try:
            kc[k] = common.read_json(p) if p.is_file() else None
        except (OSError, ValueError) as e:
            print(f"--kc: {p} unreadable ({e}): shown as missing")
            kc[k] = None
        if kc[k] is None:
            kc["missing"].append(rel)
    runs = [(kc.get(k) or {}).get("run") for k in ("result", "evidence", "ranked", "seeds")]
    kc["run"] = next((r for r in runs if r), None)
    m = (kc["run"] or {}).get("mode") or folder.name.split("-")[0]
    kc["mode"] = m if m in ("K", "C") else "K/C"
    other = {"K": ("holdout",), "C": ("measure", "seeds", "ranked")}.get(kc["mode"], ())   # the other mode's files
    kc["missing"] = [rel for rel in kc["missing"] if rel not in {KC_FILES[k] for k in other}]
    inp = kc["inputs"] or {}
    kc["start"] = float(inp["start_utc"]) if isinstance(inp.get("start_utc"), (int, float)) else None
    return kc


def kc_offset(kc, t):
    """A start (epoch s) as an offset from the given start: never the absolute time."""
    if t is None or kc["start"] is None:
        return "-"
    return f"{float(t) - kc['start']:+.1f} s from the given start"


def kc_n_shifts(ev):
    """The luck null's number of wrong times: evidence_k.json's own list when there is one, else the grid
    kt_evidence.shift_grid builds from settings.py's K_SHIFT_RANGE and K_SHIFT_STEP (2 x 26 = 52)."""
    if ev and ev.get("shifts"):
        return len(ev["shifts"])
    lo, hi = common.K_SHIFT_RANGE
    return 2 * int(round((hi - lo) / common.K_SHIFT_STEP))


def kc_heard_sentence(ev):
    """The evidence step's sentence on the heard/pass evidence, by evidence_k.json's "pass_test" (by_hand's
    kc_evidence_label): the heard test's sentence as before, the pass test's, or none used."""
    label = by_hand.kc_evidence_label(ev)
    if label == "no heard or pass evidence":
        return "This run used no heard or pass evidence."
    return f"Planes the {label} finds in the recording count as tests too."


def kc_text(s):
    """Free text from inputs.json (its "source", an alternative's "why") with every digit shown as #: the person who
    wrote it may have put the start time in it, and a report never shows the given start (choice: masking digits is
    the simplest rule that cannot leak a time; the words stay)."""
    return re.sub(r"[0-9]", "#", str(s))


def kc_label(label):
    """A window's label (modes.windows: "given", or "<offset> s (why)") with its why passed through kc_text."""
    label = str(label or "-")
    head, sep, why = label.partition(" (")
    return head + (sep + kc_text(why) if sep else "")


def kc_missing(kc, key):
    """A one-row note for a missing file: what writes it."""
    return [(KC_FILES[key], f"not written ({KC_WRITER.get(key, 'its step')} did not run or did not finish)")]


def kc_windows(kc):
    """The searched windows (describe()'s): label, offset from the given start, tolerance, searched."""
    run = kc["run"] or {}
    ws = run.get("windows")
    if ws is None:                                   # no run record yet: the windows the inputs name
        inp = kc["inputs"]
        if not inp:
            return []
        ws = [{"label": "given", "offset_s": 0.0, "tol_s": inp.get("tol_s"), "searched": True}]
        ws += [{"label": f"{float(x['offset_s']):+g} s" + (f" ({x['why']})" if x.get("why") else ""),
                "offset_s": x["offset_s"], "tol_s": x.get("tol_s", inp.get("tol_s")), "searched": True}
               for x in inp.get("alternatives", [])]
    return ws


def kc_tau(kc):
    """The given start's tolerance tau (inputs.json's tol_s), or None."""
    tol = (kc["inputs"] or {}).get("tol_s")
    return None if tol is None else float(tol)


def fig_kc_scan(scan, path):
    """The offset scan's evidence E(delta) at the best answer, the window K/C searched shaded. False without one."""
    if not scan or not scan.get("offsets") or not scan.get("score"):
        return False
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x, y = np.asarray(scan["offsets"], float), np.asarray(scan["score"], float)
    ins = float(scan.get("inside", 0.0))
    ax.axvspan(-ins, ins, color="#2a9d5c", alpha=.15, lw=0, label=f"searched window ±{ins:g} s")
    ax.plot(x, y, "-", color="#444", lw=1)
    ax.axvline(float(scan["best_offset"]), color="#fb8761", lw=1.2, ls="--",
               label=f"best {float(scan['best_offset']):+.0f} s")
    ax.set_xlabel("start moved by δ (s)")
    ax.set_ylabel("evidence E(δ) (nats)")
    if scan.get("p") is not None:                    # v3.2.1: the given window's rank among same-width windows
        ax.set_title(f"offset scan at the best answer: rank {scan['rank']} of {scan['n_windows']}, p = "
                     f"{float(scan['p']):.2f}" + (" FLAGGED" if scan.get("flagged") else ""))
    else:
        ax.set_title("offset scan at the best answer" + (": FLAGGED" if scan.get("flagged") else ""))
    ax.legend(fontsize=7, loc="upper left")
    fig.savefig(path)
    plt.close(fig)
    return True


def kc_flight(r):
    """A finalist's plane as mode A's report names its finalists (the label's third field)."""
    f = str(r.get("flight") or "")
    parts = f.split("/")
    return parts[2] if len(parts) > 2 else (f or "-")


def kc_steps(kc, out, key=None):
    """The K/C run's steps for the trace report (page()'s step dicts, plus "kc", the step's name, and "reads", the
    files it shows, relative to the K/C folder: slides.py builds its K/C slides from the same steps), from kc_read's
    files. Missing files are rows saying so; nothing here raises on a run that stopped partway. Figures are drawn
    into out/fig/."""
    M, steps, K = kc["mode"], [], US
    kmax, cmax, slack = common.K_MAX_TOL, common.C_MAX_TOL, common.CLOCK_SLACK   # settings.py, as the steps use them
    tau = kc_tau(kc)
    inp = kc["inputs"] or {}
    ws = kc_windows(kc)
    res, ev = kc["result"], kc["evidence"]

    # inputs
    rows = [("mode", f"{M} (τ up to {common.C_MAX_TOL:g} s: C, exact times too; K, parked since v3.3, ran only when "
                     f"the picker stopped short of two fly-overs, over the starts with τ ≤ {common.K_MAX_TOL:g} s)"),
            ("start time", f"given, ± {tau:g} s (τ)" if tau is not None else "given")]
    rows += [(f"window {kc_label(w['label'])}", f"offset {float(w['offset_s']):+g} s, ± {float(w['tol_s']):g} s"
              + ("" if w.get("searched", True) else ", not searched (off the ADS-B day)")) for w in ws]
    rows += [("region", "given (applied at the verdict; the best answer outside it is reported)"
              if inp.get("region") else "none"),
             ("source of the time", kc_text(inp["source"]) if inp.get("source") else "-"),
             ("files missing", ", ".join(kc["missing"]) or "none")]
    steps.append({"title": f"Mode {M}: what was given",
        "plain": "v3.2: this run was also told when the recording started, within a tolerance τ, and possibly other "
                 "starts it may be (alternatives, as offsets from the given one). A given time is a hypothesis to "
                 "test, never a fact: the rest of the recording is held out as evidence, the evidence is scanned "
                 "over nearby starts, and mode A is read alongside when it ran (v3.2.1: with WITH_A=1, or a start "
                 "beyond an hour). Every start up to an hour is searched by mode C's pair search. Mode K, the "
                 "fallback until v3.3 when the picker kept fewer than two fly-overs, is parked (PARKED_MODE_K.md); "
                 "this report still reads a K folder made before v3.3. The given start itself is not shown in the "
                 "reports.",
        "equations": [rf"\tau\le {cmax:g}\ \mathrm s\Rightarrow C"
                      + (rf";\qquad\text{{(before v3.3) picker stops}}\ \wedge\ \tau\le {kmax:g}\ \mathrm s"
                         r"\Rightarrow K" if M == "K" else "")],
        "numbers": rows, "figures": [],
        "code": [func_src(K / "modes.py", "mode_of"), func_src(K / "modes.py", "windows")],
        "kc": "inputs", "reads": ["inputs.json", "result_k.json (run)"]})

    if M == "K":
        # measurement
        ms = kc["measure"]
        rows = kc_missing(kc, "measure") if ms is None else []
        if ms is not None and ms.get("rows") is None:
            rows.append(("measurement", ms.get("note") or "no boxes: the picker's own measurement is used"))
        for r in (ms or {}).get("rows") or []:
            f = r.get("fit")
            what = (f"heard closest {f['t_cpa_rx']:.1f} s, {f['v']:.0f} m/s, {f['d']:.0f} m, "
                    f"{r.get('points', 0)} points" if f else (r.get("error") or "no fit"))
            rows.append((f"{r['tag']} [{r['status']}]", what + (f"; replaced by {r['replaced_by']}"
                                                                 if r.get("replaced_by") else "")))
        for j in (ms or {}).get("joins") or []:
            nums = (f"gap {j['gap_s']:.1f} s, rise {j['rise_hz']:+.1f} Hz (≤ {j['rise_tol_hz']:.1f}), jump "
                    f"{j['jump_hz']:.1f} Hz (≤ {j['jump_max_hz']:.1f})" if "gap_s" in j else "")
            if "u_end" in j:
                nums += (f", u {j['u_end']:+.2f}..{j['u_start']:+.2f} (|u| ≤ {common.K_MERGE_U:g}), fall "
                         f"{j['fall'] * 100:.1f} % (≤ {j['fall_max'] * 100:.1f} %)")
            rows.append((f"join {j['after']} → {j['piece']}", ("yes" if j["joined"] else "no") + (f": {nums}" if nums
                         else "") + ("" if j["joined"] else f"; {'; '.join(j.get('why', []))}")))
        for m in (ms or {}).get("merges") or []:
            rows.append((f"merged {m['tag']}", "used" if m["used"] else f"not used ({'; '.join(m['why'])})"))
        steps.append({"title": "Mode K: measure every falling detection again",
            "plain": "K re-traces every falling box on the plain spectrogram (the steady-tone view removes a pass's "
                     "slow ends) and fits it. Pieces of one pass split across its closest approach are joined in "
                     "time order when the gap is where window smear or gating predicts a hole: the next piece starts "
                     "no higher than the last one ended (within the detector's rise tolerance), the jump fits the "
                     "detector's own jump rule, both ends of the gap lie near closest approach, and the joined pass "
                     "falls no more than a plane at the top of afg's speed window can.",
            "equations": [rf"f_b-f_a\le\max({common.K_MERGE_RISE_HZ:g}\ \mathrm{{Hz}},\ {common.K_MERGE_RISE_REL:g}"
                          rf"\,f_a),\qquad |f_a-f_b|\le {common.K_MERGE_JUMP_HZ_S:g}\,\Delta t+"
                          rf"{common.K_MERGE_JUMP_HZ:g}\ \mathrm{{Hz}}",
                          r"u=\frac{v\,(t-t_\mathrm{CPA})}{d},\ |u_\mathrm{end}|,|u_\mathrm{start}|\le "
                          + f"{common.K_MERGE_U:g}"
                          + r",\qquad \frac{f_\mathrm{first}-f_\mathrm{last}}{f_\mathrm{first}}\le"
                            r"\frac{2v_\max}{c+v_\max}"],
            "numbers": rows, "figures": [],
            "code": [func_src(K / "pieces.py", "join_check"), func_src(K / "pieces.py", "chains")],
            "kc": "measure", "reads": [KC_FILES["measure"]]})

        # seeds and patches
        sd = kc["seeds"]
        rows = kc_missing(kc, "seeds") if sd is None else []
        for f in (sd or {}).get("fits", []):
            fi = f["fit"]
            rows.append((f"{f['name']} ({f.get('source', '-')})",
                         f"heard closest {fi['t_cpa_rx']:.1f} s, {fi['v']:.0f} m/s, {fi['d']:.0f} m, residual "
                         f"{fi['rms_hz'] / fi['f0'] * 100:.2f} %, n_eff {fi.get('n_eff', float('nan')):.1f}; "
                         + ("seed" if f.get("seed", True) else f"hold-out only ({', '.join(f.get('seed_why', []))})")
                         + f"; group {f.get('group', '-')}"))
        for d in (sd or {}).get("dropped", []):
            rows.append((f"{d['tag']}", f"not used ({', '.join(d.get('why', []))})"))
        if sd is not None:
            rows.append(("hold-out groups", "; ".join("+".join(g) for g in sd.get("groups", [])) or "none"))
        for x in (sd or {}).get("seeds", []):
            ha = x.get("half_along_m")
            rows.append((f"seed {x['seed']}, window {kc_label(x['window'])}",
                         f"{x['pieces']:,} pieces airborne, {x['planes']:,} planes in the fit's windows, "
                         f"{x['patches']:,} patches, {x['spots']:,} spots"
                         + (f" ({x['spots_outside_region']:,} outside the region)" if inp.get("region") else "")
                         + (f"; half-length along the track {ha[0]:.0f}-{ha[1]:.0f} m (t_tol {x['t_tol_s']:.1f} s)"
                            if ha else "")))
        if sd is not None:
            rows.append(("spots in all", f"{int(sd.get('spots', 0)):,}"))
        steps.append({"title": "Mode K: seeds and patches",
            "plain": "A known start removes the clock, so one fly-over is a search on its own. For every usable fit "
                     "and every searched window, each propeller plane heard at the fit's moment (± the window and "
                     "the fit's timing) with a speed and nominal distance inside the fit's windows puts the "
                     "microphone in two patches, left and right of its track, abeam the plane at every distance the "
                     f"fit allows. Fits heard within {common.K_GROUP_GAP:g} s of each other are one hold-out group.",
            "equations": [r"\Big|\,t_\mathrm{plane}+\frac{d}{c}-t_\mathrm{fit}-T_0\Big|\le\tau+t_\mathrm{tol}+"
                          + f"{common.CLOCK_SLACK:g}" + r"\ \mathrm s,\qquad r=\sqrt{d^2-h_\mathrm{agl}^2}",
                          r"d\in\Big[\max\big(\tfrac{v^2}{k_\max},d_\min\big),\ \min\big(\tfrac{v^2}{k_\min},d_\max"
                          r"\big)\Big],\qquad \text{along: }\pm v\,(\tau+t_\mathrm{tol})"],
            "numbers": rows, "figures": [],
            "code": [func_src(K / "parked/mode_k/kt_seed.py", "seed_patches")], "kc": "seeds",
            "reads": [KC_FILES["seeds"]]})

        # scoring
        rk = kc["ranked"]
        rows = kc_missing(kc, "ranked") if rk is None else []
        for x in (rk or {}).get("seeds", []):
            if x.get("seed_refused"):
                rows.append((f"seed {x['seed']}", f"not a seed ({', '.join(x['seed_refused'])}): hold-out only"))
                continue
            rows.append((f"seed {x['seed']}", f"{x.get('spots', 0):,} spots, {x.get('coarse_scored', 0):,} scored "
                         f"inside the clock, fine pass on {x.get('fine_planes', 0):,} planes, "
                         f"{x.get('hypotheses', 0):,} hypotheses, {x.get('finalists', 0)} finalists "
                         f"({x.get('not_trace_consistent', 0)} fail the trace check)"))
        fins = sorted((rk or {}).get("finalists", []), key=lambda r: -r["total"])
        rows += [(f"#{i + 1} {kc_flight(r)} (seed {r.get('seed')})",
                  f"score {r['total']:.2f}, start {r.get('clock_offset_s', 0.0):+.1f} s from window "
                  f"{kc_label(r.get('window'))}, pitch ×{(r.get('scales') or [1.0])[0]:.3f}"
                  + ("" if r.get("in_region", True) else ", outside the region")) for i, r in enumerate(fins[:10])]
        if len(fins) > 10:
            rows.append((f"{len(fins) - 10} more finalists", "-"))
        steps.append({"title": "Mode K: score the patches against the audio",
            "plain": "Each seed's patches are scored as step 4 scores a pair, with one event (the seed) and the given "
                     "clock: every start the scorer tries lies inside its window. Planes are refined in batches by "
                     "coarse rank until a batch gives no finalist. A finalist's real-path curve must also follow the "
                     "seed's traced ridge (afg's trace check).",
            "equations": [r"\mathrm{score}=\max_{|\delta|\le\tau+" + f"{common.CLOCK_SLACK:g}"
                          + r"}\ \max_\sigma E(\sigma,\delta),\qquad \mathrm{robust\ rms}\le"
                            r"\max(4r_\mathrm{fit},r_\mathrm{fit}+1)"],
            "numbers": rows, "figures": [],
            "code": [func_src(K / "parked/mode_k/kt_score.py", "score_seed"),
                     func_src(K / "parked/mode_k/kt_score.py", "fine_in_batches")],
            "kc": "score", "reads": [KC_FILES["ranked"]]})
    else:
        hd = kc["holdout"]
        rows = kc_missing(kc, "holdout") if hd is None else []
        if hd is not None:
            rows += [("finalists (v3.1.1's pair search over the windows)", f"{len(hd.get('candidates', []))}"),
                     ("v3.1.1's rule on them (unchecked: not the verdict)", hd.get("verdict", "-"))]
            rows += [(f"#{i + 1} {r['flight1'].split('/')[2]} + {r['flight2'].split('/')[2]}",
                      f"score {r['total']:.2f}, start {kc_offset(kc, r.get('rec_start_utc'))}")
                     for i, r in enumerate(hd.get("candidates", [])[:10]) if "flight1" in r and "flight2" in r]
        steps.append({"title": "Mode C: the pair search over the clock windows",
            "plain": "C runs v3.1's two-fly-over pair search with the clock filter, over the union of the windows, "
                     f"and passes the clock into step 4 with tolerance τ + {slack:g} s. Its step 5 verdict is v3.1.1's "
                     "rule and is not the K/C verdict: the evidence below replaces it.",
            "equations": [r"\Big|\,t_\mathrm{plane}+\frac{d}{c}-t_{E_k}-T_{0,w}\Big|\le\tau_w+t_{\mathrm{tol},k}+"
                          + f"{slack:g}" + r"\ "
                          r"\mathrm s\ \text{for some window } w"],
            "numbers": rows, "figures": [],
            "code": [func_src(K / "modes.py", "pair_in_windows")], "kc": "pairs", "reads": [KC_FILES["holdout"]]})

    # evidence
    rows = kc_missing(kc, "evidence") if ev is None else []
    if ev is not None:
        gs = ev.get("groups", [])
        nsh = ev.get("group_shifts", [])
        qp = {int(k): v for k, v in (ev.get("q_pool") or {}).items()}
        rows += [(f"group {g}: {'+'.join(m)}", f"{nsh[g] if g < len(nsh) else '-'} wrong times, pooled q "
                  + (f"{qp[g]:.4f}" if g in qp else "-")) for g, m in enumerate(gs)]
        a = ev["answers"][ev["best"]] if ev.get("best") is not None else None
        label = by_hand.kc_evidence_label(ev)          # v3.2 PR-5f: heard test, pass test or neither
        if a is not None:
            sub = (a.get("subs") or [a])[int(a.get("best_sub", 0))]
            rows.append(("best answer", f"{a['lat']:.5f}, {a['lon']:.5f}; {len(a['members'])} finalist(s), window "
                         f"{kc_label(a.get('window'))}, start {kc_offset(kc, a.get('rec_start_utc'))}"))
            name = lambda x: ("+".join(gs[int(x["group"])]) if x.get("group") is not None and int(x["group"]) < len(gs)
                              else ("heard" if label == "heard test" else "pass test") + ", airframe row "
                              + ", ".join(str(r) for r in x.get("rows", [])))
            rows += [(f"  item {j + 1}: {name(x)}", f"q {x['q']:.4f}, worth {np.log(1 / max(x['q'], 1e-9)):.2f}, "
                      + ("confirmed" if x["conf"] else "not confirmed")) for j, x in enumerate(sub["items"])]
            rows += [("evidence / p_luck", f"{a['evidence']:.2f} / {a['p_luck']:.4g}"
                      + (f" ({len(a['subs'])} seed groups; best one {a['p_luck_best_sub']:.4g})"
                         if len(a.get("subs") or []) > 1 else "")),
                     ({"heard test": "heard passes confirmed / unheard aircraft",
                       "pass test": "found passes confirmed / unheard aircraft (pass test)"}.get(
                          label, "heard or pass evidence: none / unheard aircraft"),
                      f"{a.get('heard_confirmed', 0)} / {len(a.get('unheard', []))}")]
        rows += [("answers", f"{len(ev.get('answers', []))} ({sum(x['evidence'] > 0 for x in ev.get('answers', []))} "
                             "confirm something)"),
                 ("best p_luck", f"{ev['best_p_luck']:.4g}"),
                 ("E[others]", f"{ev['e_others']:.3f} (over confirming answers only: "
                               f"{ev.get('e_others_confirming', 0.0):.3f})"),
                 (f"mode {M}'s own verdict", ev.get("verdict", "-"))]
        am = ev.get("audio_margin") or {}
        if am.get("top") is not None:
            rows.append(("audio margin (reported only)", f"top {am['top'] * 100:.1f} %"))
    steps.append({"title": f"Mode {M}: hold-out evidence and luck",
        "plain": "Every fit the search did not use for a finalist tests it, as step 5 tests: a real plane within "
                 f"{common.HOLD_R / 1000:g} km heard at the fit's moment, whose real curve runs along the fit's ridge. "
                 f"Fits heard within {common.K_GROUP_GAP:g} s of each other are one test, and the whole group moves "
                 f"together to {kc_n_shifts(ev)} wrong times to price luck (fewer when a moved group would land on "
                 "another group's fly-over). A "
                 "finalist's luck rate is the larger of the pooled rate and its own, so a busy spot cannot borrow a "
                 "quiet spot's. " + kc_heard_sentence(ev) + " p_luck, the chance "
                 "that luck alone gives an answer at least its evidence, is exact (a dynamic program over the "
                 "evidence sums).",
        "equations": [r"q_\mathrm{own}=\frac{\text{lucky shifts}+1}{\text{shifts}+1},\quad q_\mathrm{pool}="
                      r"\frac{\sum\text{lucky}+1}{\sum\text{shifts}+1},\quad q=\max(q_\mathrm{pool},q_\mathrm{own})",
                      r"E=\sum_{j\ \mathrm{confirmed}}\ln\frac1{q_j},\qquad p_\mathrm{luck}=P\Big(\sum_{j\ "
                      r"\mathrm{lucky}}\ln\frac1{q_j}\ge E\Big)",
                      r"\mathbb E[\text{others}]=\sum_{a\ne a^*}P\big(p_{\mathrm{luck},a}\le p^*\big)\lt "
                      + f"{common.KC_E_OTHERS_MAX:g}"],
        "numbers": rows, "figures": [],
        "code": [func_src(K / "kt_evidence.py", "luck_q"), func_src(K / "kt_evidence.py", "luck_dist"),
                 func_src(K / "kt_evidence.py", "p_luck_dp"), func_src(K / "kt_evidence.py", "answer_p"),
                 func_src(K / "kt_evidence.py", "verdict_of")], "kc": "evidence", "reads": [KC_FILES["evidence"]]})

    # offset scan
    scan = (ev or {}).get("scan") or (res or {}).get("scan")
    rows = [("offset scan", "not run (no best answer, or kt_evidence.py did not finish)")] if not scan else [
        ("range", f"±{float(scan.get('tau', 0)) + float(scan.get('pad', 0)):g} s around the given start"),
        ("best offset", f"{float(scan['best_offset']):+.0f} s"),
        ("given window / best other window", f"{float(scan['best_in']):.2f} / {float(scan['best_out']):.2f} "
                                             f"(given window: ±{float(scan.get('inside', 0)):g} s)")]
    if scan and scan.get("p") is not None:
        rows += [("windows", f"{scan['n_windows']} of {scan['window_points']} offsets each, step "
                             f"{float(scan['step']):.2f} s"),
                 ("rank of the given window", f"{scan['rank']} of {scan['n_windows']}: p = {float(scan['p']):.3f} "
                                              f"(flagged above {float(scan.get('p_max', common.KC_SCAN_P_MAX)):g})")]
    if scan:
        rows += [("flagged", "yes: the given time does no better than other times here" if scan.get("flagged")
                  else "no")]
    for sc in (ev or {}).get("scans", [])[1:]:       # v3.2.1: the next best answers' scans
        rows += [(f"answer {sc.get('answer')} (p_luck {float(sc.get('p_luck', 1.0)):.3g})",
                  f"rank {sc.get('rank')} of {sc.get('n_windows')}, p = {float(sc.get('p', 1.0)):.3f}"
                  + (", flagged" if sc.get("flagged") else ", supported"))]
    figs = [("kc_scan.png", "Evidence at the best answer with the start moved by δ.")] \
        if scan and fig_kc_scan(scan, out / "fig" / "kc_scan.png") else []
    steps.append({"title": f"Mode {M}: offset scan",
        "plain": f"At the best answers (up to {common.KC_SCAN_TOP}), every test is scored again with the start moved "
                 f"out to ±{common.KC_SCAN_REACH:g} s, with no time gate. The window the search used (the given start "
                 "± (τ + slack)) is ranked by its best evidence against windows of the same width at other starts: "
                 "a given time that does no better than a typical other time is flagged. It counts against the given "
                 "time when it is flagged at a located answer, or at every answer scanned.",
        "equations": [r"E(\delta)=\sum_{j\ \text{confirmed at}\ T_0+\delta}\ln\frac1{q_j},\qquad "
                      r"p=\frac{1+\#\{w:\max_{\delta\in w}E\ge\max_{|\delta|\le\tau+" + f"{slack:g}" + r"}E\}}"
                      r"{n_w+1},\qquad\text{flagged if}\ p\gt" + f"{common.KC_SCAN_P_MAX:g}"],
        "numbers": rows, "figures": figs, "code": [func_src(K / "kt_evidence.py", "offset_scan")], "kc": "scan",
        "reads": [KC_FILES["evidence"]]})

    # verdict, with mode A alongside
    rows = kc_missing(kc, "result") if res is None else []
    if res is not None:
        ma = res.get("mode_a") or {}
        rows += [(f"row {n}" + (" ←" if res.get("row") == n else ""), f"{M}: {k}; A: {a_}; reported: {r}")
                 for n, k, a_, r in KC_TABLE]
        ka = res.get("kc_answer")
        rows += [(f"mode {M}'s own verdict", res.get("kc_verdict", "-")),
                 (f"mode {M}'s best answer", "-" if not ka else
                  f"{ka['lat']:.5f}, {ka['lon']:.5f}; start {kc_offset(kc, ka.get('rec_start_utc'))}, window "
                  f"{kc_label(ka.get('window'))}, p_luck {ka['p_luck']:.4g}"),
                 ("mode A", ma.get("verdict", "-") + ("" if not ma.get("answer") else
                                                     f": {ma['answer']['lat']:.5f}, {ma['answer']['lon']:.5f}"))]
        d = res.get("whole_day")
        if d:
            rows.append(("against the whole day (sound)",
                         f"{d['better']} of the day's {d['pairs_day']} pairs of flights sound as good; {d['pairs']} "
                         f"pairs at the given time: {d['expected']:.2g} expected by luck"))
        cf = res.get("conflict")
        if cf:
            rows.append(("K/C vs A", f"{cf['distance_m'] / 1000:.2f} km apart, starts {cf['start_diff_s']:+.0f} s "
                                     f"apart: " + ("conflict" if cf["conflict"] else "the same answer")))
        am = res.get("audio_margin") or {}
        if am.get("given") is not None:
            rows.append(("audio margin (reported only)", f"{am['given'] * 100:.1f} %"))
        if res.get("best_outside_region"):
            b = res["best_outside_region"]
            rows.append(("best answer outside the region", f"{b['lat']:.5f}, {b['lon']:.5f}, p_luck {b['p_luck']:.4g}"))
        rows.append(("VERDICT", f"({M}) {res.get('verdict', '-')}"))
        if key and ka:
            g_km = common.dist_m(key["lat"], key["lon"], ka["lat"], ka["lon"]) / 1000
            rows.append(("graded (answer key)", f"mode {M}'s best answer is {g_km:.2f} km from the truth"))
    steps.append({"title": f"Mode {M}: verdict, with mode A alongside",
        "plain": "The K/C answer is reported only if its own verdict is located (one best answer, E[others] below "
                 f"{common.KC_E_OTHERS_MAX:g}, no unheard airframe at it: mode A's bar) or its sound fits better than "
                 "luck would at the given time (compared with the whole day's pairs), the offset scan agrees, and "
                 f"mode A, when it ran, did not locate somewhere else (more than {common.KC_CONFLICT_KM:g} km away, "
                 f"or a start further than τ + {slack:g} s off). "
                 "Otherwise mode A's verdict stands when it ran, else the K/C run's own, with the K/C result noted. "
                 "A rejected time is never combined with other evidence.",
        "equations": [r"\text{located (given time)}\iff(\text{own verdict located}\ \vee\ \text{by sound})\ \wedge\ "
                      r"\neg\text{scan flagged}\ \wedge\ \neg\text{conflict with A}"],
        "numbers": rows, "figures": [], "code": [func_src(K / "kt_verdict.py", "decide"),
                                                func_src(K / "whole_day.py", "compare")], "kc": "verdict",
        "reads": [KC_FILES["result"]]})
    return steps


def kc_meta(kc, meta, a_verdict):
    """The header of a report with the K/C section: its mode in the title, the K/C verdict beside mode A's."""
    res = kc["result"]
    v = f"VERDICT ({kc['mode']}): {res['verdict']}" if res else f"mode {kc['mode']}: no verdict (result_k.json missing)"
    return dict(meta, title=f"{meta['title']} · mode {kc['mode']}",
                verdict=html.escape(f"{v} · mode A: {a_verdict}"))


def kc_a_verdict(L, kc):
    """Mode A's verdict line when its report cannot be built: the picker's stop (common.py read mode K's base config:
    there is no config.json), else its step 5 log's, else the K/C result's (v3.2.1: "mode A not run ..." when run.sh
    skipped its steps 2-5, kt_verdict.A_NOT_RUN)."""
    if common.RUN is not None:
        why = "the search needs two fly-overs" if "the search needs two" in L["pick"] else "no config.json"
        return f"mode A stopped at the picker ({why}): no mode A result"
    v = next((ln for ln in L["holdout"].splitlines() if ln.startswith("VERDICT")), "")
    if v:
        return v
    if kc["result"] and (kc["result"].get("mode_a") or {}).get("verdict"):
        return kc["result"]["mode_a"]["verdict"]
    return "mode A has no result (not run: run.sh's WITH_A=1 runs its steps 2-5)"


def kc_without_a(a, out, L):
    """--kc when mode A has no report to show (it stopped at the picker, so common.py read mode K's base config, or it
    wrote no holdout.json: v3.2.1 skips its steps 2-5 unless WITH_A=1): a report of the K/C section alone, after one
    step with mode A's verdict. Returns True when it wrote that report; False when mode A's report is there to be
    followed by the K/C section."""
    if common.RUN is None and (WORK / "holdout.json").exists():
        return False
    kc = kc_read(a.kc)
    av = kc_a_verdict(L, kc)
    key = read_key(a.key)
    steps = [{"title": "Mode A", "plain": "Mode A (no time given, v3.1.1) has no report for this run, so this report "
                                         "is the K/C run's alone.", "equations": [],
              "numbers": [("mode A", av)], "figures": [], "code": []}]
    steps += kc_steps(kc, out, key)
    meta = {"title": f"Trace: {CFG['name']}",
            "query": html.escape(f"{CFG['name']} · UTC date {CFG['date']} · {float(CFG['rec_len']):.0f} s of audio")}
    meta = kc_meta(kc, dict(meta, verdict=""), av)
    (out / "index.html").write_text(page(meta, steps).replace("{{MATHJAX}}", local_mathjax(out)))
    print(out / "index.html")
    return True


TEMPLATE = r"""<title>{{TITLE}}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
/* Layout: step list on the left, one step at a time on the right; prev/next and arrow keys move. */
:root { --bg: #f7f7fa; --fg: #1c1b24; --muted: #5d5a6e; --rule: #dedce8; --panel: #ffffff; --accent: #b4401f;
  --code: #f0eff5; --font-ui: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, Menlo, Consolas, monospace; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg: #121118; --fg: #e9e7f0; --muted: #a29fb3;
  --rule: #2c2a38; --panel: #1a1922; --accent: #fb8761; --code: #201f2b; color-scheme: dark; } }
:root[data-theme="dark"] { --bg: #121118; --fg: #e9e7f0; --muted: #a29fb3; --rule: #2c2a38; --panel: #1a1922;
  --accent: #fb8761; --code: #201f2b; color-scheme: dark; }
body { background: var(--bg); color: var(--fg); font-family: var(--font-ui); font-size: 15px; line-height: 1.55; }
.wrap { max-width: 1250px; margin: 0 auto; padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 20px 40px; }
header h1 { margin: 0; font-size: 1.4rem; font-weight: 600; }
header p { margin: 4px 0 0; color: var(--muted); }
.verdict { margin-top: 6px; font-family: var(--font-mono); font-size: 13px; color: var(--accent); }
.grid { display: grid; grid-template-columns: 15rem minmax(0, 1fr); gap: 20px; margin-top: 18px; }
@media (max-width: 820px) { .grid { grid-template-columns: minmax(0, 1fr); } }
nav ol { list-style: none; margin: 0; padding: 0; display: grid; gap: 4px; position: sticky;
  top: env(safe-area-inset-top, 0px); }
nav button { width: 100%; text-align: left; font: inherit; color: var(--fg); background: transparent;
  border: 1px solid transparent;
  border-radius: 6px; padding: 6px 8px; cursor: pointer; }
nav button:hover { border-color: var(--rule); }
nav button[aria-current="step"] { background: var(--panel); border-color: var(--accent); }
.n { display: inline-block; min-width: 1.6em; color: var(--accent); font-variant-numeric: tabular-nums; }
main { min-width: 0; }
.step { background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; padding: 16px 18px; }
.step h2 { margin: 0 0 6px; font-size: 1.2rem; font-weight: 600; }
.step h3 { margin: 18px 0 6px; font-size: .78rem; letter-spacing: .08em; text-transform: uppercase;
  color: var(--muted); }
.plain { max-width: 75ch; margin: 0; }
.eq { overflow-x: auto; }
.tw { overflow-x: auto; }
table { border-collapse: collapse; font-size: 13.5px; }
td { padding: 4px 14px 4px 0; border-bottom: 1px solid var(--rule); vertical-align: top; }
td.v { font-family: var(--font-mono); font-size: 12.5px; }
figure { margin: 14px 0; }
figure img { max-width: 100%; border: 1px solid var(--rule); border-radius: 4px; background: #fff; }
figcaption { color: var(--muted); font-size: 13px; margin-top: 4px; max-width: 80ch; }
details { margin: 6px 0; } summary { cursor: pointer; }
summary code, pre { font-family: var(--font-mono); font-size: 12px; }
pre { background: var(--code); border-radius: 6px; padding: 10px 12px; overflow-x: auto; max-height: 30rem; }
.pager { display: flex; justify-content: space-between; gap: 8px; margin-top: 12px; }
.pager button { font: inherit; color: var(--fg); background: var(--panel); border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 6px 14px; cursor: pointer; }
.pager button:disabled { opacity: .4; cursor: default; }
button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
</style>
<div class="wrap">
<header><h1>{{TITLE}}</h1><p>{{QUERY}}</p><p class="verdict">{{VERDICT}}</p></header>
<div class="grid">
<nav aria-label="Steps"><ol>{{NAV}}</ol></nav>
<main>{{BODY}}
<div class="pager"><button type="button" id="prev">← Previous step</button>
<button type="button" id="next">Next step →</button></div>
</main></div></div>
<script>
window.MathJax = { tex: { inlineMath: [["\\(", "\\)"]] }, svg: { fontCache: "global" } };
(() => {
  const steps = [...document.querySelectorAll(".step")], navs = [...document.querySelectorAll("nav button")];
  let cur = 0;
  function show(i) {
    cur = Math.max(0, Math.min(steps.length - 1, i));
    steps.forEach((s, k) => { s.hidden = k !== cur; });
    navs.forEach((b, k) => {
      if (k === cur) b.setAttribute("aria-current", "step");
      else b.removeAttribute("aria-current");
    });
    document.getElementById("prev").disabled = cur === 0;
    document.getElementById("next").disabled = cur === steps.length - 1;
  }
  navs.forEach((b) => b.addEventListener("click", () => show(+b.dataset.i)));
  document.getElementById("prev").addEventListener("click", () => show(cur - 1));
  document.getElementById("next").addEventListener("click", () => show(cur + 1));
  document.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") show(cur + 1);
    if (e.key === "ArrowLeft") show(cur - 1);
  });
  show(0);
})();
</script>
<script src="{{MATHJAX}}"></script>
"""

if __name__ == "__main__":
    main()
