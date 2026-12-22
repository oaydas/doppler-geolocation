"""v3.2 PR-3: the picker's module-level functions behave as v3.1's closures in main() did, on synthetic fits.

The reference below is v3.1's code (pick_events.py at dev/diagnostics, PR-2), copied with only the closure variables
made arguments: the keep rule with its 160 m/s cut, same_pass, the keep loop and the touching-box merge. Each test
runs both on the same seeded boxes and fits and compares the kept fits (by identity), the printed lines, the drop
reasons and the replaced parts. The one allowed difference is the V_MAX cut: a fit at 150-160 m/s, which afg already
flags implausible, now also lists its speed (and stays dropped).
"""
import contextlib
import inspect
import io
import json

import numpy as np
import pick_events as pe
import pytest

from afg import physics

# ---- v3.1's code (reference) ----------------------------------------------------------------------------------

def ref_why(e, n, v_cut=160):
    """v3.1's keep rule; v_cut=150 is the same rule with PR-3's one change (V_MAX for 160)."""
    f = e["fit"]
    why = []
    if e.get("implausible"):
        why.append("implausible")
    if f["rms_hz"] > 0.01 * f["f0"]:
        why.append(f"residual {f['rms_hz'] / f['f0'] * 100:.1f} %")
    if not 30 <= f["v"] <= v_cut:
        why.append(f"speed {f['v']:.0f} m/s")
    if not 150 <= f["d"] <= 10000.0:
        why.append(f"distance {f['d']:.0f} m")
    if n < 25:
        why.append(f"{n} points")
    return why


def ref_same_pass(f, others):
    return any(abs(f["t_cpa_rx"] - k["fit"]["t_cpa_rx"]) < 8.0 and
               abs(f["v"] - k["fit"]["v"]) <= 0.25 * max(f["v"], k["fit"]["v"]) for k in others)


def ref_show(b, e, why):
    f = e["fit"]
    print(f"  {b['tag']} box {b['core_t0']:.0f}-{b['core_t1']:.0f} s, z {b['score_z']:.0f}: heard closest "
          f"{f['t_cpa_rx']:.1f} s, {f['v']:.0f} m/s, {f['d']:.0f} m, f0 {f['f0']:.1f} Hz, residual "
          f"{f['rms_hz']:.2f} Hz -> {'KEEP' if not why else 'drop (' + ', '.join(why) + ')'}")


def ref_pick(falling, measure, replaced_by):
    """v3.1's keep loop and merge loop, as they ran in main() (measure: the closure; replaced_by: PR-2's dict)."""
    kept = []
    for b in falling:
        e, why = measure(b)
        if e is None:
            continue
        if not why and ref_same_pass(e["fit"], kept):
            why.append("same pass as a stronger one")
        ref_show(b, e, why)
        if not why:
            kept.append(e)

    def rel(e):
        return e["fit"]["rms_hz"] / e["fit"]["f0"]

    for i, b in enumerate(falling):
        for o in falling[i + 1:]:
            if max(b["core_t0"], o["core_t0"]) - min(b["core_t1"], o["core_t1"]) > 5.0:
                continue
            parts = [k for k in kept if k["_tag"] in (b["tag"], o["tag"])]
            if not parts:
                continue
            m = {"tag": f"{b['tag']}+{o['tag']}", "score_z": max(b["score_z"], o["score_z"]),
                 **{k: min(b[k], o[k]) for k in ("t0", "core_t0", "fmin")},
                 **{k: max(b[k], o[k]) for k in ("t1", "core_t1", "fmax")}}
            e, why = measure(m)
            if e is None:
                continue
            best = min(parts, key=rel)
            if not why and rel(e) >= rel(best):
                why.append(f"fits worse than {best['_tag']} alone ({rel(e) * 100:.2f} vs {rel(best) * 100:.2f} %)")
            if not why and ref_same_pass(e["fit"], [k for k in kept if k not in parts]):
                why.append("same pass as a stronger one")
            ref_show(m, e, why)
            if not why:
                replaced_by.update({id(k): m["tag"] for k in parts})
                kept = [e if k is best else k for k in kept if k is best or k not in parts]
    return kept


# ---- synthetic boxes and fits -------------------------------------------------------------------------------

def scenario(seed):
    """Falling boxes (strongest first) and, for every box and union of boxes, a fit: passes cut in two or three
    touching boxes, harmonics heard at the same time, junk; speeds 10-200 m/s (with 150-160 m/s on purpose)."""
    rng = np.random.default_rng(seed)
    boxes = []
    for _ in range(rng.integers(3, 12)):
        tc = float(rng.uniform(100, 3500))
        v = float(rng.choice([rng.uniform(20, 140), rng.uniform(148, 162), rng.uniform(162, 200)], p=[0.7, 0.2, 0.1]))
        d, f0 = float(rng.uniform(80, 12000)), float(rng.uniform(60, 250))
        kind = rng.integers(0, 4)
        if kind == 0:
            spans = [(tc - 60, tc + 60)]
        elif kind == 1:
            cut = tc + rng.uniform(-20, 20)
            spans = [(tc - 60, cut), (cut + rng.uniform(-3, 8), tc + 60)]
        else:
            spans = [(tc - 60, tc - 10), (tc - 8, tc + 15), (tc + 18, tc + 60)]
        for a, b in spans:
            for h in ((1, 2) if kind == 3 else (1,)):
                boxes.append({"t0": a - 10, "t1": b + 10, "core_t0": a, "core_t1": b, "fmin": f0 * h * 0.85,
                              "fmax": f0 * h * 1.15, "score_z": float(rng.uniform(5, 30)), "_pass": (tc, v, d, f0 * h)})
    boxes.sort(key=lambda b: -b["score_z"])
    falling = [dict(b, tag=f"c{i + 1}") for i, b in enumerate(boxes)]
    return falling, rng


def make_measure(falling, rng_seed, log, v_cut=160):
    """measure(b) -> (fit json, why) as the picker's measure returns it, from a seeded fit for each box key;
    log collects every call, as PR-2's tried list does."""
    by_start = {(round(b["t0"], 6), round(b["fmin"], 6)): b["_pass"] for b in falling}

    def fit(b):
        key = (round(b["t0"], 6), round(b["fmin"], 6), round(b["t1"], 6))
        r = np.random.default_rng([rng_seed, *[int(abs(x) * 1000) for x in key]])
        if r.random() < 0.07:
            return None, None
        tc, v, d, f0 = by_start.get(key[:2], (b["t0"] + 30, r.uniform(10, 200), r.uniform(50, 20000), 100.0))
        f = {"t_cpa_rx": tc + r.normal(0, 2), "v": v * (1 + r.normal(0, 0.03)), "d": d * (1 + r.normal(0, 0.1)),
             "f0": f0 * (1 + r.normal(0, 0.01)),
             "sigma": {"v": v * r.uniform(0.01, 0.3), "d": d * r.uniform(0.01, 0.3)},
             "n_inliers": int(r.integers(10, 300))}
        f["rms_hz"] = f["f0"] * float(r.uniform(0.001, 0.012 if b["t1"] - b["t0"] < 135 else 0.007))
        e = {"fit": f, "implausible": physics.plausibility(f), "_tag": b["tag"], "_z": float(b["score_z"])}
        return e, int(r.integers(10, 300))

    def measure(b, *_):
        e, n = fit(b)
        if e is None:
            log.append((b["tag"], None, None))
            return None, None
        why = pe.drop_reasons(e, n)
        log.append((b["tag"], why, e))
        return e, why

    def measure_ref(b):
        e, n = fit(b)
        if e is None:
            log.append((b["tag"], None, None))
            return None, None
        why = ref_why(e, n, v_cut)
        log.append((b["tag"], why, e))
        return e, why

    return measure, measure_ref


def _run(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = fn(*args)
    return res, out.getvalue()


@pytest.mark.parametrize("seed", range(40))
def test_keep_and_merge_match_v31(seed):
    falling, _ = scenario(seed)
    log_new, log_ref, log_150 = [], [], []
    measure, _ = make_measure(falling, seed, log_new)
    _, measure_ref = make_measure(falling, seed, log_ref)
    _, measure_150 = make_measure(falling, seed, log_150, v_cut=150)
    pk = pe.Pick("/nonexistent", "x", None)
    kept_new, out_new = _run(lambda: pe.merge_touching(falling, pe.keep_fits(falling, pk, measure), pk, measure))
    rb, rb150 = {}, {}
    kept_ref, out_ref = _run(ref_pick, falling, measure_ref, rb)
    kept_150, out_150 = _run(ref_pick, falling, measure_150, rb150)
    # the same fits kept, in the same order, as v3.1 (fits are rebuilt per call: compare what identifies them)
    ident = lambda ks: [(k["_tag"], k["fit"]["t_cpa_rx"], k["fit"]["v"]) for k in ks]
    assert ident(kept_new) == ident(kept_ref) == ident(kept_150)
    # the same boxes measured, in the same order, each kept or dropped as in v3.1
    assert [x[0] for x in log_new] == [x[0] for x in log_ref]
    for (_, wn, en), (_, wr, _) in zip(log_new, log_ref):
        assert (wn is None) == (wr is None)
        if wn is not None:
            assert bool(wn) == bool(wr)
            assert wn == wr or (150 < en["fit"]["v"] <= 160 and "implausible" in wr)   # V_MAX's speed note only
    # printed lines: exactly v3.1's with 160 -> 150, and those differ from v3.1's only on implausible fits
    assert out_new == out_150
    for a, b in zip(out_150.splitlines(), out_ref.splitlines(), strict=True):
        assert a == b or ("drop (implausible" in b and a.replace(", speed", "").startswith(b.split(" -> ")[0]))
    # PR-2's bookkeeping: the same parts (by tag) replaced by the same merged boxes
    tags = lambda log: {id(e): t for t, _, e in log if e is not None}
    tn, tr = tags(log_new), tags(log_ref)
    assert sorted((tn[k], v) for k, v in pk.replaced_by.items()) == sorted((tr[k], v) for k, v in rb.items())


def test_scenarios_cover_every_branch():
    """The seeds above reach every rule: merges kept and refused, same pass, failed fits, 150-160 m/s fits."""
    seen = set()
    for seed in range(40):
        falling, _ = scenario(seed)
        log = []
        measure, _ = make_measure(falling, seed, log)
        pk = pe.Pick("/nonexistent", "x", None)
        _, out = _run(lambda f=falling, p=pk, m=measure: pe.merge_touching(f, pe.keep_fits(f, p, m), p, m))
        seen |= {k for k, s in (("merge kept", "+c"), ("same pass", "same pass"), ("fits worse", "fits worse"),
                                ("implausible", "implausible")) if s in out and (k != "merge kept" or any(
                                    "+" in ln and "KEEP" in ln for ln in out.splitlines()))}
        seen |= {"failed"} if any(w is None for _, w, _ in log) else set()
        seen |= {"150-160"} if any(w and "implausible" in w and any(x.startswith("speed 15") for x in w)
                                   for _, w, _ in log) else set()
    assert seen == {"merge kept", "same pass", "fits worse", "implausible", "failed", "150-160"}


# ---- the V_MAX cut: kept set unchanged ----------------------------------------------------------------------

def test_v_max_is_afg_plausibility_default():
    assert inspect.signature(physics.plausibility).parameters["v_max"].default == pe.V_MAX == 150.0


@pytest.mark.parametrize("v", [149.9, 150.0, 150.01, 155.0, 160.0, 160.01, float("nan"), float("inf"), 29.9, 30.0])
def test_v_max_cut_keeps_the_same_fits(v):
    """afg's fit flags v > 150 (or not finite) implausible, so the old 160 cut never decided anything."""
    f = {"v": v, "d": 1000.0, "f0": 100.0, "rms_hz": 0.3, "t_cpa_rx": 0.0, "sigma": {"v": 1.0, "d": 10.0},
         "n_inliers": 99}
    e = {"fit": f, "implausible": physics.plausibility(f)}
    new, old = pe.drop_reasons(e, 100), ref_why(e, 100)
    assert (not new) == (not old)
    assert [w for w in new if not w.startswith("speed")] == [w for w in old if not w.startswith("speed")]


def test_drop_reasons_random_fits_same_decision():
    rng = np.random.default_rng(1)
    for _ in range(5000):
        f = {"v": float(rng.uniform(0, 250)), "d": float(rng.uniform(0, 20000)), "f0": float(rng.uniform(20, 400)),
             "t_cpa_rx": 0.0, "sigma": {"v": float(rng.uniform(0, 60)), "d": float(rng.uniform(0, 8000))},
             "n_inliers": int(rng.integers(0, 300))}
        f["rms_hz"] = f["f0"] * float(rng.uniform(0, 0.02))
        e, n = {"fit": f, "implausible": physics.plausibility(f)}, int(rng.integers(0, 60))
        new, old = pe.drop_reasons(e, n), ref_why(e, n)
        assert (not new) == (not old)
        assert new == ref_why(e, n, v_cut=150)
        if new != old:                                    # only the speed note of an implausible fit at 150-160 m/s
            assert 150 < f["v"] <= 160 and "implausible" in old
            assert [w for w in new if w != f"speed {f['v']:.0f} m/s"] == old


def test_same_pass_matches_v31():
    rng = np.random.default_rng(2)
    for _ in range(2000):
        f = {"t_cpa_rx": float(rng.uniform(0, 30)), "v": float(rng.uniform(20, 160))}
        others = [{"fit": {"t_cpa_rx": float(rng.uniform(0, 30)), "v": float(rng.uniform(20, 160))}}
                  for _ in range(rng.integers(0, 4))]
        assert pe.same_pass(f, others) == ref_same_pass(f, others)


# ---- measure: afg stood in for -------------------------------------------------------------------------------

def test_measure_traces_fits_and_records(tmp_path, monkeypatch):
    calls = []

    def fake_afg(*args):
        calls.append([str(a) for a in args])
        if args[0] == "trace":
            out = args[args.index("--out") + 1]
            out.write_text("# afg trace\nt,f\n" + "".join(f"{t},{100 - t / 100}\n" for t in range(30)))
        if args[0] == "fit":
            out = args[args.index("--out") + 1]
            f = {"v": 155.0, "d": 900.0, "f0": 100.0, "rms_hz": 0.4, "t_cpa_rx": 12.0}
            out.write_text(json.dumps({"fit": f, "implausible": ["v=155 m/s > 150"]}))
        return ""

    monkeypatch.setattr(pe, "afg", fake_afg)
    pk = pe.Pick(tmp_path, "rec", tmp_path / "missing.spec.npz")
    b = {"tag": "c3", "t0": 1.0, "t1": 50.0, "core_t0": 5.0, "core_t1": 45.0, "fmin": 80.0, "fmax": 120.0,
         "score_z": 9.5}
    e, why = pe.measure(b, pk)
    assert [c[0] for c in calls] == ["trace", "fit"]
    assert calls[0][1:] == [str(tmp_path / "missing.spec.npz"), "--steady", "20", "--out", str(tmp_path / "rec.c3.csv"),
                            "--t0", "1.0", "--t1", "50.0", "--fmin", "80.0", "--fmax", "120.0"]
    assert why == ["implausible", "speed 155 m/s"] and ref_why(e, 30) == ["implausible"]
    assert e["_tag"] == "c3" and e["_z"] == 9.5 and e["_csv"] == str(tmp_path / "rec.c3.csv")
    assert len(pk.tried) == 1 and pk.tried[0]["_why"] is why       # PR-2 reads the list when it writes the file


def test_measure_reports_a_failed_trace(tmp_path, monkeypatch, capsys):
    def fake_afg(*args):
        raise RuntimeError("afg trace failed: something\nno ridge in the box")

    monkeypatch.setattr(pe, "afg", fake_afg)
    pk = pe.Pick(tmp_path, "rec", None)
    b = {"tag": "c1", "t0": 1.0, "t1": 50.0, "core_t0": 5.4, "core_t1": 45.0, "fmin": 80.0, "fmax": 120.0,
         "score_z": 3.0}
    assert pe.measure(b, pk) == (None, None)
    assert capsys.readouterr().out == "  c1 5-45 s: no ridge in the box\n"
    assert pk.tried[0]["error"] == "no ridge in the box"
