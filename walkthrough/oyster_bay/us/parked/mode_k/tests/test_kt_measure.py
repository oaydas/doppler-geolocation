"""PARKED (v3.3 PR-A, PARKED_MODE_K.md): mode K's own measurement of the picker's boxes (kt_measure.py: falling_boxes,
picker_notes, measure, fit_row), split out of test_kt_measure.py. Not collected by a default pytest run; the join
tests moved to tests/test_pieces.py and the kt_fits tests to tests/test_kt_fits_measured.py."""
import inspect
import json

import kt_measure
import numpy as np
import pick_events

from afg import physics

TRUE = (120.0, 60.0, 600.0, 300.0)                     # f0 Hz, v m/s, d m, t_cpa s: d / v = 10 s


def piece(t0, t1, true=TRUE, scale=1.0, shift=0.0, seed=0):
    """Traced points of one curve between t0 and t1 (5 frames a second, 0.05 Hz of noise)."""
    t = np.arange(t0, t1, 0.2)
    f = physics.doppler_linear(t, *true) * scale + shift
    return t, f + np.random.default_rng(seed).normal(0, 0.05, t.size)


def test_falling_boxes_are_the_pickers():
    rng = np.random.default_rng(0)
    boxes = [{"score_z": float(z), "trend": tr, "t0": 0, "t1": 1} for z, tr in
             zip(rng.uniform(1, 50, 40), rng.choice(["descending", "flat", "rising"], 40))]
    ours = kt_measure.falling_boxes(boxes)
    srt = sorted(boxes, key=lambda e: -e["score_z"])                # pick_events.main's own lines
    desc = [b for b in srt if b["trend"] == "descending"][:pick_events.MAX_TRY]
    assert [(b["tag"], b["score_z"]) for b in ours] == [(f"c{i + 1}", b["score_z"]) for i, b in enumerate(desc)]


def test_picker_notes_link_rows_to_the_kept_fits():
    rows = [{"tag": "c1+c3", "parts": ["c1", "c3"]}, {"tag": "c1", "parts": ["c1"]}, {"tag": "c2", "parts": ["c2"]},
            {"tag": "c4", "parts": ["c4"]}]
    cands = [{"tag": "c1", "status": "kept", "name": "E1"}, {"tag": "c2", "status": "dropped", "drop": ["x"]},
             {"tag": "c4", "status": "replaced"}, {"tag": "c4+c5", "status": "kept", "name": "H1"}]
    kt_measure.picker_notes(rows, cands)
    assert [r["picker_kept"] for r in rows] == [["E1"], ["E1"], [], ["H1"]]
    assert [r.get("picker_status") for r in rows] == [None, "kept", "dropped", "replaced"]


# ---- seeds: the picker's speed and distance cuts, sigma-aware -----------------------------------------------------

def test_the_strongest_box_failing_does_not_stop_the_measurement(tmp_path):
    """5d review: measure() took corr from the first row, which has no trace when its afg trace failed."""
    boxes = [{"tag": f"c{i}", "t0": t0, "t1": t1, "core_t0": t0, "core_t1": t1, "fmin": 50, "fmax": 200,
              "score_z": 10.0 - i} for i, (t0, t1) in enumerate(((100, 200), (220, 296), (304, 380)), 1)]

    def afg(cmd, *args):
        args = [str(a) for a in args]
        out = args[args.index("--out") + 1]
        if cmd == "trace":
            t0 = float(args[args.index("--t0") + 1])
            if t0 == 100:
                raise RuntimeError("afg trace failed: no ridge")
            t, f = piece(t0, float(args[args.index("--t1") + 1]), seed=int(t0))
            with open(out, "w") as fh:
                fh.write("# afg trace win_s=1.0 hop_s=0.2\nt,f,snr_db\n")
                fh.writelines(f"{a:.3f},{b:.4f},10.00\n" for a, b in zip(t, f))
        else:
            t, f = np.loadtxt(args[0], delimiter=",", skiprows=2, usecols=(0, 1)).T
            fit = physics.fit_linear(t, f, corr_factor=np.sqrt(5.0))
            js = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit.items()}
            with open(out, "w") as fh:
                json.dump({"fit": js, "implausible": None, "notes": []}, fh, default=float)
    rows, _joins, _merges = kt_measure.measure(boxes, tmp_path, "syn", "spec.npz", afg=afg)
    st = {r["tag"]: r["status"] for r in rows}
    assert st["c1"] == "failed" and "no ridge" in next(r for r in rows if r["tag"] == "c1")["error"]
    assert st.get("c2+c3") == "merged" and st["c2"] == st["c3"] == "replaced", st


def test_seed_why_is_named_as_in_kt_seed():
    src = inspect.getsource(kt_measure.fit_row)
    assert 'row["seed_why"]' in src and 'row["seed"]' not in src


