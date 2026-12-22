"""v3.2 PR-5c review: mode C's hold-outs (kt_evidence.c_inputs) and the evidence and the offset scan through the real
step5_holdout.pass1 / curve_check on kt_world's synthetic day (two planes, flat ground, a config.json whose one event is
E1, the second pass a dropped row c4 that K/C admit). No spectrogram is read: the heard lists are given empty. In
process: kt_evidence's module globals (WORK, CFG, REC, NAME, PICK_WORK) and step 5's fly-over list are patched to the
world. Nothing here is real (2024-01-01, a made-up site)."""
import json

import kt_evidence as ke
import kt_world
import pytest
import step5_holdout as s5


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = kt_world.build(tmp_path_factory.mktemp("ktw") / "w", n_traffic=12, config=True)
    w["cache"] = kt_world.load_world(w["world"])
    # H1: the second plane's pass as a search fly-over of its own file (another path, the same fit): only the
    # picker's same_pass can tell it is c4
    c4 = json.loads((w["work"] / "syn.c4.json").read_text())
    (w["rec"] / "H1.json").write_text(json.dumps(dict(c4, name="H1")))
    return w


def _c(monkeypatch, w, tmp_path, cands=None, diag=False):
    work = tmp_path / "C-test"
    work.mkdir(exist_ok=True)
    cfg = json.loads((w["rec"] / "config.json").read_text())
    for k, v in {"WORK": work, "CFG": cfg, "REC": w["rec"], "PICK_WORK": w["work"], "NAME": "syn"}.items():
        monkeypatch.setattr(ke, k, v)
    monkeypatch.setattr(s5, "flyovers", lambda: [{"name": "E1", "fit": "E1.json"}, {"name": "H1", "fit": "H1.json"}])
    if cands is not None:
        (work / "holdout.json").write_text(json.dumps({"candidates": cands}))
    if diag:
        (work / "holdout_diag.json").write_text("{}")
    return work


def _site(events, start=kt_world.REC0):
    return {"lat": kt_world.LAT, "lon": kt_world.LON, "elev": 0.0, "rec_start_utc": start, "search_events": events,
            "search": 0, "total": 1.0}


def test_c_holds_out_every_group_but_its_searchs_fly_overs(monkeypatch, world, tmp_path):
    """C's hold-outs are every fit kt_fits admits (E1 from config.json, c4 a dropped row), grouped; a finalist holds
    out the groups with no member that is one of its search's fly-overs: by the same fit file (E1), or by the picker's
    same_pass (H1 is c4's pass in another file). The heard spec uses the pair's clock and step 3's slip."""
    _c(monkeypatch, world, tmp_path, [_site(["E1"]), _site(["E1", "H1"])])
    _hyps, _fly, groups, held, specs, fits = ke.c_inputs(None)
    assert [f["name"] for f in fits] == ["E1", "c4"] and groups == [[0], [1]]
    assert held == [[1], []]
    assert [s["rec0"] for s in specs] == [kt_world.REC0] * 2 and all(s["slack_s"] is None for s in specs)
    assert [len(s["evs"]) for s in specs] == [1, 2]
    assert specs[0]["evs"][0]["t_rec"] == pytest.approx(world["fit"]["constraints"]["t_rec"])


def test_c_without_holdout_json_has_no_finalists_and_without_step_5_refuses(monkeypatch, world, tmp_path):
    _c(monkeypatch, world, tmp_path, diag=True)                  # step 5 found no finalist: holdout_diag.json only
    hyps, _fly, groups, held, specs, _ = ke.c_inputs(None)
    assert hyps == [] and held == [] and specs == [] and len(groups) == 2
    (tmp_path / "C-test" / "holdout_diag.json").unlink()
    with pytest.raises(SystemExit, match="needs step 5's output"):
        ke.c_inputs(None)


def test_c_evidence_and_the_offset_scan_through_the_real_curve_check(monkeypatch, world, tmp_path):
    """At the true site with the true clock, the finalist that holds c4 out confirms it through pass1 and curve_check
    (q from the 52 shifts), the two finalists are one answer (C: v3.1's union rule), and the run's own verdict is
    "located". The offset scan at that answer: from the given start (2 s off, tau 3 s) it peaks inside; from a start
    35 s late it peaks near -35 s, outside +-(tau + CLOCK_SLACK), and is flagged."""
    _c(monkeypatch, world, tmp_path, [_site(["E1"]), _site(["E1", "H1"])])
    hyps, fly, groups, held, specs, _ = ke.c_inputs(None)
    ev = ke.evaluate(hyps, fly, groups, held, specs, heard_lists=[[], []], cache=world["cache"],
                     path=tmp_path / "tracks_evidence.npz")
    assert ev["finalists"][0]["confirmed"] == [1] and ev["finalists"][1]["held"] == []
    assert ev["group_shifts"][1] > 40 and ev["finalists"][0]["graded_p"][1] <= ev["finalists"][0]["q"][1] + 1e-12
    assert len(ev["answers"]) == 1
    a = ev["answers"][0]
    assert a["members"] == [0, 1] and a["rep"] == 0 and len(a["subs"]) == 1 and a["confirmed_groups"] == [1]
    assert a["p_luck"] == pytest.approx(a["items"][0]["q"]) and ev["verdict"] == "located" and ev["e_others"] == 0.0
    ok = ke.offset_scan(a, hyps, fly, groups, held, specs[0], (kt_world.REC0 + 2.0, 3.0), cache=world["cache"],
                        path=tmp_path / "tracks_scan.npz")
    assert not ok["flagged"] and ok["best_in"] > 0 and ok["inside"] == 3.0 + ke.CLOCK_SLACK
    assert ok["out_minus_in"] <= 0.0
    late = ke.offset_scan(a, hyps, fly, groups, held, specs[0], (kt_world.REC0 + 35.0, 3.0), cache=world["cache"],
                          path=tmp_path / "tracks_scan2.npz")
    assert late["flagged"] and late["best_in"] == 0.0 and late["out_minus_in"] > 0
    assert abs(late["best_offset"] + 35.0) <= 15.0
