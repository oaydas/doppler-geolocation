"""dev/prepare.py: the picker's own afg commands on a short synthetic recording, and the check against a config."""
import json
import wave

import numpy as np
import prepare
import pytest


def test_work_name():
    assert prepare.work_name({"name": "x", "spec": "work/TS02_v31ks.spec.npz"}) == "TS02_v31ks"
    assert prepare.work_name({"name": "oyster_bay"}) == "oyster_bay"
    with pytest.raises(SystemExit):
        prepare.work_name({"name": "x", "spec": "/abs/x.spec.npz"})


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A 3-minute WAV with one falling tone, through pick_events.spectrograms (what prepare runs)."""
    import pick_events
    d = tmp_path_factory.mktemp("prep")
    fs, n = 8000, 180
    t = np.arange(n * fs) / fs
    f = 120 * (1 - 0.08 * np.tanh((t - 90) / 8))
    x = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / fs) * np.exp(-(((t - 90) / 40) ** 2))
    x += 0.02 * np.random.default_rng(0).standard_normal(t.size)
    wav = d / "syn.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    work = d / "work"
    work.mkdir()
    spec, loc, boxes = pick_events.spectrograms(str(wav), "syn", work)
    return wav, work, spec, loc, boxes


def test_spectrograms_writes_the_three_files(built):
    _, work, spec, loc, boxes = built
    assert spec == work / "syn.spec.npz" and loc == work / "syn.local.spec.npz" and boxes == work / "syn.boxes.json"
    assert spec.is_file() and loc.is_file() and boxes.is_file()
    b = json.loads(boxes.read_text())
    assert any(x["trend"] == "descending" and x["core_t0"] < 90 < x["core_t1"] for x in b)


def test_check_against_a_picker_config(built):
    _, _, spec, _, boxes = built
    with np.load(spec) as z:
        dur = round(float(z["duration"]), 1)
    dets = [[round(b["core_t0"], 1), round(b["core_t1"], 1)]
            for b in sorted(json.loads(boxes.read_text()), key=lambda e: -e["score_z"])]
    ok, lines = prepare.check({"rec_len": dur, "detections": dets}, spec, boxes)
    assert ok and "the same as the config's" in lines[-1]
    ok, lines = prepare.check({"rec_len": dur, "detections": dets + [[1.0, 2.0]]}, spec, boxes)
    assert not ok and "DIFFER" in lines[-1]
    ok, lines = prepare.check({"rec_len": dur + 1.0, "detections": dets}, spec, boxes)
    assert not ok
    ok, _ = prepare.check({"rec_len": dur + 0.2}, spec, boxes)          # hand-written config: no boxes to check
    assert ok


def test_spectrograms_are_reused_and_detect_reruns(built):
    import pick_events
    wav, work, spec, _, boxes = built
    m0, b0 = spec.stat().st_mtime_ns, boxes.read_text()
    pick_events.spectrograms(str(wav), "syn", work)
    assert spec.stat().st_mtime_ns == m0 and boxes.read_text() == b0


def test_prepare_reports_reuse_and_rebuild(built, tmp_path):
    import shutil

    import golden
    wav, work0, spec0, _, _ = built
    work = tmp_path / "work"
    shutil.copytree(work0, work)
    with np.load(spec0) as z:
        dur = round(float(z["duration"]), 1)
    cfg = tmp_path / "rec" / "config.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps({"name": "syn", "spec": "work/syn.spec.npz", "rec_len": dur}))
    sha = golden.canon_npz(work / "syn.spec.npz")["sha256"][:16]
    ok, lines = prepare.prepare(cfg, wav, work)
    assert ok and f"syn.spec.npz: reused, content sha256 {sha}" in "\n".join(lines)
    m0 = (work / "syn.spec.npz").stat().st_mtime_ns
    ok, lines = prepare.prepare(cfg, wav, work, rebuild=True)
    assert ok and "syn.spec.npz: built" in "\n".join(lines) and "syn.local.spec.npz: built" in "\n".join(lines)
    assert (work / "syn.spec.npz").stat().st_mtime_ns != m0
    assert golden.canon_npz(work / "syn.spec.npz")["sha256"][:16] == sha     # same audio, same afg: same content
