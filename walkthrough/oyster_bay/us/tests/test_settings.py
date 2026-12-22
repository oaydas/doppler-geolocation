"""v3.2 PR-3: settings.py (frozen settings, no I/O) and what common.py does with it: re-exported names, WALK_DATA's
fallback, WORK/VERSION and the shared terrain cache."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pick_events
import pytest

import common
import quiet_heard

import settings

PUBLIC = [k for k in vars(settings) if k.isupper()]


def test_every_setting_is_reexported_by_common_unchanged():
    for k in PUBLIC:
        if k in settings.QUIET_DEFAULTS:
            continue
        assert getattr(common, k) is getattr(settings, k), k


def test_quiet_check_defaults_are_settings_defaults():
    """conftest clears every QUIET_*/HEARD_* override, so common holds settings.QUIET_DEFAULTS' values."""
    for k, v in settings.QUIET_DEFAULTS.items():
        assert getattr(common, k) == v and type(getattr(common, k)) is type(v), k


def test_the_picker_and_heard_check_share_the_values():
    for k in ("MAX_TRY", "PARTNER_GAP", "MERGE_GAP", "SAME_DT", "SAME_DV", "D_MAX", "MAX_SEARCHES", "MIN_FLY_MULTI",
              "V_MAX", "V_MIN", "D_MIN", "KEEP_REL_RMS", "MIN_POINTS"):
        assert getattr(pick_events, k) is getattr(settings, k), k
    assert quiet_heard.C == common.C == 343.0


def test_values_are_v31s():
    """Moving the settings changed no value (v3.1's numbers, written out once more here)."""
    assert (settings.MAX_TRY, settings.PARTNER_GAP, settings.MERGE_GAP, settings.SAME_DT, settings.SAME_DV,
            settings.MAX_SEARCHES, settings.MIN_FLY_MULTI) == (25, 1200.0, 5.0, 8.0, 0.25, 6, 5)
    assert settings.D_MAX == settings.HOLD_R == 10000.0 and settings.HOLD_TOL == 15.0
    assert settings.HOLD_V[0] == 15.0 and settings.UNKNOWN_JET_GS == 150.0 * 1.24   # HOLD_V[1]: test_step5_holdv
    assert (settings.KEEP_REL_RMS, settings.V_MIN, settings.D_MIN, settings.MIN_POINTS) == (0.01, 30.0, 150.0, 25)
    assert settings.CONUS == (24.0, -125.0, 50.0, -66.0) and settings.C == 343.0 and settings.GEOID_N == -30.0
    assert (settings.GAP_TOL, settings.R_MAX, settings.MIN_CROSS_DEG, settings.ALIGN_TOL) == (12.0, 9500.0, 15.0, 400.0)
    assert (settings.NODE_STEP, settings.NODE_HALF, settings.F_REL, settings.TOP_PAIRS, settings.N_CHECK) == \
        (400.0, 4, 0.08, 100, 25)
    assert (settings.GUARD, settings.HOLD_HALF, settings.DET_PAD, settings.CLOCK_SLACK) == (25.0, 100.0, 30.0, 4.0)
    assert (settings.STEP_MAX, settings.STEP_GATE_VZ, settings.STEP_GATE_V) == (0.25, 1.5, 1.25)
    assert settings.QUIET_R == {"prop": 3000.0, "unknown": 3000.0, "rotor": 2500.0}
    assert settings.PIPELINE_VERSION == settings.KC_VERSION == "v3.3"     # the run limit may leave searches out
    assert settings.RUN_LIMIT_S == 1500.0 and set(settings.RUN_COST_S) == {
        "fixed", "given", "audio_s", "search", "pairs", "quiet", "score", "fine"}


def test_dev_tools_read_the_same_values():
    import golden
    import regress
    assert golden.CONUS == regress.CONUS == common.CONUS and regress.HOLD_TOL == common.HOLD_TOL


def test_settings_does_no_io():
    """Importing settings opens no file but its own source, starts nothing and imports nothing (so no environment,
    config or network is read)."""
    code = ("import sys\n"
            "seen = []\n"
            "sys.addaudithook(lambda ev, args: seen.append((ev, str(args[0])[:300] if args else '')))\n"
            f"sys.path.insert(0, {str(common.HERE)!r})\n"
            "import settings\n"
            "bad = [s for s in seen if s[0] in ('open', 'subprocess.Popen', 'os.system', 'os.mkdir',\n"
            "       'socket.connect') and not s[1].endswith(('settings.py', '.pyc', '__pycache__'))]\n"
            "print(bad)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"
    tree = ast.parse((common.HERE / "settings.py").read_text())
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom, ast.Call))]


# ---- WALK_DATA -----------------------------------------------------------------------------------------------

def test_data_dir_falls_back_to_flyover_data(tmp_path):
    a, b = tmp_path / "walk", tmp_path / "flyover"
    assert common.data_dir({"WALK_DATA": str(a), "FLYOVER_DATA": str(b)}) == a.resolve()
    assert common.data_dir({"FLYOVER_DATA": str(b)}) == b.resolve()
    assert common.data_dir({"WALK_DATA": "", "FLYOVER_DATA": str(b)}) == b.resolve()   # empty counts as unset
    assert common.data_dir({}) == (common.HERE / "data").resolve()                  # as v3.1
    assert common.data_dir() == common.DATA


def test_run_sh_falls_back_to_flyover_data(tmp_path):
    src = (common.HERE / "run.sh").read_text()
    assert 'WALK_DATA=${WALK_DATA:-${FLYOVER_DATA:-}}' in src
    assert src.index("WALK_DATA=${WALK_DATA:-") < src.index(': "${WALK_DATA:?')


# ---- WORK/VERSION ---------------------------------------------------------------------------------------------

def test_version_is_written_on_first_use(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "_git_short", lambda where=None: "abc1234")
    assert common.check_version(tmp_path) == "v3.3"
    assert (tmp_path / "VERSION").read_text() == "v3.3 abc1234\n"
    assert common.check_version(tmp_path) == "v3.3"                 # reused by the same version
    assert (tmp_path / "VERSION").read_text() == "v3.3 abc1234\n"


def test_version_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "_git_short", lambda where=None: "")
    common.check_version(tmp_path)
    assert (tmp_path / "VERSION").read_text() == "v3.3\n"


def test_another_version_is_refused(tmp_path, monkeypatch):
    (tmp_path / "VERSION").write_text("v3.1 0000000\n")             # v3.3 (the default) meets a v3.1 folder
    with pytest.raises(SystemExit, match=r"made by pipeline v3\.1, this is v3\.3"):
        common.check_version(tmp_path)
    assert (tmp_path / "VERSION").read_text() == "v3.1 0000000\n"
    other = tmp_path / "other"                                    # an earlier version meets a v3.1.1 folder
    other.mkdir()
    (other / "VERSION").write_text("v3.1.1 abc1234\n")
    with pytest.raises(SystemExit, match=r"made by pipeline v3\.1\.1, this is v3\.1"):
        common.check_version(other, version="v3.1")
    (other / "VERSION").write_text("")
    with pytest.raises(SystemExit, match=r"made by pipeline \(unnamed\)"):
        common.check_version(other)


def test_a_folder_from_before_version_files_is_reused_and_labelled(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "_git_short", lambda where=None: "abc1234")
    (tmp_path / "pairs.npz").write_bytes(b"")
    (tmp_path / "terrain").mkdir()
    assert common.check_version(tmp_path, version="v3.1") == "v3.1"  # v3.1's code (v3.1.1 refuses it: next test)
    assert (tmp_path / "VERSION").read_text() == "v3.1 (folder made before VERSION existed)\n"   # no commit: unknown
    assert common.check_version(tmp_path, version="v3.1") == "v3.1"  # and reused again
    only_tiles = tmp_path / "t"
    (only_tiles / "terrain").mkdir(parents=True)
    (only_tiles / "terrain" / "9_1_2.png").write_bytes(b"tile")
    common.check_version(only_tiles)
    assert (only_tiles / "VERSION").read_text() == "v3.3 abc1234\n"  # tiles alone are not outputs


def test_a_later_version_refuses_a_folder_from_before_version_files(tmp_path, monkeypatch):
    """Review fix: an unversioned folder with outputs was made by v3.1 (or earlier), never by the current version,
    so v3.1.1 must refuse it rather than label it v3.1.1 and let run.sh skip the steps whose outputs exist."""
    monkeypatch.setattr(common, "_git_short", lambda where=None: "abc1234")
    assert common.LEGACY_VERSION == "v3.1"
    (tmp_path / "holdout.json").write_text("{}")
    with pytest.raises(SystemExit, match=r"made by pipeline v3\.1, this is v3\.1\.1"):
        common.check_version(tmp_path, version="v3.1.1")
    assert (tmp_path / "VERSION").read_text() == "v3.1 (folder made before VERSION existed)\n"
    with pytest.raises(SystemExit, match=r"made by pipeline v3\.1, this is v3\.1\.1"):   # and on every later try
        common.check_version(tmp_path, version="v3.1.1")
    old_sub = tmp_path / "o"                                      # outputs only in a search's S<k>/ folder
    (old_sub / "S2").mkdir(parents=True)
    (old_sub / "S2" / "pairs.npz").write_bytes(b"")
    with pytest.raises(SystemExit):
        common.check_version(old_sub, version="v3.1.1")


def test_fresh_multi_search_folders_are_not_outputs(tmp_path, monkeypatch):
    """Review fix: dev/regress.py makes S<k>/terrain links before any step runs; they (and an S<k>/VERSION) are not
    outputs, so a fresh folder is written as the current version, with no "before VERSION" label."""
    monkeypatch.setattr(common, "_git_short", lambda where=None: "abc1234")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "9_1_2.png").write_bytes(b"tile")
    w = tmp_path / "w"
    for sub in ("", "S2", "S3"):
        (w / sub).mkdir(parents=True, exist_ok=True)
        (w / sub / "terrain").symlink_to(cache, target_is_directory=True)
    (w / "S3" / "VERSION").write_text("v3.1.1 abc1234\n")
    assert common.check_version(w, version="v3.1.1") == "v3.1.1"
    assert (w / "VERSION").read_text() == "v3.1.1 abc1234\n"


def test_the_fixture_work_folder_has_its_version():
    assert (common.WORK / "VERSION").read_text().split()[0] == common.PIPELINE_VERSION


# ---- terrain --------------------------------------------------------------------------------------------------

def _tile(path, height):
    """A Terrarium PNG whose every pixel is height (m): h = R * 256 + G + B / 256 - 32768."""
    import matplotlib.image as mi
    v = height + 32768.0
    r, g = int(v // 256), int(v % 256)
    b = round((v - int(v)) * 256)
    a = np.zeros((256, 256, 3), np.uint8)
    a[...] = (r, g, b)
    path.parent.mkdir(parents=True, exist_ok=True)
    mi.imsave(path, a)


def _key(lat, lon):
    x, y = common.Terrain._xy(common.Terrain, lat, lon)
    return int(np.floor(x)), int(np.floor(y))


def test_terrain_reads_the_shared_cache(tmp_path):
    k = _key(38.0, -97.0)
    _tile(tmp_path / "data" / "terrain" / f"9_{k[0]}_{k[1]}.png", 412.0)
    t = common.Terrain(shared=tmp_path / "data" / "terrain", local=tmp_path / "work" / "terrain")
    assert t.sample(np.array([38.0]), np.array([-97.0])).tolist() == [412.0]
    assert not (tmp_path / "work" / "terrain").exists()              # nothing is written to the WORK folder


def test_terrain_reads_a_tile_already_in_work_first(tmp_path):
    k = _key(38.0, -97.0)
    _tile(tmp_path / "work" / "terrain" / f"9_{k[0]}_{k[1]}.png", 250.0)
    _tile(tmp_path / "data" / "terrain" / f"9_{k[0]}_{k[1]}.png", 999.0)
    t = common.Terrain(shared=tmp_path / "data" / "terrain", local=tmp_path / "work" / "terrain")
    assert t.sample(np.array([38.0]), np.array([-97.0])).tolist() == [250.0]


def test_terrain_downloads_a_missing_tile_into_the_shared_cache(tmp_path, monkeypatch):
    k = _key(38.0, -97.0)
    _tile(tmp_path / "src.png", 77.0)
    got = []
    from flyloc import net

    def fake_download(url, dst, **kw):                # what aria2c would write: the whole file at dst
        got.append(url)
        Path(dst).write_bytes((tmp_path / "src.png").read_bytes())
        return Path(dst)

    monkeypatch.setattr(net, "download", fake_download)
    t = common.Terrain(shared=tmp_path / "data" / "terrain", local=tmp_path / "work" / "terrain")
    assert t.sample(np.array([38.0]), np.array([-97.0])).tolist() == [77.0]
    assert got == [common.Terrain.URL.format(z=9, x=k[0], y=k[1])]
    assert sorted(p.name for p in (tmp_path / "data" / "terrain").iterdir()) == [f"9_{k[0]}_{k[1]}.png"]


def test_terrain_default_folders():
    t = common.Terrain()
    assert t.shared == common.DATA / "terrain" and t.local == common.WORK / "terrain" and t.shared.is_dir()


def test_regress_links_the_shared_terrain_folder():
    src = (common.HERE / "dev" / "regress.py").read_text()
    assert '_link(cache / "terrain", walk / "terrain")' in src


def test_settings_json_safe():
    """Every setting is a plain value (they are written into run records)."""
    json.dumps({k: getattr(settings, k) for k in PUBLIC})
