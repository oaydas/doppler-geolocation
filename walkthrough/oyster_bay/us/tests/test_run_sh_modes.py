"""v3.2 run.sh with INPUTS. v3.2.1 (PLAN_v3.2-exact): `modes.py plan` prints "A needed" or "A optional" and the C run
("RUN C <tag> <n>"; v3.3 PR-A: no "FALLBACK K" line, mode K is parked). Mode A's picker and step 1 always run (with
no INPUTS in their environment); its steps 2-5 and reports only with WITH_A=1 (also true, yes) or "A needed". The C
run reuses A's picker output in WORK/<tag>/ with its own logs: steps 2-5, kt_evidence.py, kt_verdict.py (on every
run: there are no decoys) and its reports (trace_report.py and slides.py --kc <its folder>, without INPUTS). v3.3
PR-A: when the picker stops short of two fly-overs on a run with a C run, run.sh writes the parked verdict (modes.py
parked) and exits 0; until v3.3 mode K ran then. PR-5f: before the C run's first step, `modes.py passtest <its
folder>` (run for real) refuses a folder made under another KC_PASS_TEST. Without INPUTS the calls are mode A's
(tests/test_run_sh.py). A stand-in interpreter records every call."""
import json
import os
import shutil
import subprocess
import sys

import pytest
from conftest import US, write_recording

FAKE = """#!/bin/bash
# stands in for python: records each call with the K/C variables; answers modes.py's plan and run.sh's '-c'
echo "$RECORDING|${INPUTS:-}|${INPUTS_MODE:-}|$*|${WITH_A:-}" >> "$FAKE_LOG"
[ "$1" = "-c" ] && echo "E1 + H1"
[ "$1" = whole_day.py ] && exit "${FAKE_NEEDED:-1}"      # v3.3: 0 when the whole day's first search could settle it
[ "$2" = step5_holdout.py ] && [ -n "${INPUTS:-}" ] && echo "VERDICT: unchecked (stand-in)"
[ "$1" = modes.py ] && [ "$2" = passtest ] && exec "$REAL_PY" "$@"   # PR-5f: the real check (no common.py import)
[ "$1" = modes.py ] && [ "$2" = plan ] && { [ -n "${FAKE_PLAN_FAIL:-}" ] && exit 2
                                          printf '%s\\n' "$FAKE_PLAN" | sed "s/$/${FAKE_CR:-}/"; }
[ "$2" = pick_events.py ] && [ -n "${FAKE_PICK_FAIL:-}" ] && { echo "only 1 usable fly-over(s): the search needs two"
                                                                exit 1; }
[ "$2" = pick_events.py ] && [ -n "${FAKE_PICK_CRASH:-}" ] && { echo "RuntimeError: afg spectrogram failed"; exit 1; }
[ "$2" = trace_report.py ] && [ -n "${FAKE_KC_REPORT_FAIL:-}" ] && [[ "$*" == *"--kc"*"$FAKE_KC_REPORT_FAIL"* ]] &&
    exit 1
exit 0
"""
PLAN = "A optional\nRUN C C-abc 2"                        # an exact time: C (v3.3 PR-A: no K fallback)
A_STEPS = ["step2_pairs.py", "step3_quiet.py", "step4_score.py", "-c", "step2_pairs.py", "step3_quiet.py",
           "step4_score.py", "step5_holdout.py", "trace_report.py", "slides.py"]   # mode A's steps 2-5 and reports
C_STEPS = ["step2_pairs.py", "step3_quiet.py", "step4_score.py", "step2_pairs.py", "step3_quiet.py", "step4_score.py",
           "step5_holdout.py", "kt_evidence.py", "whole_day.py", "kt_verdict.py", "trace_report.py", "slides.py"]


@pytest.fixture
def setup(tmp_path):
    py = tmp_path / "fakepy"
    py.write_text(FAKE)
    py.chmod(0o755)
    rec = write_recording(tmp_path / "recs", "R")
    (rec / "S2").mkdir()
    (rec / "S2" / "config.json").write_text(json.dumps({"name": "R/S2", "events": ["../E1.json", "../H1.json"]}))
    inputs = tmp_path / "in.json"
    inputs.write_text("{}")                                   # the stand-in interpreter does not read it
    return py, rec, inputs


def _run(tmp_path, py, env_extra, cwd=None):
    log = tmp_path / "calls.log"
    env = {k: v for k, v in os.environ.items() if k not in ("ANSWER_KEY", "REC_ROOT", "RECORDING", "INPUTS",
                                                            "INPUTS_MODE", "WITH_A")}
    env.pop("KC_PASS_TEST", None)
    env.update(WALK_DATA=str(tmp_path / "walk"), PYTHON=str(py), FAKE_LOG=str(log), REC_ROOT="recs",
               REAL_PY=sys.executable, **env_extra)
    (tmp_path / "walk").mkdir(exist_ok=True)
    r = subprocess.run(["bash", str(US / "run.sh"), "R", "audio.flac", "2024-01-01"], env=env, cwd=cwd or tmp_path,
                       capture_output=True, text=True)
    calls = [ln.split("|") for ln in log.read_text().splitlines()] if log.exists() else []
    return r, calls


def _step(c):
    a = c[3]
    return a.split()[1] if a.startswith("-u ") else a.split()[0]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_an_exact_time_runs_c_and_not_mode_a(tmp_path, setup):
    """v3.2.1: an exact time ("A optional") runs mode A's step 1 (the picker's output exists), then the C run: its
    check, steps 2-5 (and S2's), evidence, verdict and reports. Mode A's steps 2-5 and mode K do not run."""
    py, rec, inputs = setup
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "INPUTS_MODE": "K", "FAKE_PLAN": PLAN})
    assert r.returncode == 0, r.stdout + r.stderr
    steps = [_step(c) for c in calls]
    assert steps == ["modes.py", "step1_extract.py", "modes.py", *C_STEPS]
    assert calls[0][3] == f"modes.py plan {inputs} --date 2024-01-01" and calls[0][1:3] == ["", ""]
    assert calls[1][1:3] == ["", ""]                               # step 1 is mode A's: no INPUTS (nor INPUTS_MODE=K)
    w = tmp_path / "walk" / "us" / "R"
    assert calls[2][3] == f"modes.py passtest {w}/C-abc" and calls[2][1:3] == [str(inputs), "C"]
    kc = calls[3:]
    rep = [c for c in kc if _step(c) in ("trace_report.py", "slides.py")]
    assert all(c[1:3] == [str(inputs), "C"] for c in kc if c not in rep)
    for c in rep:                                                  # PR-5e: into the C folder, without INPUTS
        assert f"--kc {w}/C-abc --out {w}/C-abc/report/" in c[3] and c[1:3] == ["", ""] and c[0] == str(rec)
    assert [c[0] for c in kc[:7]] == [str(rec)] * 3 + [str(rec / "S2")] * 3 + [str(rec)]
    assert "===== mode A: steps 2-5 not run" in r.stdout and "===== mode C (C-abc, 2 clock window(s))" in r.stdout
    assert "[mode C, v3.1.1's rule, unchecked] VERDICT: unchecked (stand-in)" in r.stdout   # labelled, never bare
    assert "===== mode K" not in r.stdout and "===== mode C done" in r.stdout
    logs = sorted(p.name for p in (tmp_path / "walk").glob("R.C-abc.*.log"))
    assert logs == sorted(f"R.C-abc.{x}.log" for x in ["S2.pairs", "S2.quiet", "S2.score", "evidence", "holdout",
                                                        "pairs", "quiet", "score", "verdict", "trace", "slides"])
    assert not list((tmp_path / "walk").glob("R.K-abc.*.log")) and not list((tmp_path / "walk").glob("R.pairs.log"))


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_given_start_the_flyovers_leave_open_is_compared_with_the_whole_day(tmp_path, setup):
    """v3.3: when whole_day.py says it could settle the run, the whole day's first search is made between the evidence
    and the verdict: mode A's own steps and files (no INPUTS), counted on top of the run's searches (LIMIT_WITH). It
    is not made again when it is there, and one past the limit leaves no stopped.json behind."""
    py, rec, inputs = setup
    py.write_text(FAKE.replace("exit 0\n", 'if [ -z "${INPUTS:-}" ] && [[ "$2" == step[234]* ]]; then\n'
                               '    echo "$2 ${LIMIT_WITH:-}" >> "$FAKE_LOG.day"\n'
                               '    [ "$2" != "${FAKE_DAY_STOP:-}" ] || echo "{}" > "$DAY/stopped.json"\nfi\n'
                               "exit 0\n"))
    w = tmp_path / "walk" / "us" / "R"
    w.mkdir(parents=True)
    env = {"INPUTS": str(inputs), "FAKE_PLAN": PLAN, "FAKE_NEEDED": "0", "DAY": str(w)}
    day = ["step2_pairs.py", "step3_quiet.py", "step4_score.py"]
    i = C_STEPS.index("whole_day.py") + 1
    r, calls = _run(tmp_path, py, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert [_step(c) for c in calls] == ["modes.py", "step1_extract.py", "modes.py", *C_STEPS[:i], *day, *C_STEPS[i:]]
    assert (tmp_path / "calls.log.day").read_text().splitlines() == [f"{s} {w}/C-abc" for s in day]
    assert {c[0] for c in calls if _step(c) in day and not c[1]} == {str(rec)}

    (tmp_path / "calls.log").unlink()
    r, calls = _run(tmp_path, py, dict(env, FAKE_DAY_STOP="step2_pairs.py"))
    assert r.returncode == 0 and not (w / "stopped.json").exists()
    assert [_step(c) for c in calls if not c[1]][2:3] == ["step2_pairs.py"] and "===== mode C done" in r.stdout

    (tmp_path / "calls.log").unlink()
    (w / "ranked.json").write_text("[]")
    r, calls = _run(tmp_path, py, env)
    assert [_step(c) for c in calls][3:] == [s for s in C_STEPS if s != "whole_day.py"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("extra", [{"WITH_A": "1"}, {"WITH_A": "true"}, {"WITH_A": "YES"}, {"WITH_A": "Yes"},
                                   {"FAKE_PLAN": "A needed\nRUN C C-abc 2"}])
def test_with_a_or_a_needed_runs_mode_a_first(tmp_path, setup, extra):
    """WITH_A=1 (true, yes, any case), or a start beyond an hour ("A needed"): mode A's steps 2-5 and reports run
    first, without INPUTS, word for word as without INPUTS; then the C run."""
    py, _rec, inputs = setup
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_PLAN": PLAN, **extra})
    assert r.returncode == 0, r.stdout + r.stderr
    assert [_step(c) for c in calls] == ["modes.py", "step1_extract.py", *A_STEPS, "modes.py", *C_STEPS]
    w = tmp_path / "walk" / "us" / "R"
    a = calls[:2 + len(A_STEPS)]
    assert all(c[1:3] == ["", ""] for c in a)
    assert [c[3] for c in a if _step(c) in ("trace_report.py", "slides.py")] == [
        f"-u trace_report.py --logs {tmp_path / 'walk' / 'R'} --out {w}/report/trace",   # A's: as before
        f"-u slides.py --logs {tmp_path / 'walk' / 'R'} --out {w}/report/slides"]
    assert "===== mode A: steps 2-5 not run" not in r.stdout and "===== done" in r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_crlf_plan_is_read_as_lf(tmp_path, setup):
    """Review of dev/v32-h: on Windows (Git Bash) Python writes CRLF into the pipe; "A needed" must still be seen."""
    py, _rec, inputs = setup
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_PLAN": "A needed\nRUN C C-abc 2", "FAKE_CR": "\r"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert [_step(c) for c in calls] == ["modes.py", "step1_extract.py", *A_STEPS, "modes.py", *C_STEPS]
    assert "===== mode C (C-abc, 2 clock window(s))" in r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("value", ["", "0", "false", "no", "NO"])
def test_with_a_off(tmp_path, setup, value):
    py, _rec, inputs = setup
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_PLAN": PLAN, "WITH_A": value})
    assert r.returncode == 0 and [_step(c) for c in calls] == ["modes.py", "step1_extract.py", "modes.py", *C_STEPS]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_bad_with_a_is_refused_before_any_call_and_ignored_without_inputs(tmp_path, setup):
    py, _rec, inputs = setup
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_PLAN": PLAN, "WITH_A": "maybe"})
    assert r.returncode == 2 and calls == [] and "WITH_A=maybe" in r.stderr
    r, calls = _run(tmp_path, py, {"WITH_A": "maybe"})               # no INPUTS: mode A as before, WITH_A not read
    assert r.returncode == 0 and [_step(c) for c in calls] == ["step1_extract.py", *A_STEPS]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_finished_c_steps_are_skipped_but_the_verdict(tmp_path, setup):
    py, _rec, inputs = setup
    c = tmp_path / "walk" / "us" / "R" / "C-abc"
    (c / "S2").mkdir(parents=True)
    for f in ("pairs.npz", "pairs_quiet.npz", "ranked.json", "holdout.json", "S2/pairs.npz", "S2/pairs_quiet.npz",
              "S2/ranked.json", "evidence_k.json", "result_k.json"):
        (c / f).write_text("{}" if f.endswith("_k.json") else "x")   # PR-5f: read by the check (no key: heard)
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_PLAN": "RUN C C-abc 1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert [x[3] for x in calls if x[1]] == [f"modes.py passtest {c}", f"whole_day.py needed {c}",
                                             "-u kt_verdict.py"]              # v3.2.1: every run
    assert "step5_holdout.py" not in [_step(x) for x in calls]    # (mode A's steps 2-5 are not asked for)
    assert "===== mode C done" in r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_bad_inputs_stop_before_mode_a(tmp_path, setup):
    py, _rec, inputs = setup
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_PLAN_FAIL": "1"})
    assert r.returncode == 2 and [_step(c) for c in calls] == ["modes.py"]
    r, calls = _run(tmp_path, py, {"INPUTS": str(tmp_path / "missing" / "x.json"), "FAKE_PLAN": "RUN C C-abc 1"})
    assert r.returncode == 2


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_relative_inputs_path_is_the_callers(tmp_path, setup):
    """INPUTS=in.json, run from the folder that holds it: read there, not from us/ (run.sh cds into us/)."""
    py, _rec, inputs = setup
    decoy = US / "in.json"
    assert not decoy.exists()
    r, calls = _run(tmp_path, py, {"INPUTS": inputs.name, "FAKE_PLAN": "RUN C C-abc 1"}, cwd=inputs.parent)
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls[0][3] == f"modes.py plan {inputs} --date 2024-01-01"
    assert {c[1] for c in calls if c[1]} == {str(inputs)}


def test_run_sh_mode_a_lines_are_unchanged():
    """Every line of v3.1.1's run.sh body is still there, in order; the K/C part comes after A has finished. PR-5e:
    mode A's report calls are v3.1.1's, word for word, and the K/C reports are called only after a K/C verdict.
    v3.2.1: mode A's steps 2-5 sit under one test of A_FULL, which is always set without INPUTS. v3.3 PR-A: one K/C
    branch (C's), K's is parked."""
    src = (US / "run.sh").read_text()
    for ln in ('run trace trace_report.py --logs "$L" ${ANSWER_KEY:+--key "$ANSWER_KEY"} --out "$W/report/trace"',
               'run slides slides.py --logs "$L" ${ANSWER_KEY:+--key "$ANSWER_KEY"} --out "$W/report/slides"'):
        assert f"\n{ln}\n" in src and src.index(ln) < src.index('[ -n "$KC" ] || exit 0')
    body = src[src.index("while read -r _ MODE TAG NWIN"):]
    assert body.count('kc_reports "$TAG"') == 1                       # v3.3 PR-A: C's alone (K's branch is parked)
    assert body.index('run "$TAG.verdict" kt_verdict.py') < body.index('kc_reports "$TAG"')
    assert src.index("unset INPUTS INPUTS_MODE") < src.index('-u pick_events.py "$AUDIO"')
    assert src.index("\nA_FULL=1 ") < src.index('if [ -n "$KC" ]; then                       # v3.2: refuse bad')
    assert src.index("run extract step1_extract.py") < src.index('if [ -n "$A_FULL" ]; then') < \
        src.index("\nfirst_search\n")                                  # v3.3: steps 2-4's lines, in a function
    assert src.count('[ -f "$W/pairs.npz" ] || run pairs step2_pairs.py') == 1
    assert src.index('echo "trace:  $W/report/trace/index.html"') < src.index('[ -n "$KC" ] || exit 0') < \
        src.index("while read -r _ MODE TAG NWIN")
    assert src.index("while read -r _ MODE TAG NWIN") < src.index('modes.py passtest "$W/$TAG"')   # PR-5f: K/C only
    assert "decoy" not in src.lower().replace("there are no decoys", "").replace("(no decoys)", "")


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_stopped_pick_with_a_start_writes_the_parked_verdict(tmp_path, setup):
    """v3.3 PR-A: a picker that stops short of two fly-overs on a run with a C run ends there with exit 0: run.sh says
    mode K is parked, writes the verdict (modes.py parked, with the number the picker kept) and runs nothing else (no
    step 1, no K step, no C step, no report). Until v3.3 the K fallback ran here."""
    py, rec, inputs = setup
    (rec / "config.json").unlink()
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_PICK_FAIL": "1", "WITH_A": "1", "FAKE_PLAN": PLAN})
    assert r.returncode == 0, r.stdout + r.stderr
    assert [_step(c) for c in calls] == ["modes.py", "pick_events.py", "modes.py"]
    assert calls[1][1:3] == ["", ""]                               # the pick is mode A's: no INPUTS
    assert calls[2][3] == f"modes.py parked {inputs} --name R --date 2024-01-01 --kept 1" and calls[2][1:3] == ["", ""]
    assert "===== mode K is parked (PARKED_MODE_K.md): not located, the picker kept 1 fly-over(s)" in r.stdout
    assert "===== mode C (C-abc): not run, it needs the picker's two fly-overs" in r.stdout
    assert not (tmp_path / "walk" / "us" / "R" / "K-abc").exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_stopped_pick_without_a_c_run_ends_with_a_verdict(tmp_path, setup):
    """v3.3: with no INPUTS, or every start beyond an hour (no C run), a stopped pick ends run.sh with exit 0 and the
    verdict limit.py writes (until v3.3: exit 1 and no verdict)."""
    py, rec, inputs = setup
    (rec / "config.json").unlink()
    for extra in ({}, {"INPUTS": str(inputs), "FAKE_PLAN": "A needed"}):
        r, calls = _run(tmp_path, py, {"FAKE_PICK_FAIL": "1", **extra})
        assert r.returncode == 0, r.stdout + r.stderr
        assert [_step(c) for c in calls][-2:] == ["pick_events.py", "limit.py"]
        assert calls[-1][3] == "limit.py stop R 2024-01-01 --kept 1"
        assert "the search needs two" in r.stdout and "parked" not in r.stdout
        (tmp_path / "calls.log").unlink()


LIMIT_FAKE = """#!/bin/bash
# stands in for python: records each step; step $FAKE_AT of search $FAKE_SEARCH writes the run limit's marker
S=$(basename "$RECORDING"); [ "$S" = R ] && S=
D=$WALK_DATA/us/R/${INPUTS:+C-abc/}$S; mkdir -p "$D"
echo "${S:--} $2 ${INPUTS:+C}" >> "$FAKE_LOG"
[ "$1" = modes.py ] && [ "$2" = plan ] && printf '%s\\n' "$FAKE_PLAN"
[ "$1" = "-c" ] && echo "said"
[ "$1" = whole_day.py ] && exit "${FAKE_NEEDED:-1}"
if [ "$2" = "$FAKE_AT" ] && [ "$S" = "$FAKE_SEARCH" ]; then
    F=skipped; [ -z "$S" ] && F=stopped
    echo '{"verdict": "not located: too many"}' > "$D/$F.json"
fi
exit 0
"""


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("given", [False, True])
@pytest.mark.parametrize("at", ["step2_pairs.py", "step3_quiet.py", "step4_score.py"])
@pytest.mark.parametrize("search", ["", "S2"])
def test_the_run_limit_ends_the_run_or_leaves_searches_out(tmp_path, setup, given, at, search):
    """v3.3: a first search past the limit ends the run there, with no step 5 and no reports; a later one is left out
    with every one after it, and step 5 runs on the rest."""
    py, rec, inputs = setup
    py.write_text(LIMIT_FAKE)
    (rec / "S3").mkdir()
    (rec / "S3" / "config.json").write_text(json.dumps({"name": "R/S3", "events": []}))
    env = {"FAKE_AT": at, "FAKE_SEARCH": search}
    if given:
        env.update(INPUTS=str(inputs), FAKE_PLAN="RUN C C-abc 1")
    r, _ = _run(tmp_path, py, env)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = [ln.split(" ") for ln in (tmp_path / "calls.log").read_text().splitlines()]
    steps = [(c[0], c[1]) for c in calls if c[1].startswith("step") and c[1] != "step1_extract.py"]
    every = ["step2_pairs.py", "step3_quiet.py", "step4_score.py"]
    upto = every[:every.index(at) + 1]
    if search == "":
        assert steps == [("-", s) for s in upto]
        assert "ends here" in r.stdout and not any(c[1] in ("trace_report.py", "slides.py") for c in calls)
    else:
        assert steps == [("-", s) for s in every] + [("S2", s) for s in upto] + [("-", "step5_holdout.py")]
        assert "search S2 and any after it: left out" in r.stdout
        assert [c[1] for c in calls if c[1] in ("trace_report.py", "slides.py")] == ["trace_report.py", "slides.py"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_picker_crash_is_not_a_stop(tmp_path, setup):
    """PR-5b review: only "the search needs two" is a stop (v3.3 PR-A: the parked verdict); any other picker failure
    ends run.sh with exit 1."""
    py, rec, inputs = setup
    (rec / "config.json").unlink()
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_PICK_CRASH": "1", "FAKE_PLAN": PLAN})
    assert r.returncode == 1 and [_step(c) for c in calls] == ["modes.py", "pick_events.py"], r.stdout
    assert "afg spectrogram failed" in r.stdout and "parked" not in r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_leftover_k_folder_is_ignored(tmp_path, setup):
    """v3.3 PR-A: a K folder made before v3.3 is left alone: with a config.json the C run goes on and nothing runs in
    mode K."""
    py, _rec, inputs = setup
    k = tmp_path / "walk" / "us" / "R" / "K-abc"
    k.mkdir(parents=True)
    (k / "k_base.json").write_text("{}")
    (k / "seeds_k.json").write_text("{}")
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_PLAN": PLAN})
    assert r.returncode == 0, r.stdout + r.stderr
    assert not [c for c in calls if c[2] == "K"] and "===== mode C done" in r.stdout
    assert sorted(p.name for p in k.iterdir()) == ["k_base.json", "seeds_k.json"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_failed_kc_report_ends_with_exit_1(tmp_path, setup):
    """PR-5e: the C run's report fails; its verdict stands, and run.sh ends with exit 1 saying which report failed."""
    py, _rec, inputs = setup
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "FAKE_KC_REPORT_FAIL": "C-abc", "FAKE_PLAN": PLAN})
    assert r.returncode == 1
    assert "the C-abc reports failed" in r.stderr and "===== mode C done" in r.stdout
    assert [_step(c) for c in calls if "--kc" in c[3]] == ["trace_report.py"]   # the subshell stops at the failure
    assert "kt_verdict.py" in [_step(c) for c in calls]


def _finished(tmp_path, mode):
    """A finished C folder (every step's output, the verdict and the reports), made with the heard test:
    evidence_k.json "pass_test": "heard". (v3.3 PR-A: K folders are no longer made.)"""
    w = tmp_path / "walk" / "us" / "R" / f"{mode}-abc"
    files = ["pairs.npz", "pairs_quiet.npz", "ranked.json", "holdout.json", "S2/pairs.npz", "S2/pairs_quiet.npz",
             "S2/ranked.json"]
    for f in files:
        (w / f).parent.mkdir(parents=True, exist_ok=True)
        (w / f).write_text("x")
    (w / "evidence_k.json").write_text(json.dumps({"pass_test": "heard"}))
    (w / "result_k.json").write_text(json.dumps({"pass_test": "heard"}))
    (w / "report" / "slides").mkdir(parents=True)
    return w


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("mode,new", [("C", "pass"), ("C", "off")])
def test_a_finished_kc_folder_is_refused_after_kc_pass_test_changed(tmp_path, setup, mode, new):
    """PR-5f: a finished folder made with the heard test, run again with another KC_PASS_TEST: run.sh refuses it
    (exit 1) before any of its steps, naming the files to delete. With KC_PASS_TEST unchanged it is skipped as before
    (only the check, the verdict and the reports run). v3.3 PR-A: K's case is parked; C is checked with both."""
    py, _rec, inputs = setup
    w = _finished(tmp_path, mode)
    extra = {"FAKE_PLAN": PLAN.replace("2", "1")}
    r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), "KC_PASS_TEST": new, **extra})
    assert r.returncode == 1, r.stdout + r.stderr
    err = r.stderr[r.stderr.index("run.sh: KC_PASS_TEST"):]          # (after the stand-in's missing logs' grep notes)
    assert err.startswith(f"run.sh: KC_PASS_TEST is {new!r} but {w} holds heard/pass evidence made with 'heard' in "
                          "evidence_k.json, result_k.json (")
    assert [ln.strip() for ln in err.splitlines()[1:-1]] == [f"{w}/evidence_k.json", f"{w}/result_k.json",
                                                             f"{w}/report/"]
    kc = [c[3] for c in calls if c[1]]
    assert kc == [f"modes.py passtest {w}"]                          # no K/C step, no verdict, no report
    assert f"===== mode {mode} done" not in r.stdout
    (tmp_path / "calls.log").unlink()
    for v in ({}, {"KC_PASS_TEST": "heard"}):                          # unchanged: skipped as before
        r, calls = _run(tmp_path, py, {"INPUTS": str(inputs), **extra, **v})
        assert r.returncode == 0 and "KC_PASS_TEST" not in r.stderr, r.stdout + r.stderr
        ran = [_step(c) for c in calls if c[1]]                      # (C's reports run without INPUTS)
        assert ran == ["modes.py", "whole_day.py", "kt_verdict.py"]
        assert [_step(c) for c in calls if "--kc" in c[3]] == ["trace_report.py", "slides.py"]
        assert f"===== mode {mode} done" in r.stdout
        (tmp_path / "calls.log").unlink()
