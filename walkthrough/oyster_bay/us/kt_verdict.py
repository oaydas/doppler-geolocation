"""v3.2 modes K and C, the verdict (v3.2.1, PLAN_v3.2-exact §3; PLAN_v3.2 §1.4): a given start is a hypothesis to test.

Read after the run's evidence (kt_evidence.py: WORK/evidence_k.json), with mode A's holdout.json (common.WORK_A)
alongside when mode A ran (run.sh runs its steps 2-5 only with WITH_A=1, or when a start's tolerance exceeds an hour;
its holdout.json may also be there from an earlier run). There are no decoys (PLAN_v3.2-exact §5.4): "located" in K/C
is the same bar as mode A's, one best answer with E[others] < KC_E_OTHERS_MAX and no unheard airframe at it
(kt_evidence.py's own verdict). v3.3: an answer the other fly-overs leave open is located too when its sound fits so
well that luck would match it at the given start less often than that bar (whole_day.py). Then two checks on the
given time:

  1. The offset scan (§1.4 check 2, kt_evidence.offset_scan; fair since v3.2.1): at each of the best answers (up
     to KC_SCAN_TOP), the given start's window ranked against same-width windows of other starts, flagged when it
     does no better than a typical one (p > KC_SCAN_P_MAX). It counts against the given time when it is flagged at
     the best answer and that answer would be "located" (a location rests on its own clock), or when it is flagged
     at every scanned answer (the time explains the evidence nowhere we looked); a flag at the best answer alone is
     noted.
  2. Mode A, when it ran (§1.4 check 3): a conflict when both are "located" and their answers are more than
     KC_CONFLICT_KM apart or their starts more than tau + CLOCK_SLACK apart (answers only, never evidence values).

The table (PLAN_v3.2-exact §3), in order:
  nothing to test (no answer confirms anything)  -> A's verdict if A ran, else "not located (nothing to test at the
                                                    given time)"; K/C's noted                               (row 3)
  offset scan counts against the given time (1.)-> A's verdict if A ran, else "not located"; "the given time is not
                                                    supported; best offset X" (X: the scan's best offset)  (row 4)
  K/C located, A ran and located elsewhere       -> "conflict: given time suspect", both answers listed, nothing
                                                    located                                                 (row 2)
  K/C located (or by its sound: whole_day.py)    -> "located (given time)", A noted if it ran              (row 1)
  K/C not located or ambiguous                   -> A's verdict if A ran, else K/C's                       (row 3)
A rejected time is never combined with other evidence, and nothing is refused: the report warns and falls back.
Logged only (PLAN_v3.2 §1.2 step 6): the audio margin at the best answer and the offset scan's margin (best outside -
best inside).

Writes WORK/result_k.json and prints one "VERDICT (K): ..." (or "(C)") line, then the answers. Modes K and C only.
run.sh gives the verdict on every run (it is cheap, and mode A's result may have appeared since). v3.2 PR-5f:
result_k.json records "pass_test", the heard/pass evidence it was decided on (KC_PASS_TEST, as the evidence_k.json it
read), so run.sh's check before a K/C run (modes.check_pass_test) refuses a finished folder when KC_PASS_TEST changed.
"""

import numpy as np
import whole_day

from common import (
    CLOCK_SLACK,
    DATA,
    KC_CONFLICT_KM,
    KC_PASS_TEST,
    KC_VERSION,
    NAME,
    REC,
    RUN,
    WORK,
    WORK_A,
    dist_m,
    read_json,
    write_json,
)

from modes import describe

A_NOT_RUN = "mode A not run (no holdout.json: run.sh's WITH_A=1 runs it)"
A_STOPPED = "mode A stopped at the picker (the search needs two fly-overs): no mode A result"
A_NO_RESULT = "not located: mode A has no result (no holdout.json)"


def mode_a_answer(hold, a_result=None, a_not_run=A_NOT_RUN):
    """Mode A's verdict and answer from its holdout.json (None: no result). Returns (verdict, answer or None): the
    answer {"lat", "lon", "rec_start_utc"} of its finalist when A says located. Without a holdout.json: a_result, the
    verdict of a mode A that ran but wrote none (step 5 with no finalist), else a_not_run (mode_a_state)."""
    if hold is None:
        return (a_not_run if a_result is None else a_result), None
    v = hold.get("verdict", "")
    if not v.startswith("located") or not hold.get("finalists"):
        return v, None
    r = hold["candidates"][hold["finalists"][0]]
    return v, {"lat": r["lat"], "lon": r["lon"], "rec_start_utc": r["rec_start_utc"]}


def conflicts(kc, a, tau):
    """§1.4 check 3 on answers only: more than KC_CONFLICT_KM apart, or starts more than tau + CLOCK_SLACK apart."""
    d = float(dist_m(kc["lat"], kc["lon"], a["lat"], a["lon"]))
    return d > KC_CONFLICT_KM * 1000.0 or abs(kc["rec_start_utc"] - a["rec_start_utc"]) > tau + CLOCK_SLACK, d


def decide(mode, ev, hold_a, tau, a_result=None, a_not_run=A_NOT_RUN, day=None):
    """The K/C verdict (the docstring's table). ev: the run's evidence; hold_a: mode A's holdout.json (None: none);
    tau: the given start's tolerance; a_result: mode A's verdict when it ran but wrote no holdout.json (mode A ran);
    a_not_run: the text for a mode A that did not run (A_NOT_RUN, or A_STOPPED: mode_a_state); day: whole_day.compare's
    result (None: not made, or nothing to say). Returns the result dict (result_k.json), its "verdict" the text after
    "VERDICT (<mode>): "."""
    by_day = bool(day and day["located"])            # v3.3: the sound alone decides, at an answer with no flag
    i = day["answer"] if by_day else ev.get("best")
    best = ev["answers"][i] if i is not None else None
    kc_ans = None if best is None else {"lat": best["lat"], "lon": best["lon"], "rec_start_utc": best["rec_start_utc"],
                                        "window": best["window"], "p_luck": best["p_luck"],
                                        "evidence": best["evidence"], "members": len(best["members"])}
    scan = ev.get("scan")
    scans = ev.get("scans") or ([scan] if scan else [])
    best_flag = scan is not None and bool(scan["flagged"])
    all_flag = bool(scans) and all(s["flagged"] for s in scans)
    scan_ok = by_day or not (best_flag if ev["verdict"] == "located" else all_flag)
    a_ran = hold_a is not None or a_result is not None
    a_verdict, a_ans = mode_a_answer(hold_a, a_result, a_not_run)
    k_loc = ev["verdict"] == "located" or by_day
    out = {"mode": mode, "pipeline_version": KC_VERSION, "kc_verdict": ev["verdict"], "kc_answer": kc_ans,
           "best_p_luck": ev["best_p_luck"], "e_others": ev["e_others"],
           "scan": None if scan is None else {k: scan.get(k) for k in ("best_offset", "best_in", "best_out",
                                                                         "out_minus_in", "flagged", "tau", "inside",
                                                                         "pad", "p", "rank", "n_windows")},
           "scans": [{k: s.get(k) for k in ("answer", "lat", "lon", "p_luck", "best_offset", "p", "rank", "n_windows",
                                            "flagged")} for s in scans],
           "audio_margin": {"given": (ev.get("audio_margin") or {}).get("top")},
           "whole_day": day,
           "mode_a": {"ran": a_ran, "verdict": a_verdict, "answer": a_ans}, "conflict": None, "located": None,
           "best_outside_region": ev.get("best_outside_region")}
    a_says = f"{a_verdict} (mode A's verdict)"
    if ev["best_p_luck"] >= 1.0 and not by_day:      # nothing to test: no answer confirms anything at the given time
        nothing = "nothing to test at the given time: no answer confirms anything"
        out.update(row=3, verdict=(f"{a_says}; mode {mode}: {ev['verdict']} ({nothing})" if a_ran
                                   else f"not located ({nothing}); mode {mode}: {ev['verdict']}; {a_verdict}"))
        return out
    if not scan_ok:
        why = scan_why(scan) + ("" if len(scans) < 2 or ev["verdict"] == "located"
                                else f", and at the next {len(scans) - 1} answer(s) too")
        out.update(row=4, offset_s=scan["best_offset"],
                   verdict=f"{a_says if a_ran else 'not located'}; the given time is not supported ({why}); best "
                           f"offset {scan['best_offset']:+.0f} s (offset scan)" + ("" if a_ran else f"; {a_verdict}"))
        return out
    if k_loc and a_ans is not None:
        bad, d = conflicts(kc_ans, a_ans, tau)
        out["conflict"] = {"distance_m": d, "start_diff_s": kc_ans["rec_start_utc"] - a_ans["rec_start_utc"],
                           "conflict": bool(bad)}
        if bad:
            out.update(row=2, verdict=f"conflict: given time suspect; nothing located (mode {mode} and mode A are "
                                      f"located {d / 1000:.1f} km apart, starts "
                                      f"{kc_ans['rec_start_utc'] - a_ans['rec_start_utc']:+.0f} s apart)")
            return out
    if k_loc:
        why = "" if not by_day else (f" by its sound: {day['expected']:.2g} wrong pairs of flights expected to fit as "
                                     f"well at the given time ({day['better']} of the day's {day['pairs_day']} do)")
        out.update(row=1, located=kc_ans,
                   verdict=f"located (given time){why}; " + (f"mode A: {a_verdict}" if a_ran else a_verdict))
        return out
    out.update(row=3, verdict=(f"{a_says}; mode {mode}: {ev['verdict']}" if a_ran
                               else f"{ev['verdict']} (mode {mode}'s verdict); {a_verdict}"))
    if best_flag:                                    # noted: the time is supported at another answer, not the best
        ok = next(s for s in scans if not s["flagged"])
        where = f" ({ok['lat']:.3f}, {ok['lon']:.3f}; p = {ok['p']:.2f})" if ok.get("lat") is not None else ""
        out["verdict"] += (f"; the given time does no better than other times at the best answer, but does at answer "
                           f"{ok.get('answer')}{where}")
    return out


def scan_why(scan):
    """The offset scan's flag in words: the rank of the given start's window among same-width windows (v3.2.1), or
    the old peak test's words for a scan made before it."""
    if scan.get("p") is None:
        return f"the offset scan peaks at {scan['best_offset']:+.0f} s, outside +-{scan.get('inside', 0):g} s"
    return (f"at the best answer the given start ranks {scan['rank']} of {scan['n_windows']} same-width stretches of "
            f"time, p = {scan['p']:.2f}")


def same_pass_test(work, ev, mode=None):
    """v3.2 PR-5f: the run's evidence was rated with the heard/pass evidence this run asks for (KC_PASS_TEST;
    evidence_k.json "pass_test", a file from before PR-5f has none and was made by the heard test). run.sh skips an
    existing evidence_k.json, so a folder resumed after KC_PASS_TEST changed would otherwise keep its old evidence (its
    check before a K/C run, modes.check_pass_test, refuses such a folder first). Refuses (SystemExit) naming the files
    to delete."""
    mode = KC_PASS_TEST if mode is None else mode
    want = ev.get("pass_test", "heard")
    if want != mode:
        raise SystemExit(f"kt_verdict.py: KC_PASS_TEST is {mode!r} but the run's evidence was made with {want!r}: "
                         f"delete {work}'s evidence_k.json and result_k.json, then run again")


def given_tau(run):
    """The given start's tolerance (the run's first searched window's, when the given start is another mode's)."""
    ws = [w for w in run["windows"] if w.get("searched", True)]
    return float((ws or run["windows"])[0]["tol"])


def mode_a_state(work_a=None, data=None, name=None, rec=None):
    """(hold_a, a_result, a_not_run) for decide: mode A's holdout.json; when there is none, mode A's verdict if it ran
    anyway (step 5 found no finalist: its log's VERDICT line, or its holdout_diag.json, then A_NO_RESULT); else why it
    did not run: A_STOPPED when the recording has no config.json (the picker stopped: the K fallback), A_NOT_RUN
    otherwise (v3.2.1: mode A's steps 2-5 run only with WITH_A=1 or "A needed")."""
    work_a, data, name, rec = (WORK_A if work_a is None else work_a, DATA if data is None else data,
                               NAME if name is None else name, REC if rec is None else rec)
    if (work_a / "holdout.json").exists():
        return read_json(work_a / "holdout.json"), None, A_NOT_RUN
    log = data / f"{name}.holdout.log"
    v = next((ln[len("VERDICT: "):] for ln in log.read_text().splitlines() if ln.startswith("VERDICT: ")), None) \
        if log.is_file() else None
    if v is not None or (work_a / "holdout_diag.json").exists():
        return None, v or A_NO_RESULT, A_NOT_RUN
    return None, None, (A_NOT_RUN if (rec / "config.json").exists() else A_STOPPED)


def main(argv=None):                                # argv: unused (v3.2.1: no options)
    if RUN is None:
        raise SystemExit("kt_verdict.py is mode K's and C's: set INPUTS to an inputs.json")
    ev = read_json(WORK / "evidence_k.json")
    same_pass_test(WORK, ev)
    hold_a, a_result, a_not_run = mode_a_state()
    tau = given_tau(RUN)
    res = decide(RUN["mode"], ev, hold_a, tau, a_result, a_not_run, whole_day.compare(WORK, WORK_A, ev))
    res["run"] = describe(RUN)
    res["pass_test"] = ev.get("pass_test", "heard")   # v3.2 PR-5f: the evidence's mode (same_pass_test: KC_PASS_TEST)
    write_json(WORK / "result_k.json", res, indent=1, default=float)
    print(f"VERDICT ({RUN['mode']}): {res['verdict']}")
    a = res["kc_answer"]
    if a is not None:
        print(f"  mode {RUN['mode']} best answer: {a['lat']:.5f}, {a['lon']:.5f}, recording start "
              f"{np.datetime64(int(round(a['rec_start_utc'])), 's')} UTC, window {a['window']}; p_luck "
              f"{a['p_luck']:.4g}, E[others] {res['e_others']:.3f}; own verdict: {res['kc_verdict']}")
    if not res["scans"]:
        print("  offset scan: not run")
    for s in res["scans"]:
        at = "" if s.get("lat") is None else f" ({s['lat']:.5f}, {s['lon']:.5f}, p_luck {s['p_luck']:.3g})"
        print(f"  offset scan at answer {s.get('answer')}{at}: "
              + (f"rank {s['rank']} of {s['n_windows']}, p = {s['p']:.2f}" if s.get("p") is not None else "")
              + (", FLAGGED" if s["flagged"] else ", supported") + f", best {s['best_offset']:+.0f} s")
    d = res["whole_day"]
    print("  against the whole day: " + ("not compared" if d is None else
          f"{d['better']} of {d['pairs_day']} pairs of flights sound as good, {d['pairs']} are at the given time: "
          f"{d['expected']:.2g} expected by luck"))
    am = res["audio_margin"]
    print("  audio margin (reported only): " + ("none" if am["given"] is None else f"{am['given'] * 100:.1f} %"))
    ma = res["mode_a"]
    if ma["answer"] is not None:
        print(f"  mode A: {ma['verdict']}: {ma['answer']['lat']:.5f}, {ma['answer']['lon']:.5f}, recording start "
              f"{np.datetime64(int(round(ma['answer']['rec_start_utc'])), 's')} UTC")
    else:
        print(f"  mode A: {ma['verdict']}")
    if res.get("best_outside_region"):
        b = res["best_outside_region"]
        print(f"  best answer outside the region: {b['lat']:.5f}, {b['lon']:.5f}, p_luck {b['p_luck']:.4g}")


if __name__ == "__main__":
    main()
