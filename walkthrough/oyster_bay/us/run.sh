#!/bin/bash
# One recording, end to end: pick the fly-overs, steps 1-5, then the trace report and the slide deck.
# v3: steps 2-4 run once per search (pairs of fly-overs); step 5 checks every search's finalists.
#
#   WALK_DATA=/folder/with/10GB ./run.sh NAME AUDIO DATE [ANSWER_KEY.json]   (unset: FLYOVER_DATA)
#   v3.1 option, when the start time is known: START_UTC=2024-01-01T12:00:00.0 [CLOCK_TOL=3] ./run.sh ...
#   PYTHON=/path/to/python picks the interpreter (default python3); REC_ROOT=/folder reads and writes
#   /folder/NAME/ instead of recordings/NAME/ (dev/regress.py runs on copies outside the tree)
#   FROZEN=1 (a blind run) refuses to start while any quiet-check setting is overridden from the environment
#   (QUIET_*, HEARD_*, EVENT_EXEMPT_S, STEP4_PRUNE, KC_PASS_TEST: the names common.frozen_overrides() returns)
#   v3.2.1 (PLAN_v3.2-exact): INPUTS=/path/inputs.json (what is known about the start: modes.py) adds the run it
#   selects. Every start whose tolerance is up to an hour, exact times too, is searched by mode C (v3.1's pair search
#   over the clock windows). v3.3 PR-A: mode K is parked (PARKED_MODE_K.md; its run.sh parts, as they stood, are in
#   parked/mode_k/run_k.sh.txt). Until v3.3 it was the fallback when the picker stopped short of two fly-overs ("the
#   search needs two" in its log) over the starts with a tolerance up to 15 s. Now a picker that stops that way ends
#   run.sh with exit 0 and the verdict "not located": with a C run in its folder (modes.py parked:
#   <C folder>/result_k.json, no location), else in $WALK_DATA/us/NAME/stopped.json (limit.py stop). Any other picker
#   failure ends run.sh with exit 1.
#   v3.3, the run limit (limit.py): steps 2-4 count their work before doing it. A first search that would pass the
#   limit writes stopped.json (the verdict) and mode A, or the C run, ends there; a later one (S<k>) writes
#   S<k>/skipped.json, it and any after it are left out, and step 5 judges the searches made. outcome.py turns any
#   ending into one line. The C run reuses mode A's picker output and
#   step 1 and writes $WALK_DATA/us/NAME/C-<hash>/ and $WALK_DATA/NAME.C-<hash>.<step>.log, never A's files (<hash>:
#   salted by $WALK_DATA/.kc_salt, which must not be shared). A relative INPUTS is read from the caller's folder. It
#   then rates its finalists (kt_evidence.py) and gives its verdict (kt_verdict.py: "VERDICT (C): ...",
#   C-<hash>/result_k.json), on every run (cheap: mode A's result may have appeared since), with mode A's when mode A
#   ran. There are no decoys. With INPUTS, mode A's steps 2-5 and reports run only with WITH_A=1 (also true or yes;
#   0, false, no or empty: not) or when a start's tolerance exceeds an hour (modes.py plan says "A needed"); its
#   picker and step 1 always run. Without INPUTS this script runs mode A exactly as before (WITH_A is not read).
#   PR-5e: after each C run's verdict, its reports (mode A's when mode A has a result, then the C section:
#   trace_report.py and slides.py --kc) in $WALK_DATA/us/NAME/C-<hash>/report/. PR-5f: before each C run's first
#   step, `modes.py passtest` refuses (exit 1) a folder whose evidence_k.json or result_k.json was made under another
#   KC_PASS_TEST than this run's
#   (finished steps are skipped, so it would keep the old evidence and reports); the message names the files to delete.
#
# NAME names the run (recordings/NAME/ is created by the picker), AUDIO is the audio file, DATE its UTC date
# (YYYY-MM-DD). The answer key is for grading only: leave it out for a blind run, and run again with it
# afterwards to add the grading (finished steps are skipped; only the reports are rebuilt).
#
# Logs:    $WALK_DATA/NAME.<step>.log
# Timing:  $WALK_DATA/NAME.timing.tsv  (v3.3 PR-E1: every step's seconds, appended; this run's table at the end)
# Reports: $WALK_DATA/us/NAME/report/slides/index.html  (the deck: every flight in the US down to one spot)
#          $WALK_DATA/us/NAME/report/trace/index.html   (every step with its equations and code)
# Delete a step's output in $WALK_DATA/us/NAME/ to run that step again.
set -u
NAME=${1:?usage: run.sh NAME AUDIO DATE [ANSWER_KEY]}; AUDIO=${2:?audio file}; DATE=${3:?UTC date}; KEY=${4:-}
if [ "${FROZEN:-}" = 1 ]; then              # the same names as common.frozen_overrides()
    OVR=$(compgen -e | grep -E '^(QUIET_|HEARD_)|^EVENT_EXEMPT_S$|^STEP4_PRUNE$|^KC_PASS_TEST$' | sort | tr '\n' ' ')
    [ -z "$OVR" ] || { echo "run.sh: FROZEN=1, but the environment overrides frozen settings: ${OVR}unset them" >&2
                       exit 2; }
fi
KC=${INPUTS:-}; unset INPUTS INPUTS_MODE   # v3.2: mode A never reads inputs.json, only the K/C runs do
WALK_DATA=${WALK_DATA:-${FLYOVER_DATA:-}}   # v3.2 PR-3: unset, $FLYOVER_DATA (as common.py)
: "${WALK_DATA:?set WALK_DATA (or FLYOVER_DATA) to a folder with ~10 GB free}"
U=$(cd "$(dirname "$0")" && pwd)
# REC_ROOT (optional): the folder that holds recordings/NAME/, e.g. outside the tree for dev/regress.py's copies
RECS=${REC_ROOT:-$U/recordings}
case $RECS in /*|[A-Za-z]:[/\\]*) ;; *) RECS=$PWD/$RECS ;; esac   # absolute, or a Windows drive path
[ -n "${REC_ROOT:-}" ] && export REC_ROOT=$RECS
export WALK_DATA RECORDING=$RECS/$NAME
[ -n "$KEY" ] && export ANSWER_KEY=$(realpath "$KEY")
if [ -n "$KC" ]; then                       # v3.2: a relative INPUTS is the caller's, resolved before the cd below
    KC_DIR=$(cd "$(dirname "$KC")" && pwd) || exit 2   # no realpath (macOS before 13 has none); a missing
    KC=$KC_DIR/$(basename "$KC")                       # folder stops here, exit 2
fi
W=$WALK_DATA/us/$NAME
L=$WALK_DATA/$NAME
cd "$U" || exit 9
A_FULL=1                                    # mode A's steps 2-5 and reports (always without INPUTS)
KC_RUNS=""                                  # set only from INPUTS' plan, never from the caller's environment
if [ -n "$KC" ]; then                       # v3.2: refuse bad inputs before mode A spends its time
    case $(tr '[:upper:]' '[:lower:]' <<< "${WITH_A:-}") in   # v3.2.1: mode A alongside a K/C run, only when asked
        1|true|yes) A_FULL=1 ;;
        ""|0|false|no) A_FULL="" ;;
        *) echo "run.sh: WITH_A=$WITH_A: give 1 (also true, yes) to run mode A's steps 2-5 too, or 0 (false, no," \
                "empty) not to" >&2; exit 2 ;;
    esac
    KC_PLAN=$("${PYTHON:-python3}" modes.py plan "$KC" --date "$DATE") || exit 2
    KC_PLAN=$(tr -d '\r' <<< "$KC_PLAN")    # Windows (Git Bash): Python writes CRLF into the pipe
    KC_RUNS=$(grep '^RUN ' <<< "$KC_PLAN")  # v3.2.1: the C run (v3.3 PR-A: no K fallback, mode K is parked)
    grep -qx "A needed" <<< "$KC_PLAN" && A_FULL=1   # a start beyond an hour: mode A covers it
fi

# v3.3 PR-E1: every step's seconds, appended to $L.timing.tsv (beside the logs, outside $W, so dev/golden.py never
# hashes it): run id (this run.sh's UTC start), step, seconds, status (ok, failed, stopped; "part" for a step's own
# split, e.g. step 1's download and extract, which the totals leave out). The table for this run is printed at exit.
TIMING=$L.timing.tsv
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
export RUN_TIMING=$TIMING RUN_ID             # step1_extract.py adds its download/extract split
timing() { printf '%s\t%s\t%s\t%s\n' "$RUN_ID" "$1" "$2" "$3" >> "$TIMING"; }
timing_table() {
    grep -q "^$RUN_ID	" "$TIMING" 2>/dev/null || return 0
    echo "===== timing (s; this run's rows in $TIMING)"
    awk -F'\t' -v id="$RUN_ID" -v wall="$SECONDS" '$1 == id {
        printf "  %-34s %7s  %s\n", $2, $3, $4
        if ($4 != "part") t += $3; if ($2 ~ /\.download$/) d += $3 }
        END { printf "  %-34s %7d\n  %-34s %7d\n  %-34s %7d\n", "steps", t, "steps without the ADS-B download",
              t - d, "run.sh wall clock", wall }' "$TIMING"
}
trap timing_table EXIT

run() {
    local step=$1 t0=$SECONDS; shift
    echo "===== $step $(date -u +%H:%M:%S)"
    "${PYTHON:-python3}" -u "$@" > "$L.$step.log" 2>&1 || { timing "$step" $((SECONDS - t0)) failed
                                                         tail -8 "$L.$step.log"; exit 1; }
    timing "$step" $((SECONDS - t0)) ok
}

# the whole day's first search (the strongest pair of fly-overs): mode A's, and what a given start is compared with
first_search() {
    [ -f "$W/pairs.npz" ] || run pairs step2_pairs.py
    grep -E "survive|strips" "$L.pairs.log"
    left_out "$W" || [ -f "$W/pairs_quiet.npz" ] || run quiet step3_quiet.py
    left_out "$W" || grep -E "pairs pass" "$L.quiet.log"
    left_out "$W" || [ -f "$W/ranked.json" ] || run score step4_score.py
    left_out "$W" || grep -A3 "reproduce the traced" "$L.score.log" | cut -c1-160
}

left_out() { [ -f "$1/stopped.json" ] || [ -f "$1/skipped.json" ]; }   # v3.3 (limit.py): past the run limit

A_STOP=""                                   # set when the picker keeps fewer than two fly-overs: nothing to search
if [ ! -f "$RECORDING/config.json" ]; then
    echo "===== pick $(date -u +%H:%M:%S)"
    T0=$SECONDS
    if "${PYTHON:-python3}" -u pick_events.py "$AUDIO" --name "$NAME" --date "$DATE" \
        ${START_UTC:+--start-utc "$START_UTC"} ${CLOCK_TOL:+--clock-tol "$CLOCK_TOL"} > "$L.pick.log" 2>&1; then
        timing pick $((SECONDS - T0)) ok
    elif grep -q "the search needs two" "$L.pick.log"; then
        timing pick $((SECONDS - T0)) stopped; tail -3 "$L.pick.log"; A_STOP=1
    else
        timing pick $((SECONDS - T0)) failed; tail -8 "$L.pick.log"; exit 1   # any other failure: as run()
    fi
fi
if [ -n "$A_STOP" ]; then                   # v3.3: "not located" is an answer, so this ends with exit 0 (until v3.3
    KEPT=$(grep -oE "only [0-9]+ usable" "$L.pick.log" | grep -oE "[0-9]+" | tail -1)    # exit 1 without a start)
    if [ -n "${KC_RUNS:-}" ]; then          # a start is given: mode C's folder gets the verdict (modes.py parked)
        echo "===== mode K is parked (PARKED_MODE_K.md): not located, the picker kept ${KEPT:-0} fly-over(s)"
        while read -r _ MODE TAG _; do
            [ -z "${MODE:-}" ] || echo "===== mode $MODE ($TAG): not run, it needs the picker's two fly-overs"
        done <<< "$KC_RUNS"
        "${PYTHON:-python3}" modes.py parked "$KC" --name "$NAME" --date "$DATE" --kept "${KEPT:-0}" || exit 1
    else
        "${PYTHON:-python3}" limit.py stop "$NAME" "$DATE" --kept "${KEPT:-0}" || exit 1
    fi
    exit 0
fi
grep -E "KEEP|search events" "$L.pick.log" | cut -c1-150
run extract step1_extract.py
if [ -n "$A_FULL" ]; then                   # v3.2.1: with INPUTS, only with WITH_A=1 or "A needed" (not indented)
first_search
if left_out "$W"; then                      # v3.3: the first search is past the run limit: that is the answer
echo "===== mode A ends here: $("${PYTHON:-python3}" -c "import json,sys; print(json.load(open(sys.argv[1]))['verdict'])" "$W/stopped.json")"
else
# v3: the other searches (pairs of fly-overs; recordings/NAME/S<k>/config.json), each holding out the rest
for SUB in "$RECORDING"/S*/; do
    [ -f "$SUB/config.json" ] || continue
    k=$(basename "$SUB"); MAIN_REC=$RECORDING; export RECORDING=${SUB%/}
    echo "----- search $k: $("${PYTHON:-python3}" -c "import json,sys; print(' + '.join(json.load(open(sys.argv[1]))['events']))" "$SUB/config.json")"
    [ -f "$W/$k/pairs.npz" ] || run "$k.pairs" step2_pairs.py
    grep -E "survive" "$L.$k.pairs.log"
    left_out "$W/$k" || [ -f "$W/$k/pairs_quiet.npz" ] || run "$k.quiet" step3_quiet.py
    left_out "$W/$k" || grep -E "pairs pass" "$L.$k.quiet.log"
    left_out "$W/$k" || [ -f "$W/$k/ranked.json" ] || run "$k.score" step4_score.py
    left_out "$W/$k" || grep -A1 "reproduce the traced" "$L.$k.score.log" | cut -c1-160
    export RECORDING=$MAIN_REC
    left_out "$W/$k" && { echo "----- search $k and any after it: left out (the run limit)"; break; }
done
[ -f "$W/holdout.json" ] || run holdout step5_holdout.py
grep -E "^VERDICT|^  finalist" "$L.holdout.log"
run trace trace_report.py --logs "$L" ${ANSWER_KEY:+--key "$ANSWER_KEY"} --out "$W/report/trace"
run slides slides.py --logs "$L" ${ANSWER_KEY:+--key "$ANSWER_KEY"} --out "$W/report/slides"
echo "===== done $(date -u +%H:%M:%S)"
echo "slides: $W/report/slides/index.html"
echo "trace:  $W/report/trace/index.html"
fi                                          # v3.3: end of a first search within the limit
else
echo "===== mode A: steps 2-5 not run (the given start is searched by mode C; WITH_A=1 runs mode A too)"
fi                                          # v3.2.1: end of mode A's steps 2-5
[ -n "$KC" ] || exit 0

# ---- v3.2 PR-5e: one C run's reports, after its verdict: mode A's report as above (when mode A has a result),
# followed by the C section (--kc), in $W/$TAG/report/{trace,slides}/. They read mode A's files, so they run without
# INPUTS. Without mode A's result (v3.2.1 skipped its steps 2-5) the reports are the C part alone
kc_reports() {
    local tag=$1
    ( unset INPUTS INPUTS_MODE
      run "$tag.trace" trace_report.py --logs "$L" ${ANSWER_KEY:+--key "$ANSWER_KEY"} --kc "$W/$tag" \
          --out "$W/$tag/report/trace"
      run "$tag.slides" slides.py --logs "$L" ${ANSWER_KEY:+--key "$ANSWER_KEY"} --kc "$W/$tag" \
          --out "$W/$tag/report/slides" ) || { echo "run.sh: the $tag reports failed (its verdict stands in" \
          "$W/$tag/result_k.json); the other K/C runs go on, and run.sh ends with exit 1" >&2; KC_REPORTS_FAILED=1
          return; }
    echo "slides: $W/$tag/report/slides/index.html"
    echo "trace:  $W/$tag/report/trace/index.html"
}
KC_REPORTS_FAILED=""

# ---- v3.2 (PLAN_v3.2 §1, PR-5a): the run inputs.json selects ("RUN C <tag> <windows>" from modes.py)
while read -r _ MODE TAG NWIN; do
    [ -n "${MODE:-}" ] || continue
    echo "===== mode $MODE ($TAG, $NWIN clock window(s)): $W/$TAG/"
    export INPUTS=$KC INPUTS_MODE=$MODE
    "${PYTHON:-python3}" modes.py passtest "$W/$TAG" || exit 1       # v3.2 PR-5f: evidence of another KC_PASS_TEST
    [ -f "$W/$TAG/pairs.npz" ] || run "$TAG.pairs" step2_pairs.py
    grep -E "survive|strips" "$L.$TAG.pairs.log"
    left_out "$W/$TAG" || [ -f "$W/$TAG/pairs_quiet.npz" ] || run "$TAG.quiet" step3_quiet.py
    left_out "$W/$TAG" || grep -E "pairs pass" "$L.$TAG.quiet.log"
    left_out "$W/$TAG" || [ -f "$W/$TAG/ranked.json" ] || run "$TAG.score" step4_score.py
    left_out "$W/$TAG" || grep -A3 "reproduce the traced" "$L.$TAG.score.log" | cut -c1-160
    if left_out "$W/$TAG"; then             # v3.3: the first search is past the run limit: that is the answer
        echo "===== mode $MODE ends here (verdict in $W/$TAG/stopped.json)"
        unset INPUTS INPUTS_MODE
        continue
    fi
    for SUB in "$RECORDING"/S*/; do
        [ -f "$SUB/config.json" ] || continue
        k=$(basename "$SUB"); MAIN_REC=$RECORDING; export RECORDING=${SUB%/}
        echo "----- $TAG search $k"
        [ -f "$W/$TAG/$k/pairs.npz" ] || run "$TAG.$k.pairs" step2_pairs.py
        left_out "$W/$TAG/$k" || [ -f "$W/$TAG/$k/pairs_quiet.npz" ] || run "$TAG.$k.quiet" step3_quiet.py
        left_out "$W/$TAG/$k" || [ -f "$W/$TAG/$k/ranked.json" ] || run "$TAG.$k.score" step4_score.py
        export RECORDING=$MAIN_REC
        left_out "$W/$TAG/$k" && { echo "----- search $k and any after it: left out (the run limit)"; break; }
    done
    [ -f "$W/$TAG/holdout.json" ] || run "$TAG.holdout" step5_holdout.py
    grep -E "^VERDICT|^  finalist" "$L.$TAG.holdout.log" | sed "s/^/[mode $MODE, v3.1.1's rule, unchecked] /"
    [ -f "$W/$TAG/evidence_k.json" ] || run "$TAG.evidence" kt_evidence.py
    grep -E "^best p_luck|^offset scan" "$L.$TAG.evidence.log" | cut -c1-200
    if [ ! -f "$W/ranked.json" ] && "${PYTHON:-python3}" whole_day.py needed "$W/$TAG"; then   # v3.3
        echo "----- the whole day, to see how often luck sounds as good (whole_day.py)"
        ( unset INPUTS INPUTS_MODE; export LIMIT_WITH=$W/$TAG; first_search ) || exit 1
        rm -f "$W/stopped.json"             # past this run's limit: compared with nothing; not mode A's verdict
    fi
    run "$TAG.verdict" kt_verdict.py        # v3.2.1: on every run (no decoys), with mode A's result if any
    grep -E "^VERDICT|^  " "$L.$TAG.verdict.log" | cut -c1-240
    kc_reports "$TAG"                       # v3.2 PR-5e
    unset INPUTS INPUTS_MODE
    echo "===== mode $MODE done $(date -u +%H:%M:%S) (verdict in $W/$TAG/result_k.json)"
done <<< "$KC_RUNS"
[ -z "$KC_REPORTS_FAILED" ] || exit 1      # v3.2 PR-5e: a K/C report failed (said above); every verdict is written
