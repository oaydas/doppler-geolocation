"""The pipeline's frozen settings, in one place (v3.2 PR-3). Change them only between tests, never during one.

This module does no I/O: it reads no config, no environment and no file, and creates nothing, so any script may
import it (the picker, common.py, dev/golden.py and dev/regress.py, which cannot import common.py because common.py
reads a recording's config when it is imported). common.py re-exports every name here, so `from common import X`
keeps working. The quiet check's experiment settings (QUIET_*, HEARD_*, EVENT_EXEMPT_S) are read from the
environment by common._env; their defaults are QUIET_DEFAULTS below, and the values a run uses are common's.

Moving a setting here changes no value: each is the number the step had before, with its comment and source.
"""

PIPELINE_VERSION = "v3.3"                # written to WORK/VERSION; a step refuses a WORK made by another version. A
                                         # change that can change a result bumps it. v3.3: the run limit (limit.py)
                                         # may leave searches out; v3.1.1 until then
LEGACY_VERSION = "v3.1"                  # what made a WORK that has outputs but no VERSION: VERSION is new in v3.2
                                         # PR-3, so only v3.1 (or an earlier version) can have made it. A label, not
                                         # a setting: it stays "v3.1" when PIPELINE_VERSION is bumped
KC_VERSION = "v3.3"                      # the version of a given start's outputs (WORK/C-<hash>/VERSION,
                                         # holdout.json, result_k.json). PIPELINE_VERSION's since v3.3 (v3.2.1 before)

# ---- v3.2 modes (modes.py; PLAN_v3.2 §1, "Mode boundaries"; v3.3 PR-A: mode K is parked, below) ------------
C_MAX_TOL = 3600.0                       # s, largest start tolerance of mode C (inclusive): v3.2.1, every start up to
                                         # it is C's (exact times too); beyond it mode A is needed (choice, PLAN_v3.2
                                         # §1: C's clock filter keeps about 2 (tau + t_tol + 4 s) / 50,000 s of the
                                         # wrong pairs, 1/7 at 1 h)

# ---- physics and the map ------------------------------------------------------------------------------------
C = 343.0                                # m/s, speed of sound (afg's default)
CONUS = (24.0, -125.0, 50.0, -66.0)      # lat_min, lon_min, lat_max, lon_max
GEOID_N = -30.0                          # geoid height, m (CONUS -8..-50): ADS-B GNSS heights are ellipsoidal
V_MAX = 150.0                            # m/s, fastest usable fly-over: afg physics.plausibility's v_max default, so a
                                         # faster fit is flagged implausible and the picker drops it
V_WINDOW = 1.24                          # afg's narrowest speed window, relative: afg/physics.py search_constraints
                                         # gives a fit at v the window up to v + dv, dv >= v x (v_rel_margin 0.20 +
                                         # c_rel_uncert 0.04, its defaults), so >= 1.24 v. Reused, not fitted to any
                                         # clip (PLAN_v3.2 4b)

# ---- the picker (pick_events.py) ----------------------------------------------------------------------------
MAX_TRY = 25                             # every falling detection up to this many: faint real passes rank low
PARTNER_GAP = 1200.0                     # s, v2: the second search fly-over is the strongest within this of the first
MERGE_GAP = 5.0                          # s, v3: touching boxes are also tried as one
SAME_DT, SAME_DV = 8.0, 0.25             # v3: same pass = heard closest within 8 s, speeds within 25 %
MAX_SEARCHES = 6                         # v3: pairs of fly-overs searched
MIN_FLY_MULTI = 5                        # v3.1: extra searches only with >= 5 kept fly-overs (each then keeps >= 3
                                         # hold-outs); with fewer, one hold-out per search is too weak
KEEP_REL_RMS = 0.01                      # a kept fit's residual is at most 1 % of its pitch (doppler-locate: real
                                         # passes <= 0.5 %, junk >= 1.2 %)
V_MIN = 30.0                             # m/s, slowest kept fly-over (choice, as in v1-v3.1; the fastest is V_MAX)
D_MIN = 150.0                            # m, nearest kept fly-over (choice, as in v1-v3.1)
MIN_POINTS = 25                          # traced points a kept fit needs (choice, as in v1-v3.1)

# ---- the run limit (limit.py, v3.3) ------------------------------------------------------------------------------
MIN_FLYOVERS = 2                         # a search needs two fly-overs
RUN_LIMIT_S = 1500.0                     # predicted s (the user's "20 to 30 minutes"): the middle of it, so a computer
                                         # a fifth slower than the one measured still ends by 30
RUN_COST_S = {                           # what the prediction is made of: s, or s per unit. Measured 2026-12-22 on 4
                                         # cores: Oyster Bay's six searches and two test clips
    "fixed": 360.0,                      # reading the day's flights (steps 1 and 2), the hold-out check, the reports
    "given": 260.0,                      # more with a given start: the evidence at it and at other times (kt_evidence)
    "audio_s": 0.05,                     # per second of recording: spectrograms, detection and tracing (the picker)
    "search": 30.0,                      # per search: loading the flights in steps 2 to 4
    "pairs": 1e-7,                       # step 2, per pair of flight samples within reach
    "quiet": 0.001,                      # step 3, per pair of flights
    "score": 1 / 5000,                   # step 4, per spot (coarse pass): 1/4300 to 1/6750 measured
    "fine": 0.55,                        # step 4, per pair of flights refined (at most TOP_PAIRS)
}

# ---- step 2: pairs of flights -------------------------------------------------------------------------------
PAIR_CLASSES = ("prop", "unknown")       # the two fly-overs are propeller tones
GAP_TOL = 12.0                           # s, time between the two fly-overs (fit error + 4 s sampling)
R_MAX = 9500.0                           # m, horizontal reach of a fly-over
MIN_CROSS_DEG = 15.0                     # tracks crossing at less than this give a strip, not a point
ALIGN_TOL = 400.0                        # m, near-parallel pairs: B within this of abeam on A's line (4 s samples)

# ---- step 3: the quiet check --------------------------------------------------------------------------------
QUIET_R = {"prop": 3000.0, "unknown": 3000.0, "rotor": 2500.0}   # afg's thresholds; jets make no
GUARD = 25.0                             # prop tone and are not counted (as in dopplertrack and doppler-locate)
HOLD_HALF = 100.0                        # s, audible half-span assumed around a hold-out fly-over
DET_PAD = 30.0                           # s, around every detection box: something tonal was heard there
UNKNOWN_JET_GS = V_MAX * V_WINDOW        # m/s: heard mode leaves out "unknown" aircraft whose median ground speed is
                                         # above this (jets with no type code). V_MAX = afg's plausibility v_max (the
                                         # fastest fit the picker keeps), 1.24 = afg's search-window floor (20 % +
                                         # 4 %): PLAN_v3.2.md 4b's bound (step 5's HOLD_V[1]), reused, not fitted to any
                                         # clip
# Defaults of the heard check's experiment settings (QUIET.md); common.py reads each from the environment with
# these defaults (common._env), and a blind run refuses any override.
QUIET_DEFAULTS = {
    "QUIET_MODE": "v2",                  # "v2" is the frozen baseline: time masks only; "heard" asks each aircraft
    "HEARD_Z": 5.0,                      # "heard" = this many null sigmas above the wrong-time median
    "HEARD_INJECT_DB": 8.0,              # dB of the test tone: the faintest firm heard passes were 6-9 dB
                                         # (measured on dev clips, so not a blind setting yet: QUIET.md)
    "HEARD_TONE": "whole",               # test tone over the whole pass; "halves" is stricter, "whole-z" looser
    "HEARD_MIN_S": 20.0,                 # s of usable curve needed: less is a glimpse, not a pass
    "HEARD_STEADY_S": 20.0,              # s, steady tones removed first (afg's curve-matching view); 0 = keep
    "HEARD_SITE_OFFSETS": "0:1,500:8,1000:8",   # radius_m:points; a pair's spot is 0.4-1.6 km off
    "HEARD_MASK_BOXES": False,           # True also masks hold-outs and boxes as v2 does (comparison only)
    "EVENT_EXEMPT_S": 180.0,             # an event aircraft is excused only this near its event: a return counts
                                         # (unsourced choice: QUIET.md, "Where the numbers come from")
    "QUIET_KEEP_V2": True,               # heard mode also applies the v2 rule: it never passes a pair v2 rejects
    "QUIET_MIN_UNHEARD": 1,              # unheard airframes that reject a spot (1 = v2's hard veto)
    "QUIET_MIN_ELEV_DEG": 0.0,           # skip aircraft this low above the horizon (0 = off: unproven)
}

# ---- step 4: scoring ----------------------------------------------------------------------------------------
NODE_STEP = 400.0                        # m, scoring grid around each pair's crossing point
NODE_HALF = 4                            # +-4 steps = +-1.6 km (9 x 9 nodes)
F_REL = 0.08                             # pitch sweep: straight-line fits miss f0 by up to ~6 % (doppler-locate)
TOP_PAIRS = 100                          # pairs refined by afg's fine pass (v3: 40 -> 100; TS01's true pair was
                                         # coarse rank 37, inside v2's cut by 3)

# ---- step 5: hold-outs and the verdict ----------------------------------------------------------------------
HOLD_TOL, HOLD_R = 15.0, 10000.0         # s, m: a hold-out's match (heard within this time, plane within this range)
HOLD_V = (15.0, V_MAX * V_WINDOW)        # m/s, the matched plane's ADS-B ground speed. The bottom, 15 m/s (v1-v3.1),
                                         # keeps slow helicopters. v3.1.1 (PLAN_v3.2 4b): the top was 120 m/s (v1-v3.1),
                                         # below the 150 m/s fits the picker keeps, so a turboprop-speed hold-out could
                                         # never confirm; it is now V_MAX x V_WINDOW = 186 m/s, where afg's own search
                                         # window for a fit at V_MAX ends at its narrowest. The luck null uses the
                                         # same window, so a hold-out's q pays for the wider one
D_MAX = HOLD_R                           # m, v3: farthest usable fly-over (= step 5's match radius; v1-v2: 15 km)
N_CHECK = 25                             # top distinct pairs per search given the hold-out check (v3: 15 -> 25)
CLOCK_SLACK = 4.0                        # s, ADS-B samples are 4 s apart (step 2) / afg's clock refinement
STEP_MAX = 0.25                          # v3: largest engine-pitch step allowed at closest approach (power change)
STEP_GATE_VZ, STEP_GATE_V = 1.5, 1.25    # v3: ...allowed only if ADS-B climb rate changes >= 1.5 m/s across the
                                         # pass, or the fly-over's fitted speed is >= 1.25 x the plane's speed
E_OTHERS_MAX = 0.05                      # "located" needs fewer than this many other answers expected to reach the best
                                         # one's p_luck by luck. v3.1 to v3.2.1 took 0.5: on made-up recordings where
                                         # every answer is wrong, 0.5 still calls about 1 in 5 "located" and 0.05 about
                                         # 1 in 60 (tests/test_kt_evidence.py). Changed (v3.3) after 0.5 "located"
                                         # Oyster Bay's automatic run 53 km from the answer, with 0.27 expected

# ---- v3.2 mode K's fits, shared with mode C's evidence (kt_fits.py; PLAN_v3.2 §1.2, PR-5b) -------------------
K_MIN_NEFF = 8.0                         # a K fit (seed or hold-out) needs afg's n_eff >= 8 (choice, PLAN_v3.2 PR-5:
                                         # 4 fit parameters + 4 degrees of freedom; sigma is then good to about 35 %)
K_V_MAX_C = 0.5                          # junk guard: a K fit's speed below 0.5 c (choice, PLAN_v3.2 PR-5b: a tracer
                                         # in noise or across harmonics fits v near c; afg's own bound is 0.85 c)
FIT_D_BOUNDS = (5.0, 60000.0)            # m, afg physics.fit_linear's bounds on d (inline there; a test reads them):
                                         # a fit that ends on one has no curvature to measure, junk guard
FIT_BOUND_REL = 1e-3                     # "at a bound" = within 0.1 % of it (choice: least_squares stops on or a hair
                                         # inside an active bound)
K_GROUP_GAP = 2 * HOLD_TOL               # s, hold-outs heard closer together than this form one group (their
                                         # +-HOLD_TOL windows overlap): one test, scored as the best of the group, its
                                         # null one shared shift (PLAN_v3.2 §1.2 step 2; PR-5's "grouping window
                                         # 2 x HOLD_TOL = 30 s")
# ---- v3.2 modes K and C: evidence, wrong-input checks, verdict (kt_evidence.py, kt_verdict.py; PLAN_v3.2
# §1.2 steps 4-6, §1.3, §1.4, PR-5c) --------------------------------------------------------------------------
K_SHIFT_RANGE = (120.0, 900.0)           # s, the luck null's wrong times: step 5's existing shift range
                                         # (step5_holdout.SHIFTS, uniform 120-900 s either way)
K_SHIFT_STEP = 2 * HOLD_TOL              # s, 30 s grid: shifted +-HOLD_TOL windows never overlap (PLAN_v3.2 PR-5:
                                         # "52 shifts = 2 x (900 - 120) / 30"); the centres 135, 165, .., 885 s either
                                         # way tile 120..900 s exactly (kt_evidence.K_SHIFTS, shift_grid)
KC_E_OTHERS_MAX = E_OTHERS_MAX           # the same bar as step 5's
# The offset scan (kt_evidence.offset_scan; v3.2.1, after the Oyster Bay run at tau 15 s, where the old scan, best
# inside +-(tau + 4 s) against best outside over +-(tau + 60 s), flagged the true start at the true site: 112 outside
# offsets against 39 inside give the outside more chances to win by luck). Now fair: the given start's window, every
# offset within +-(tau + CLOCK_SLACK), is ranked against same-width windows of other starts.
KC_SCAN_REACH = K_SHIFT_RANGE[1]         # s, the other windows tile out to +-900 s: the luck null's own wrong-time
                                         # range (K_SHIFT_RANGE), reused
KC_SCAN_STEP = 3.0                       # s, the scan's smallest step: a fifth of HOLD_TOL (15 s), so no +-HOLD_TOL
                                         # timing match is stepped over (choice); the same grid in every window
KC_SCAN_HALF_POINTS = 6                  # grid points either side of the given start in its window: the step grows to
                                         # (tau + CLOCK_SLACK) / 6 for a wide tau, so every window has 13 points and a
                                         # scan's cost stays bounded whatever tau (choice)
KC_SCAN_MIN_WINDOWS = 10                 # other windows at least (5 a side; the reach grows past 900 s for a wide tau):
                                         # p is then resolved to 1/11 (choice)
KC_SCAN_P_MAX = 0.5                      # flagged when p > 0.5: the given start does no better than a typical other
                                         # start (choice); p = (1 + other windows at least as good) / (others + 1)
KC_SCAN_TOP = 3                          # the scan runs at the best answers by p_luck, up to 3 (choice): at the best
                                         # one for a "located", at all of them before the time is called unsupported
KC_CONFLICT_KM = 5.0                     # km, a K/C answer and mode A's conflict when farther apart than this
                                         # (PLAN_v3.2 §1.4), or when their starts differ by more than tau + CLOCK_SLACK
KC_DP_RES = 1e-12                        # nats: p_luck's dynamic program merges evidence sums this close (exact up to
                                         # float rounding; the enumeration compares sums to 1e-9) ...
KC_DP_MAX_STATES = 2 ** 16               # ... and, past this many distinct sums, snaps them to a coarser grid (x10 at a
                                         # time) so a run with many hold-outs stays fast (choice: 2^16 keeps every
                                         # n <= 16 exact; the grid is then at most sum(w) / 2^16 nats)

# ---- the physical join of pieces of one pass (pieces.py; v3.2 PR-5d's rule, written for mode K's own picker,
# kt_measure.py, now parked; v3.3 PR-A keeps these active for the v3.3 picker, PLAN_v3.3 PR-B). Mode A keeps
# v3.1's picker (pick_events.py) and MERGE_GAP until PR-B -----------------------------------------------------
# (the seed guard, kt_fits.seed_reasons, reads afg physics.search_constraints' own windows: nsig 3 and its floors,
# no setting here; 5d review)
K_TRACE_STEADY = 20.0                    # s, kt_measure traces with afg trace --steady 20, the picker's own view
                                         # (pick_events.measure, inline there), plus --plain-corridor: the second,
                                         # model-guided pass runs on the plain spectrogram, which keeps the flat
                                         # approach and departure the steady view removes (afg remove_steady)
K_MERGE_U = 1.0                          # a gap between two pieces of one pass must lie where |u| <= 1, u = v (t -
                                         # t_cpa) / d of the joint curve: the steep middle, where a 1 s window smears
                                         # the fast sweep and a transient gate cuts most (choice, PLAN_v3.2 PR-5)
K_MERGE_RISE_HZ, K_MERGE_RISE_REL = 3.0, 0.03   # the later piece starts at most max(3 Hz, 3 %) above the earlier
                                         # one's end: the values of afg detect_events' rise tolerance (its
                                         # turning-point split, _swings / _ridge_trend: "one fly-over only falls"),
                                         # here 3 % of the earlier piece's last point against the next one's first
                                         # (detect: 3 % of its 5 s smoothed ridge's median, on smoothed turning points)
K_MERGE_JUMP_HZ_S = 10.0                 # Hz/s: across the gap the pitch moves at most 10 Hz/s x gap ...: afg trace's
                                         # and detect's ridge jump limit (max_jump_hz = max(10 x hop, 2 df) per
                                         # frame: 10 Hz/s, unless a frequency bin is coarser)
K_MERGE_JUMP_HZ = 2.0                    # ... + 2 Hz (choice, PLAN_v3.2 PR-5d: the pieces' end points are a frame and
                                         # a refined bin each off the curve)
K_MERGE_SMOOTH_S = 5.0                   # s, a chain's total fall is read from the median pitch of its first and last
                                         # 5 s: afg detect_events' 5 s ridge smoothing (its support and _ridge_trend
                                         # median filters), so one end point's noise cannot refuse a join

# ---- v3.2 PR-5f: the pass test in modes K and C (pass_test.py, kt_evidence.py; KC_PASS_TEST) ------------------------
# One measurement for every predicted pass at a finalist: the heard test (PR-1b, quiet_heard.py) and v4's traffic check
# (step 6 on origin/timestampaudioclipeval, step6_traffic.py) combined. Used in K and C only, behind KC_PASS_TEST.
# Several values are step 6's: v4 wrote them while developing step 6 on its development clips (TS01-TS06), so each says
# whether v4 chose it between variants on those clips (dev-informed, flagged) or set it from geometry or as a round
# number without a sweep (choice). None was set here from any clip's outcome.
KC_PASS_TEST = "heard"                   # the heard/pass evidence in K and C: "heard" (PR-5c's heard test, unchanged),
                                         # "pass" (pass_test.py) or "off" (neither, and no unheard downgrade). common.py
                                         # reads the environment variable KC_PASS_TEST when it is set (a frozen run
                                         # refuses it: common.OVERRIDE_NAMES); the default keeps every output as it was
PT_STEADY_S = 20.0                       # s, steady tones removed first: the picker's detection view (afg steady_view,
                                         # HEARD_STEADY_S's default, step 6's STEADY_S)
PT_LOG_STEP = 0.004                      # pitch grid of the map, 0.4 % per row (step 6's LOG_STEP: finer than the 1 s
                                         # analysis window resolves; choice, not swept)
PT_HOP = 0.8                             # s, time grid of the map: four 0.2 s frames (step 6's HOP; choice, not swept)
PT_SAT_Q = 0.99                          # brightness saturates at this quantile of the recording's own map, so a
                                         # curve's brightness says how much of it carries a ridge, not how loud a piece
                                         # of it is (step 6's SAT_Q). v4 chose the saturation between variants on its
                                         # development clips: a dev-informed choice, flagged
PT_SAT_EVERY = 7                         # the quantile is taken over every 7th frame (step 6's, for speed; choice)
PT_F0_BAND = (40.0, 400.0)               # Hz, engine/propeller rest pitch tried: afg detect's band (the picker's;
                                         # quiet_heard.Settings.f0_band, step 6's F0_BAND)
PT_V = HOLD_V                            # m/s, the slowest and fastest Doppler ratio the map is built for:
                                         # step 5's hold-out speed window (15 .. V_MAX x V_WINDOW m/s). It sets the
                                         # map's rows only; no pass is left out by speed
PT_HALF = (30.0, 120.0)                  # s, limits of a curve's half-length sqrt(3) d / v (step 6's HALF: within
                                         # twice the closest distance, 6 dB down by spherical spreading; the limits are
                                         # step 6's choice, not swept)
PT_N_SAMPLE = 41                         # points read along a curve (step 6's N_SAMPLE; choice, not swept)
PT_COVER = 0.6                           # share of a curve's points that must fall on usable frames (step 6's COVER;
                                         # choice, not swept)
PT_GATE_S = 60.0                         # s of ADS-B either side of closest approach for the power-change gate:
                                         # step 5's GATE_S (step5_holdout.py; a test holds them equal); its threshold is
                                         # STEP_GATE_VZ, applied to the energy rate as step 6 does, the step STEP_MAX
PT_GATE_MIN = 5                          # ADS-B samples each side the gate needs (step 6's power_change; choice)
PT_REACH = HOLD_R                        # m, slant: the farthest predicted pass that is tested (step 5's hold-out
                                         # reach, step 6's TR_R)
PT_ALPHA = 1.0 / (2 * ((K_SHIFT_RANGE[1] - K_SHIFT_RANGE[0]) // K_SHIFT_STEP) + 1)   # = 1 / (len(K_SHIFTS) + 1) =
                                         # 1/53: a found pass must be as unlikely by luck as the best a detection
                                         # hold-out can be (its q floor). Written out because settings.py may not call
                                         # anything; a test holds it equal to kt_evidence.K_SHIFTS'
PT_TONE_SLACK_ROWS = 1                   # rows either side read when the faintest kept fly-over's level is measured
                                         # along its trace (the heard map's frequency slack, slack_rows 1; choice)

# ---- parked: mode K (v3.3 PR-A, PARKED_MODE_K.md) ------------------------------------------------------------
# Mode K is documentation, not practice, until the user says otherwise. modes.py never selects it (a test holds
# K_ENABLED False and modes.plan free of K), so reviving it is a code change, not a setting or an environment
# variable. The settings below are read only by the parked code (parked/mode_k/) and by reports of old K folders.
K_ENABLED = False                        # v3.3 PR-A: mode K is parked
K_MAX_TOL = 15.0                         # s, largest start tolerance of mode K (inclusive): a known time fixes the
                                         # site along a track while 2 v tau < QUIET_R = 3000 m; at v = 100 m/s (choice,
                                         # a fast GA speed) tau = 3000 / (2 x 100) = 15 s. v3.2.1 (PLAN_v3.2-exact):
                                         # it gates only K's fallback run, when the picker stops short of two fly-overs
K_TOP_PLANES = TOP_PAIRS                 # planes per fine-pass batch, per seed and window: step 4's TOP_PAIRS cut,
                                         # reused as a batch size; the next batch (by coarse rank) runs while the last
                                         # gave a finalist, so no trace-consistent plane is lost to the cut. The
                                         # finalists are not cut either (no N_CHECK top-25). A patch spans
                                         # +-v (tau + t_tol) along the track: afg search_constraints' t_tol =
                                         # max(3 sigma_t, 4 s), its own window floor, no K setting
K_TRACK_PAD = 400.0                      # s, afg tracks are written +-400 s around each pass (step 4's inline window)
