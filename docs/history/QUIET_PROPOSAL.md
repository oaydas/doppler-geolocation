# Proposal: use silence twice

This page proposes two additions to the pipeline. Neither is built. It follows from the work on the quiet check
in [QUIET.md](../../walkthrough/oyster_bay/us/QUIET.md), where the measurements and limits behind the claims below are written up.

**In one line:** keep a cautious silence screen where it is now (step 3), add a full plane-by-plane audit of the
finalists after their spots have been refined (new step 4b), and let the verdict count what that audit finds
(changed step 5).

## Where the pipeline stands (v3.1 on `main`)

| Step | What it does | State |
|---|---|---|
| 0. Pick fly-overs | Finds Doppler tones in the audio. Two become the search fly-overs, the rest are held back. | Works. Misses faint or overlapping passes. |
| 1. Extract | Loads every aircraft over the US that day. | Works. |
| 2. Pairs | Every pair of flights that fits the two search fly-overs. Each pair fixes a spot and a start time. | Works. 4,042 pairs on Oyster Bay, 9,503 on the test clip. |
| 3. Quiet check | Rejects a pair if a plane passed its spot while the recording was quiet. | Weak in v2: it trusts a very short quiet window and never checks the audio for a plane. |
| 4. Audio score | Scores each pair against the recording on a grid, then refines the best 100. | Works. The true pair is 2nd on Oyster Bay and about 10th on the test clip. |
| 5. Hold-out check | Confirms finalists with the held-back fly-overs and estimates luck. | Better in v3.1. Still thin when a search has one hold-out. |

Results on `main`: Oyster Bay is "ambiguous" with the true pair second. The test clip is "ambiguous" with the
true pair one of four tied finalists.

On the branch `dev/quiet-check-heard-aircraft`, step 3 has a second, opt-in mode (`QUIET_MODE=heard`). It takes
the whole recording as quiet time and tests each nearby aircraft's own Doppler curve. It is experimental; see
QUIET.md.

## Why silence cannot come earlier

The quiet check needs the recording's start time. "A plane passed here at 20:31" only counts if the recorder
was running at 20:31, and the recording has no clock. Each pair in step 2 supplies its own start time. So
silence can only be tested per pair, after step 2.

If the start time is given (the v3.1 clock option), silence could run first, over the whole country, before any
matching. That is the strongest use of it, and it is outside this proposal.

## Why once is not enough

Silence is strong evidence: every quiet minute rules out every place a plane flew past. But the two kinds of
mistake are not equal. Rejecting the true spot cannot be undone later. Keeping a wrong spot only leaves more
work for steps 4 and 5. So a hard rejection needs to be very sure.

At step 3 it cannot be very sure, for one main reason: **the spot is not yet accurate.**

- A pair's spot at step 3 is 0.4 to 1.6 km from where step 4 will put it.
- For a close aircraft that changes the Doppler curve's timing and shape, so the per-plane test may look in the
  wrong place.
- Measured on Oyster Bay: moving the test point within step 4's grid changed 23 % of the v2 verdicts.
- The heard mode works around this by trying 17 nearby spots. That costs sensitivity, and the closest aircraft
  (the ones that matter most) end up the hardest to judge.

After step 4 the spot is good to about 100 m and the clock to about 2 s. That is where a plane-by-plane test
is reliable.

## The proposed pipeline

| Step | What it does | Change |
|---|---|---|
| 0. Pick fly-overs | as now | none |
| 1. Extract | as now | none |
| 2. Pairs | as now | none |
| 3. Silence screen | Reject a pair only when a nearby aircraft's tone is clearly absent. Keep every v2 rejection. | the heard mode, kept cautious |
| 4. Audio score | as now | none |
| **4b. Audit of finalists** | At each finalist's refined spot and clock, test every non-jet aircraft that came near during the whole recording. Give each a verdict: heard, cannot tell, skipped, or unheard. | **new** |
| **5. Verdict** | Count heard aircraft as confirmations next to the hold-outs. Count clearly unheard aircraft inside the radius as contradictions. Estimate luck for both the way step 5 already does for hold-outs. | **changed** |

### Step 4b in detail

- **Input:** the finalists step 5 already checks (25 per search), each with its refined spot and start time.
- **Test:** the same per-aircraft test as the heard mode, at the exact spot, with no site offsets. The audit
  tool `quiet_audit.py` already runs it for one spot.
- **Output per finalist:** a list of aircraft with range, verdict, z and best pitch, plus two counts: aircraft
  heard that are not the search or hold-out aircraft, and aircraft inside the quiet radius that are unheard.
- **Cost:** tens of spots, not thousands. The heard mode takes about 4 minutes for 4,042 pairs with 17 offsets
  each; 25 spots with one offset each is seconds to a few minutes.

### Step 5 in detail

- **Confirmations.** An aircraft heard at a finalist's spot is evidence for that spot, like a hold-out, but
  found from the flight data instead of from the picker. Its luck rate is measured the same way: repeat the
  test at wrong times and at the other finalists.
- **Contradictions.** A clearly unheard aircraft inside the radius is evidence against. Start by reporting it
  beside the verdict, not by rejecting on it. Turn it into a rejection only after it has been checked on clips
  with known answers.
- **Ranking.** v3.1 ranks answers by p_luck over their own hold-outs. Audit confirmations add terms to the
  same product.

## What each change is expected to fix

| Problem today | Evidence | Addressed by |
|---|---|---|
| The silence test is unreliable at an inaccurate spot | 23 % of verdicts flip within step 4's grid; the closest aircraft are mostly "cannot tell" | 4b runs at the refined spot |
| One hold-out per search is too little evidence | On the test clip several wrong finalists confirmed their one hold-out by luck, and four finalists tied | Step 5 gains one check per nearby heard aircraft |
| The picker misses audible passes | It found three of four heard passes on the test clip; the heard test found passes the picker could not | 4b looks for every aircraft the flight data lists, not only what the picker boxed |
| A hard veto at step 3 can kill the true spot | Every recorded true-site veto came from an aircraft that was audible but not recognised as heard | Step 3 stays cautious; the precise decision moves to 4b |

## Risks and open questions

- **The per-aircraft test has a known bug** (the test-tone check is too generous; QUIET.md, "Known limits").
  4b should not be built on it until that is fixed and re-measured.
- **False confirmations.** About 1 % of tests at wrong spots come out "heard" because the curve lies on another
  aircraft's real tone. The luck estimate must cover this, or confirmations will look stronger than they are.
- **Aircraft are not independent.** One airframe flying circuits, or one loud pass that several curves cross,
  must count once.
- **Busy recordings.** On the test clip most aircraft are "cannot tell". 4b may add little there.
- **The radius is still an assumption.** A small piston aircraft at low power can go unheard inside 3 km. That
  is why contradictions should be reported first and trusted later.
- **Two recordings.** Everything measured so far comes from Oyster Bay and one graded test clip. Any gain has
  to be shown on clips that were not used to build this.
- **It changes steps the team has just revised.** Step 5's ranking is new in v3.1. This needs agreement before
  anyone builds it.

## Suggested order of work

1. Finish and validate the heard mode at step 3 (branch `dev/quiet-check-heard-aircraft`).
2. Build 4b as a report only: run the audit at each finalist and print the table beside step 5's output. No
   effect on the verdict. Run it on Oyster Bay, the test clip and blind test 1's recording, and read the tables.
3. If the tables separate the true finalist from the others, add the confirmations to step 5's luck estimate.
4. Freeze the settings, then run blind on clips that were not used for any of this.
