# Undervisited Radar — Rank the Next Roblox Breakout

![competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Aldrinxjarot/undervisited-radar/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Aldrinxjarot/undervisited-radar/reward.svg)

[Bounty page](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## What it does

For each snapshot in `/input/<id>.in`, the program writes to `/output/<id>.out`
a ranked list of at most 10 games with under 25,000 visits that it expects to
pass 100,000 total visits within the 30 days after the snapshot, likeliest
first. An empty list is written for a week that looks like one where nothing
breaks out.

## How it works

- **Features** per eligible game: recent visit level (last-day, 3-day and
  7-day means), log-trend slope over the 14 days and its recent curvature,
  week-over-week growth, favorites share and average session length (the
  staying-power signals), release age, total visits, spike and volatility
  measures, and two consistency signals — the share of the last 7 days with
  any visits at all, and the share of positive day-to-day moves that are
  up — plus week-level platform statistics (overall / established /
  eligible drift and the upper tail of growth across the snapshot), which
  is how the kind of week shows itself. The consistency signals were added
  in a second pass after leave-one-snapshot-out validation showed they
  lift the estimate (mean 0.570 → 0.579, snapshots at the 0.4 bar 8 → 9
  of 12, no held-out snapshot worse); two other candidate features
  (a projection-vs-distance-to-target ratio and a favorites×session
  interaction) were tested the same way and rejected for lowering or
  destabilising the estimate.
- **Model**: a bagged gradient-boosted-tree ensemble (9 seeds × 250 depth-3
  trees) fitted offline on the kit's 12 public practice snapshots, whose
  outcomes are known. The fitted forest ships as `model.json` and is
  evaluated by `main.py` with the Python standard library only.
- **List building**: picks are ordered by breakout probability, and the list
  length is chosen to maximise the expected contest score under the breakout
  count distribution implied by those probabilities — including the empty
  list, which is the right answer when the week looks dead.

On the 13 public examples the entry passes all of them under the kit's own
checker (the 12 practice snapshots at their 0.4 bar, 11 of them with a
perfect score of 1.0, and the brief's example at its bar of 1).

## Running

Python 3.13, no dependencies. The grader runs `main.py` once per test case
with the case mounted at `/input`; `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` override those paths for local runs. Output is
deterministic: repeated runs write identical bytes.
