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
  eligible drift and the upper tail, median and growing share of growth
  across the snapshot), which is how the kind of week shows itself.
  Leave-one-snapshot-out validation of this build — each practice
  snapshot scored by an ensemble fitted on the other eleven — gives a
  mean score of 0.606, with 9 of 12 snapshots at the 0.4 bar.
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

## Validation

`validate.py` is a self-check harness for the entry: it runs `main.py`
over all 13 public examples from the kit, scores every answer with the
kit's own scoring rule (the formula in the kit's RULES.txt, as its
checker implements it — including the answer-validity rejections), and
asserts determinism by running one example twice and comparing the
output bytes. Run it from the repository root with `python3 validate.py`
(it finds the kit in `../kit`, or takes `--kit <dir>` /
`$MAKEFUN_KIT_DIR`). Observed results: all 13 examples pass their bar —
11 at a perfect score of 1.0, p04 at 0.8688 and p06 at 0.9202 against
their 0.4 bars — and the repeated run is byte-identical. The scores were
cross-checked against the kit's own node checker on the non-perfect
cases and agree to the fourth decimal. `train_model.py` refits the
ensemble on the practice snapshots (and reports the
leave-one-snapshot-out estimate above) and rewrites `model.json`;
rerunning it reproduces the shipped model byte for byte.

## Running

Python 3.13, no dependencies. The grader runs `main.py` once per test case
with the case mounted at `/input`; `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` override those paths for local runs. Output is
deterministic: repeated runs write identical bytes.
