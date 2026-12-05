#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

For every snapshot mounted at /input/<id>.in this program writes a
ranked list of at most 10 eligible games (visits under 25,000) to
/output/<id>.out: the games it expects to pass 100,000 total visits
within the 30 days after the snapshot, likeliest first.  An empty list
is written for a week that looks like one where nothing breaks out.

Method
------
Each eligible game is described by 28 numbers: its recent visit level,
the slope and curvature of its log visit trend, its week-over-week
growth, the staying-power signals (favorites share and session
length), its release age and distance to the 100,000 mark, spike and
volatility measures, two consistency signals (how many of the last 7
days had any visits, and how many of the day-to-day moves were up),
and six statistics of the whole snapshot's week, which is how the
kind of week (quiet, normal, viral, dead) shows itself in the data.

A bagged gradient-boosted-tree ensemble (9 seeds x 250 depth-3 trees),
fitted offline on the kit's 12 public practice snapshots, turns those
features into a breakout probability; the fitted forest ships as
model.json next to this file and is evaluated with the standard
library only.  Picks are ordered by probability and the list length
is chosen to maximise the expected contest score under the breakout
count distribution the probabilities imply, the empty list included.

The program is deterministic: repeated runs write identical bytes.
Python 3.13, no dependencies.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")

ELIGIBLE_UNDER = 25000
TARGET = 100000.0
MAX_PICKS = 10

# DCG-style weights of the contest score: a correct pick at rank i
# (1-based) earns 1 / log2(i + 1).
WEIGHTS = [1.0 / math.log2(i + 1) for i in range(1, MAX_PICKS + 1)]
# WEIGHT_SUM[n] is the score denominator's weight total for n ranks.
WEIGHT_SUM = [0.0]
for _w in WEIGHTS:
    WEIGHT_SUM.append(WEIGHT_SUM[-1] + _w)


# ---------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------

def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _slope(ys):
    """Least-squares slope of ys against 0, 1, 2, ..."""
    n = len(ys)
    if n < 2:
        return 0.0
    st = n * (n - 1) / 2.0
    stt = (n - 1) * n * (2 * n - 1) / 6.0
    sy = sum(ys)
    sty = sum(t * y for t, y in enumerate(ys))
    denom = n * stt - st * st
    if denom == 0:
        return 0.0
    return (n * sty - st * sy) / denom


def _wow(daily):
    """Log week-over-week growth: second half of the window vs first."""
    half = len(daily) // 2
    if half == 0:
        return 0.0
    first = sum(daily[:half])
    second = sum(daily[half:])
    return math.log((second + 1.0) / (first + 1.0))


def _percentile(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def week_context(games):
    """The six snapshot-level features, shared by every game of a week.

    The kind of week is not written in the snapshot; it shows in how
    the whole platform drifts, so the context is the growth of all
    games, of the established ones and of the eligible ones, plus the
    upper tail, median and growing share of eligible growth.
    """
    wows = [_wow(g["daily_visits"]) for g in games]
    elig = [w for g, w in zip(games, wows) if g["visits"] < ELIGIBLE_UNDER]
    est = [w for g, w in zip(games, wows) if g["visits"] >= ELIGIBLE_UNDER]
    if not elig:
        elig = wows
    ordered = sorted(elig)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        median = ordered[mid]
    else:
        median = 0.5 * (ordered[mid - 1] + ordered[mid])
    return (
        _mean(wows),                                   # overall drift
        _mean(est) if est else _mean(wows),            # established drift
        _mean(elig),                                   # eligible drift
        _percentile(ordered, 0.9),                     # upper growth tail
        median,                                        # eligible median
        _mean([1.0 if w > 0.0 else 0.0 for w in elig]),  # growing share
    )


def game_features(game, week):
    """The 28 features of one eligible game, in the model's order."""
    daily = game["daily_visits"]
    visits = game["visits"]
    favorites = game["favorites"]
    logs = [math.log1p(v) for v in daily]
    half = len(daily) // 2

    mean_last3 = _mean(daily[-3:])
    mean_last7 = _mean(daily[-7:])
    mean_all = _mean(daily)

    slope_all = _slope(logs)
    slope_recent = _slope(logs[-7:])
    curvature = _slope(logs[half:]) - _slope(logs[:half])

    # Volatility: spread of the log daily counts around their mean.
    log_mean = _mean(logs)
    volatility = math.sqrt(_mean([(y - log_mean) ** 2 for y in logs]))

    last_week = daily[-7:]
    nz7 = _mean([1.0 if v > 0 else 0.0 for v in last_week])
    moves = [last_week[i + 1] - last_week[i] for i in range(len(last_week) - 1)]
    nonzero = [m for m in moves if m != 0]
    if nonzero:
        up_share = sum(1 for m in nonzero if m > 0) / len(nonzero)
    else:
        up_share = 0.5

    return [
        math.log1p(daily[-1]),                       # last-day level
        math.log1p(mean_last3),                      # 3-day level
        math.log1p(mean_last7),                      # 7-day level
        math.log1p(mean_all),                        # 14-day level
        slope_all,                                   # log trend, whole window
        slope_recent,                                # log trend, last 7 days
        curvature,                                   # recent minus early slope
        _wow(daily),                                 # week-over-week growth
        favorites / max(visits, 1),                  # favorites share
        float(game["avg_session_min"]),              # session length
        math.log1p(game["days_since_release"]),      # release age
        math.log1p(visits),                          # total visits
        max(daily) / (mean_all + 1.0),               # spike vs own baseline
        volatility,                                  # log-count volatility
        nz7,                                         # active days, last 7
        up_share,                                    # share of moves that are up
        daily[-1] / (sum(daily) + 1.0),              # last day's share of window
        math.log((mean_last3 + 1.0) / (mean_all + 1.0)),  # short vs long level
        math.log(TARGET / max(visits, 1)),           # distance to the target
        math.log1p(favorites),                       # favorites level
        _mean([1.0 if v == 0 else 0.0 for v in daily]),   # silent days share
        math.log1p(max(daily[-3:])),                 # recent peak level
        week[0], week[1], week[2], week[3], week[4], week[5],
    ]


# ---------------------------------------------------------------------
# The fitted ensemble
# ---------------------------------------------------------------------

_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is None:
        with open(MODEL_PATH, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        members = []
        for member in raw["members"]:
            trees = []
            for tree in member:
                trees.append((
                    tree["f"], tree["t"], tree["l"], tree["r"], tree["v"],
                ))
            members.append(trees)
        _MODEL = (raw["init"], raw["lr"], members)
    return _MODEL


def breakout_probability(feats, model):
    """Mean over the bagged members of the sigmoid of their margin."""
    init, lr, members = model
    total = 0.0
    for trees in members:
        margin = init
        for feat, thr, left, right, val in trees:
            node = 0
            f = feat[node]
            while f >= 0:
                if feats[f] <= thr[node]:
                    node = left[node]
                else:
                    node = right[node]
                f = feat[node]
            margin += lr * val[node]
        total += 1.0 / (1.0 + math.exp(-margin))
    return total / len(members)


# ---------------------------------------------------------------------
# List building: maximise the expected contest score
# ---------------------------------------------------------------------

def _count_distribution(probs, cap):
    """Poisson-binomial distribution of a sum of independent Bernoulli
    trials, with every count above cap folded into the cap bucket."""
    dist = [1.0] + [0.0] * cap
    for p in probs:
        nxt = [0.0] * (cap + 1)
        q = 1.0 - p
        for c in range(cap + 1):
            mass = dist[c]
            if mass == 0.0:
                continue
            nxt[c] += mass * q
            nxt[min(c + 1, cap)] += mass * p
        dist = nxt
    return dist


def _expected_score(probs, k):
    """Expected contest score of answering with the top-k of probs.

    probs holds every eligible game's breakout probability, surest
    first.  Breakouts are treated as independent Bernoulli draws with
    those probabilities; the score's denominator depends on the total
    breakout count, so the expectation is taken over the count
    distribution of the picks and of the games left out.
    """
    if k == 0:
        none = 1.0
        for p in probs:
            none *= 1.0 - p
        return none
    picks = probs[:k]
    rest_dist = _count_distribution(probs[k:], MAX_PICKS)
    expected = 0.0
    for i, p in enumerate(picks):
        if p <= 0.0:
            continue
        others = picks[:i] + picks[i + 1:]
        pick_dist = _count_distribution(others, MAX_PICKS)
        expect_i = 0.0
        for a, pa in enumerate(pick_dist):
            if pa == 0.0:
                continue
            for b, pb in enumerate(rest_dist):
                if pb == 0.0:
                    continue
                total = a + 1 + b
                denom = WEIGHT_SUM[max(k, min(total, MAX_PICKS))]
                expect_i += pa * pb / denom
        expected += WEIGHTS[i] * p * expect_i
    return expected


def choose_ranked_ids(games, probs):
    """Order the eligible games by probability and pick the list
    length (0..10) with the highest expected contest score."""
    order = sorted(range(len(games)), key=lambda j: (-probs[j], games[j]["id"]))
    ranked_probs = [probs[j] for j in order]
    best_k = 0
    best_expect = _expected_score(ranked_probs, 0)
    for k in range(1, MAX_PICKS + 1):
        if k > len(order):
            break
        expect = _expected_score(ranked_probs, k)
        if expect > best_expect + 1e-12:
            best_expect = expect
            best_k = k
    return [games[j]["id"] for j in order[:best_k]]


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------

def answer_snapshot(snapshot, model):
    games = snapshot["games"]
    week = week_context(games)
    eligible = [g for g in games if g["visits"] < ELIGIBLE_UNDER]
    if not eligible:
        return []
    probs = [breakout_probability(game_features(g, week), model)
             for g in eligible]
    return choose_ranked_ids(eligible, probs)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    model = load_model()
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = answer_snapshot(snapshot, model)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
