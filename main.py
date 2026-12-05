#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot per file from the input directory (/input/<id>.in) and
writes a ranked list of at most 10 eligible game ids (visits < 25,000) most
likely to pass 100,000 total visits within 30 days, to /output/<id>.out.

Method: a bagged gradient-boosted-tree model (9 seeds x 250 depth-3 trees,
fitted offline on the 12 public practice snapshots, shipped as model.json)
scores every eligible game with a breakout probability from its recent
level, growth trend and curvature, favorites share and session length
(staying power), age, day-to-day consistency signals, and week-level
platform statistics. The pick list
length is then chosen to maximise the expected contest score under the
implied distribution of the week's breakout count, which also yields the
empty list when the week looks like one where nothing breaks out.
"""

import json
import math
import os
import sys

W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def slope_of(dv, lo=0, hi=None):
    """Least-squares slope of log daily visits over the positive days of a slice."""
    seg = dv[lo:hi]
    xs = []
    ys = []
    for i, x in enumerate(seg):
        if x > 0:
            xs.append(i)
            ys.append(math.log(x))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def percentile(sorted_vals, pct):
    """Linear-interpolation percentile, matching numpy's default."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    rank = pct / 100.0 * (n - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, n - 1)
    frac = rank - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def drift(games):
    first = sum(sum(g["daily_visits"][:7]) for g in games)
    last = sum(sum(g["daily_visits"][-7:]) for g in games)
    return last / first if first else 1.0


def week_features(games):
    elig = [g for g in games if g["visits"] < 25000]
    est = [g for g in games if g["visits"] >= 25000]
    slopes = []
    strong = 0
    strongfav = 0
    for g in elig:
        s = slope_of(g["daily_visits"])
        slopes.append(s)
        m3 = sum(g["daily_visits"][-3:]) / 3.0
        fav = g["favorites"] / g["visits"] if g["visits"] else 0.0
        if s > 0.10 and m3 > 300:
            strong += 1
            if fav > 0.05:
                strongfav += 1
    slopes_sorted = sorted(slopes)
    frac = sum(1 for s in slopes if s > 0.10) / len(slopes) if slopes else 0.0
    return [
        drift(games),
        drift(est),
        drift(elig),
        percentile(slopes_sorted, 95),
        frac,
        float(strong),
        float(strongfav),
    ]


def game_features(g, wk):
    dv = g["daily_visits"]
    n = len(dv)
    visits = g["visits"]
    m3 = sum(dv[-3:]) / 3.0
    m7l = sum(dv[-7:]) / 7.0
    last = dv[-1] if dv else 0
    s_all = slope_of(dv)
    s_l7 = slope_of(dv, n - 7)
    s_f7 = slope_of(dv, 0, 7)
    m7f = sum(dv[:7]) / 7.0
    growth7 = (m7l / m7f) if m7f > 0 else (10.0 if m7l > 0 else 1.0)
    fav = g["favorites"] / visits if visits else 0.0
    sess = g["avg_session_min"]
    lead0 = 0
    for x in dv:
        if x == 0:
            lead0 += 1
        else:
            break
    diffs = [
        math.log(dv[i + 1]) - math.log(dv[i])
        for i in range(n - 1)
        if dv[i] > 0 and dv[i + 1] > 0
    ]
    if len(diffs) >= 3:
        md = sum(diffs) / len(diffs)
        vol = math.sqrt(sum((d - md) ** 2 for d in diffs) / len(diffs))
    else:
        vol = 0.5
    s_c = clamp(s_all, -0.4, 0.45)
    # Consistency signals: how regularly the game draws visits at all in
    # the last week, and how often a positive day is followed by a bigger
    # one. A game visited every day and rising on most of them is building
    # an audience; one with the same mean from a single spike is not.
    nz7 = sum(1 for x in dv[-7:] if x > 0) / 7.0
    pairs = [(dv[i], dv[i + 1]) for i in range(n - 1) if dv[i] > 0 and dv[i + 1] > 0]
    up_share = (
        sum(1 for a, b in pairs if b > a) / len(pairs) if len(pairs) >= 3 else 0.5
    )
    return [
        math.log1p(m3),
        math.log1p(m7l),
        math.log1p(last),
        s_c,
        clamp(s_l7, -0.4, 0.5),
        clamp(s_l7 - s_f7, -0.5, 0.5),
        math.log(clamp(growth7, 0.05, 30.0)),
        fav * 100.0,
        math.log1p(g["favorites"]),
        sess,
        math.log1p(g["days_since_release"]),
        1.0 if g["days_since_release"] <= 14 else 0.0,
        math.log1p(visits),
        max(dv) / max(1.0, sum(dv) / n) if n else 0.0,
        last / max(1.0, m3),
        vol,
        float(lead0),
        s_c * fav * 100.0,
        s_c * sess,
    ] + list(wk) + [nz7, up_share]


def tree_value(node, x):
    while "v" not in node:
        node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
    return node["v"]


def predict_proba(model, feats_list):
    """Average breakout probability over the bagged GBM models."""
    totals = [0.0] * len(feats_list)
    for sub in model["models"]:
        base = sub["base"]
        lr = sub["lr"]
        for j, x in enumerate(feats_list):
            f = base
            for tree in sub["trees"]:
                f += lr * tree_value(tree, x)
            f = clamp(f, -30.0, 30.0)
            totals[j] += 1.0 / (1.0 + math.exp(-f))
    n = max(1, len(model["models"]))
    scale = model.get("scale", 1.0)
    return [clamp(t / n * scale, 0.0, 0.999) for t in totals]


def choose_picks(ids, probs):
    """Pick the list length maximising the expected contest score.

    For a candidate list, each pick i contributes p_i * w_i / D(T) where the
    breakout count T includes pick i itself, so the expectation is taken
    over the distribution of the *other* games' breakout count (mean and
    variance matched, with the exact P(none of them) = prod(1 - p) at 0).
    The empty list is the k = 0 candidate and scores exactly P(T = 0),
    which is what wins in a week where nothing breaks out.
    """
    order = sorted(range(len(ids)), key=lambda i: -probs[i])
    sids = [ids[i] for i in order]
    sps = [probs[i] for i in order]
    if not sps:
        return []
    cum = [0.0]
    for w in W:
        cum.append(cum[-1] + w)
    p0_all = 1.0
    for p in sps:
        p0_all *= 1.0 - p
    best_k = 0
    best_e = p0_all
    for k in range(1, min(10, len(sps)) + 1):
        e = 0.0
        for i in range(k):
            pi = sps[i]
            rest_mu = 0.0
            rest_var = 0.0
            for j, pj in enumerate(sps):
                if j != i:
                    rest_mu += pj
                    rest_var += pj * (1.0 - pj)
            sd = math.sqrt(max(rest_var, 1e-6))
            p0_ex = p0_all / (1.0 - pi) if pi < 1.0 else 0.0
            raw = [math.exp(-0.5 * ((t - rest_mu) / sd) ** 2) for t in range(41)]
            tot = sum(raw)
            a = 0.0
            for t in range(41):
                wgt = raw[t] / tot * (1.0 - p0_ex)
                if t == 0:
                    wgt = p0_ex
                if wgt <= 0.0:
                    continue
                m = max(k, min(t + 1, 10))
                a += wgt / cum[m]
            e += pi * W[i] * a
        if e > best_e:
            best_e = e
            best_k = k
    return sids[:best_k]


def short_format_rank(games):
    """Ranker for the brief's short example format (7 daily counts, no
    creator). The rules state every hidden snapshot carries all eight
    fields with exactly 14 daily counts, so this branch only ever serves
    the hand-written example: project each eligible game's recent level
    forward at its observed (capped) growth rate and keep the games whose
    projection clears what they still need, strongest first."""
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        dv = g["daily_visits"]
        m3 = sum(dv[-3:]) / 3.0 if dv else 0.0
        s = clamp(slope_of(dv), -0.05, 0.30)
        proj = m3 * math.exp(s * 15.0)
        need = max(1, 100000 - g["visits"])
        scored.append((proj / need, g["id"]))
    scored.sort(reverse=True)
    picks = [gid for ratio, gid in scored if ratio >= 1.0][:10]
    if not picks and scored and scored[0][0] >= 0.5:
        picks = [scored[0][1]]
    return picks


def rank_snapshot(model, snap):
    games = snap.get("games", [])
    if any(len(g.get("daily_visits", [])) != 14 or "creator" not in g for g in games):
        return short_format_rank(games)
    wk = week_features(games)
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    feats = [game_features(g, wk) for g in elig]
    probs = predict_proba(model, feats)
    return choose_picks([g["id"] for g in elig], probs)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    with open(MODEL_PATH, "r", encoding="utf-8") as fh:
        model = json.load(fh)
    if not os.path.isdir(in_dir):
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
            snap = json.load(fh)
        picks = rank_snapshot(model, snap)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": picks}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
