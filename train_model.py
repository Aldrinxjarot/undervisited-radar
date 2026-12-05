#!/usr/bin/env python3
"""Fit the Undervisited Radar ensemble and write model.json.

The model is a bagged gradient-boosted-tree ensemble (9 seeds x 250
depth-3 trees, logistic loss, Newton leaf values) over the 28 features
that main.py computes.  It is fitted on the kit's 12 public practice
snapshots, whose outcomes are known: a game is a positive when it was
eligible at the snapshot (visits under 25,000) and its total visits at
the end of the following 30 days reached 100,000.

Feature extraction and list building are imported from main.py so the
fitted model is measured through exactly the code that ships.

Usage: python3 train_model.py [--kit <kit dir>] [--skip-loso]

With no flags it first reports a leave-one-snapshot-out estimate
(each practice snapshot scored by a model fitted on the other eleven,
through main.py's own list building and the contest's scoring rule),
then fits the final ensemble on all twelve snapshots and writes
model.json next to this file.  Everything is seeded; rerunning
reproduces the same model.json.
"""

import bisect
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import main as entry  # the shipped entrypoint: features + list building

PRACTICE = ["p%02d" % i for i in range(1, 13)]

SEEDS = 9
TREES_PER_MEMBER = 250
MAX_DEPTH = 3
LEARNING_RATE = 0.06
MIN_LEAF = 30
LAMBDA = 1.0
MAX_BINS = 128
TARGET = 100000


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------

def find_kit():
    if "--kit" in sys.argv:
        return sys.argv[sys.argv.index("--kit") + 1]
    env = os.environ.get("MAKEFUN_KIT_DIR")
    if env:
        return env
    sibling = os.path.join(HERE, "..", "kit")
    for name in sorted(os.listdir(sibling)):
        cand = os.path.join(sibling, name)
        if os.path.isdir(os.path.join(cand, "examples", "input")):
            return cand
    raise SystemExit("train: cannot find the kit under ../kit")


def load_snapshot(kit, case_id):
    path = os.path.join(kit, "examples", "input", case_id + ".in")
    with open(path, "r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def load_reference(kit, case_id):
    path = os.path.join(kit, "examples", "reference", case_id + ".out")
    with open(path, "r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def snapshot_rows(snapshot, reference):
    """(ids, feature rows, labels) for the eligible games of a week."""
    week = entry.week_context(snapshot["games"])
    outcomes = reference["outcomes"]
    ids, rows, labels = [], [], []
    for game in snapshot["games"]:
        if game["visits"] >= entry.ELIGIBLE_UNDER:
            continue
        ids.append(game["id"])
        rows.append(entry.game_features(game, week))
        labels.append(1 if outcomes[game["id"]] >= TARGET else 0)
    return ids, rows, labels


# ---------------------------------------------------------------------
# Gradient boosting over binned features
# ---------------------------------------------------------------------

def make_cuts(rows, max_bins=MAX_BINS):
    """Quantile cut points per feature.  A value's bin is the number
    of cuts strictly below it, so a split at bin b is the test
    x <= cuts[b] that main.py applies to the exported threshold."""
    n = len(rows)
    nfeat = len(rows[0])
    all_cuts = []
    for f in range(nfeat):
        values = sorted(row[f] for row in rows)
        cuts = []
        for j in range(1, max_bins):
            cand = values[min(n - 1, (j * n) // max_bins)]
            if not cuts or cand > cuts[-1]:
                cuts.append(cand)
        if cuts and cuts[-1] >= values[-1]:
            cuts.pop()
        all_cuts.append(cuts)
    return all_cuts


def bin_columns(rows, all_cuts):
    """Column-major bin indices: cols[f][i] is row i's bin on feature f."""
    cols = []
    for f, cuts in enumerate(all_cuts):
        cols.append([bisect.bisect_left(cuts, row[f]) for row in rows])
    return cols


class TreeBuilder:
    """Level-wise depth-limited regression trees on histograms."""

    def __init__(self, cols, nbins, grad, hess, min_leaf, lam):
        self.cols = cols
        self.nbins = nbins
        self.grad = grad
        self.hess = hess
        self.min_leaf = min_leaf
        self.lam = lam
        self.nfeat = len(cols)

    def _best_split(self, positions):
        """Best (gain, feature, bin) split of one node, or None."""
        grad, hess, cols = self.grad, self.hess, self.cols
        total_g = sum(grad[i] for i in positions)
        total_h = sum(hess[i] for i in positions)
        total_c = len(positions)
        base = total_g * total_g / (total_h + self.lam)
        best = None
        for f in range(self.nfeat):
            nb = self.nbins[f]
            if nb < 2:
                continue
            col = cols[f]
            hg = [0.0] * nb
            hh = [0.0] * nb
            hc = [0] * nb
            for i in positions:
                b = col[i]
                hg[b] += grad[i]
                hh[b] += hess[i]
                hc[b] += 1
            gl = hl = 0.0
            cl = 0
            for b in range(nb - 1):
                gl += hg[b]
                hl += hh[b]
                cl += hc[b]
                cr = total_c - cl
                if cl < self.min_leaf or cr < self.min_leaf:
                    continue
                gr = total_g - gl
                hr = total_h - hl
                gain = (gl * gl / (hl + self.lam)
                        + gr * gr / (hr + self.lam) - base)
                if best is None or gain > best[0]:
                    best = (gain, f, b)
        if best is not None and best[0] > 1e-12:
            return best
        return None

    def build(self, positions, max_depth):
        """Grow one tree; returns (feat, bin, left, right, value) lists
        in node order, with feat -1 at the leaves."""
        feat = [-1]
        binn = [0]
        left = [-1]
        right = [-1]
        value = [0.0]
        members = [positions]
        frontier = [0]
        for _depth in range(max_depth):
            new_frontier = []
            for node in frontier:
                split = self._best_split(members[node])
                if split is None:
                    continue
                _gain, f, b = split
                col = self.cols[f]
                lo = [i for i in members[node] if col[i] <= b]
                hi = [i for i in members[node] if col[i] > b]
                if not lo or not hi:
                    continue
                feat[node] = f
                binn[node] = b
                left[node] = len(feat)
                right[node] = len(feat) + 1
                for child_positions in (lo, hi):
                    feat.append(-1)
                    binn.append(0)
                    left.append(-1)
                    right.append(-1)
                    value.append(0.0)
                    members.append(child_positions)
                new_frontier.extend((left[node], right[node]))
            frontier = new_frontier
            if not frontier:
                break
        grad, hess = self.grad, self.hess
        for node in range(len(feat)):
            if feat[node] < 0:
                g = sum(grad[i] for i in members[node])
                h = sum(hess[i] for i in members[node])
                value[node] = -g / (h + self.lam)
        return feat, binn, left, right, value, members


def fit_member(cols, nbins, labels, boot, all_cuts, lr):
    """One bagged member: TREES_PER_MEMBER trees on a bootstrap sample."""
    n = len(boot)
    y = [labels[i] for i in boot]
    bcols = [[col[i] for i in boot] for col in cols]
    pos = sum(y)
    init = math.log(pos / max(1, n - pos))
    margins = [init] * n
    trees = []
    for _ in range(TREES_PER_MEMBER):
        grad = [0.0] * n
        hess = [0.0] * n
        for i in range(n):
            p = 1.0 / (1.0 + math.exp(-margins[i]))
            grad[i] = p - y[i]
            hess[i] = max(p * (1.0 - p), 1e-6)
        builder = TreeBuilder(bcols, nbins, grad, hess, MIN_LEAF, LAMBDA)
        feat, binn, left, right, value, members = builder.build(
            list(range(n)), MAX_DEPTH)
        for node in range(len(feat)):
            if feat[node] < 0 and value[node] != 0.0:
                step = lr * value[node]
                for i in members[node]:
                    margins[i] += step
        trees.append(export_tree(feat, binn, left, right, value, all_cuts))
    return init, trees


def export_tree(feat, binn, left, right, value, all_cuts):
    """Translate bin splits into raw thresholds for model.json."""
    thr = []
    for node in range(len(feat)):
        f = feat[node]
        if f < 0:
            thr.append(0.0)
        else:
            thr.append(all_cuts[f][binn[node]])
    return {
        "f": feat,
        "t": [round(t, 6) for t in thr],
        "l": left,
        "r": right,
        "v": [round(v, 6) for v in value],
    }


def fit_ensemble(rows, labels, seeds=SEEDS, verbose=True):
    """Fit the full bagged ensemble; returns the model.json dict."""
    all_cuts = make_cuts(rows)
    cols = bin_columns(rows, all_cuts)
    nbins = [len(cuts) + 1 for cuts in all_cuts]
    n = len(rows)
    pos = sum(labels)
    init = math.log(pos / max(1, n - pos))
    members = []
    for s in range(seeds):
        started = time.time()
        rng = random.Random(9176 + 131 * s)
        boot = [rng.randrange(n) for _ in range(n)]
        _member_init, trees = fit_member(cols, nbins, labels, boot,
                                         all_cuts, LEARNING_RATE)
        members.append(trees)
        if verbose:
            print(f"  member {s + 1}/{seeds} fitted "
                  f"({time.time() - started:.1f}s)", flush=True)
    return {"init": round(init, 6), "lr": LEARNING_RATE, "members": members}


def as_entry_model(model):
    """The model dict in the tuple form main.load_model produces."""
    members = []
    for member in model["members"]:
        members.append([
            (t["f"], t["t"], t["l"], t["r"], t["v"]) for t in member
        ])
    return (model["init"], model["lr"], members)


# ---------------------------------------------------------------------
# Contest scoring (the rule in the kit's RULES.txt)
# ---------------------------------------------------------------------

def contest_score(picks, breakouts):
    truth = set(breakouts)
    if not picks:
        return 1.0 if not truth else 0.0
    gain = sum(entry.WEIGHTS[i] for i, pid in enumerate(picks) if pid in truth)
    n = max(len(picks), min(len(truth), entry.MAX_PICKS))
    return gain / entry.WEIGHT_SUM[n]


# ---------------------------------------------------------------------
# Leave-one-snapshot-out estimate
# ---------------------------------------------------------------------

def loso(kit, data):
    print("leave-one-snapshot-out estimate:")
    scores = []
    passes = 0
    for held in PRACTICE:
        rows, labels = [], []
        for case_id in PRACTICE:
            if case_id == held:
                continue
            _ids, r, y = data[case_id]
            rows.extend(r)
            labels.extend(y)
        model = fit_ensemble(rows, labels, verbose=False)
        entry_model = as_entry_model(model)
        snapshot = load_snapshot(kit, held)
        reference = load_reference(kit, held)
        picks = entry.answer_snapshot(snapshot, entry_model)
        score = contest_score(picks, reference["breakouts"])
        scores.append(score)
        ok = score >= 0.4 - 1e-9
        passes += 1 if ok else 0
        print(f"  {held}: score {score:.3f} (bar 0.4) "
              f"{'pass' if ok else 'FAIL'}", flush=True)
    mean = sum(scores) / len(scores)
    print(f"LOSO mean = {mean:.3f}, snapshots at the 0.4 bar: "
          f"{passes}/{len(PRACTICE)}")
    return mean


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    kit = find_kit()
    data = {}
    total_rows = 0
    total_pos = 0
    for case_id in PRACTICE:
        snapshot = load_snapshot(kit, case_id)
        reference = load_reference(kit, case_id)
        ids, rows, labels = snapshot_rows(snapshot, reference)
        derived = sorted(g for g, y in zip(ids, labels) if y == 1)
        assert derived == sorted(reference["breakouts"]), (
            f"{case_id}: labels from outcomes disagree with breakouts")
        data[case_id] = (ids, rows, labels)
        total_rows += len(rows)
        total_pos += sum(labels)
    print(f"train rows: {total_rows} features: {len(data['p01'][1][0])} "
          f"positives: {total_pos}")

    if "--skip-loso" not in sys.argv:
        loso(kit, data)

    rows, labels = [], []
    for case_id in PRACTICE:
        _ids, r, y = data[case_id]
        rows.extend(r)
        labels.extend(y)
    print("fitting the final ensemble on all 12 snapshots:")
    model = fit_ensemble(rows, labels)
    out_path = os.path.join(HERE, "model.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"))
    print(f"model.json written: {os.path.getsize(out_path)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
