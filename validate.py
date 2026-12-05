#!/usr/bin/env python3
"""Self-check harness for the Undervisited Radar entry.

Runs main.py over every public example shipped in the competition kit
(the brief's example plus the 12 practice snapshots), scores each answer
with the kit's own scoring rule, and asserts the entry is deterministic.

The scoring rule is the one documented in the kit's RULES.txt ("The
score") and implemented by the kit's checker
(examples/reference/checker/pack/main.ts):

  * a pick at rank i (1 for the first) earns 1 / log2(i + 1) when it is
    one of the snapshot's breakouts, and nothing when it is not;
  * the score is what the picks earn, divided by the same weights summed
    over ranks 1 .. max(number of picks, min(number of breakouts, 10));
  * an empty list scores 1 when nothing broke out, else 0; any pick
    scores 0 in a week where nothing broke out;
  * a case passes when its score reaches the case's bar: the reference
    file's `pass_at` (0.4 for every practice snapshot), or 1 when the
    reference names none (the brief's example).

An answer is also rejected, exactly as the kit's checker rejects it,
when it is not valid JSON, holds more than 10 ids, repeats an id, or
names a game that is not in the snapshot or whose visits are 25,000 or
more. The breakouts of a practice snapshot are read from the reference
file's `breakouts` field (falling back to `ranked`, as the checker does).

Determinism is asserted the way the grader asserts it: one example is
run twice and the two output files must be byte-identical.

Usage: python3 validate.py [--kit <kit dir>]
The kit is found automatically in ../kit next to this repository unless
--kit or $MAKEFUN_KIT_DIR names it. Exit status is 0 when every example
passes its bar and the determinism check holds, 1 otherwise.
"""

import json
import math
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(REPO, "main.py")
CASE_TIMEOUT_SEC = 120  # generous local cap; the grader allows 2 s a case
DETERMINISM_CASE = "p04"  # a non-trivial case: imperfect score, 5 picks


def find_kit():
    """Locate the unpacked kit directory (the one holding examples/)."""
    candidates = []
    if os.environ.get("MAKEFUN_KIT_DIR"):
        candidates.append(os.environ["MAKEFUN_KIT_DIR"])
    if "--kit" in sys.argv:
        candidates.append(sys.argv[sys.argv.index("--kit") + 1])
    sibling = os.path.join(REPO, "..", "kit")
    if os.path.isdir(sibling):
        for name in sorted(os.listdir(sibling)):
            candidates.append(os.path.join(sibling, name))
    candidates.append(sibling)
    for cand in candidates:
        if os.path.isdir(os.path.join(cand, "examples", "input")):
            return os.path.abspath(cand)
    raise SystemExit(
        "validate: cannot find the kit (no examples/input under ../kit); "
        "pass --kit <dir> or set MAKEFUN_KIT_DIR"
    )


def weight(rank):
    """Points a correct pick at this 1-based rank earns: 1 / log2(i + 1)."""
    return 1.0 / math.log2(rank + 1)


def check_answer(snapshot, reference, raw):
    """Score one answer file's bytes. Returns (score, bar) or raises
    ValueError with the reason the kit's checker would reject it."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("the answer is not valid UTF-8")
    if text.startswith("\ufeff"):
        text = text[1:]
    try:
        answer = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("the answer is not JSON")
    if isinstance(answer, list):
        picks = answer
    elif isinstance(answer, dict) and isinstance(answer.get("ranked"), list):
        picks = answer["ranked"]
    else:
        raise ValueError('the answer is neither {"ranked": [...]} nor a JSON array')
    if len(picks) > 10:
        raise ValueError(f"{len(picks)} picks, at most 10")
    visits = {str(g["id"]): g["visits"] for g in snapshot["games"]}
    seen = set()
    for i, pid in enumerate(picks):
        if not isinstance(pid, str):
            raise ValueError(f"pick {i + 1} is not a string")
        if pid in seen:
            raise ValueError(f"pick {i + 1} repeats an earlier pick")
        seen.add(pid)
        if pid not in visits:
            raise ValueError(f"pick {i + 1} is no game id of this snapshot")
        if not visits[pid] < 25000:
            raise ValueError(f"pick {i + 1} has 25,000 visits or more")
    truth = reference.get("breakouts")
    if not isinstance(truth, list):
        truth = reference.get("ranked")
    if not isinstance(truth, list):
        raise ValueError("the reference has no breakouts")
    bar = reference.get("pass_at")
    if not isinstance(bar, (int, float)):
        bar = 1
    breakouts = set(truth)
    if not picks:
        score = 1.0 if not breakouts else 0.0
    else:
        gain = sum(weight(i + 1) for i, pid in enumerate(picks) if pid in breakouts)
        n = max(len(picks), min(len(breakouts), 10))
        ideal = sum(weight(i + 1) for i in range(n))
        score = gain / ideal
    return score, float(bar)


def run_entry(kit, case_id, out_dir):
    """Run main.py once with only this case mounted; return the .out bytes."""
    in_dir = tempfile.mkdtemp(prefix="validate-in-")
    src = os.path.join(kit, "examples", "input", case_id + ".in")
    with open(src, "rb") as fh:
        data = fh.read()
    with open(os.path.join(in_dir, case_id + ".in"), "wb") as fh:
        fh.write(data)
    env = dict(os.environ)
    env["MAKEFUN_INPUT_DIR"] = in_dir
    env["MAKEFUN_OUTPUT_DIR"] = out_dir
    proc = subprocess.run(
        [sys.executable, MAIN],
        env=env,
        capture_output=True,
        text=True,
        timeout=CASE_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"main.py exited {proc.returncode}: {proc.stderr.strip()}")
    out_path = os.path.join(out_dir, case_id + ".out")
    if not os.path.isfile(out_path):
        raise RuntimeError(f"main.py wrote no {case_id}.out")
    with open(out_path, "rb") as fh:
        return fh.read()


def main():
    kit = find_kit()
    in_names = sorted(
        name[:-3]
        for name in os.listdir(os.path.join(kit, "examples", "input"))
        if name.endswith(".in")
    )
    print(f"kit: {kit}")
    print(f"cases: {len(in_names)} public examples")
    failures = []
    perfect = 0
    for case_id in in_names:
        with open(
            os.path.join(kit, "examples", "input", case_id + ".in"),
            "r",
            encoding="utf-8-sig",
        ) as fh:
            snapshot = json.load(fh)
        with open(
            os.path.join(kit, "examples", "reference", case_id + ".out"),
            "r",
            encoding="utf-8-sig",
        ) as fh:
            reference = json.load(fh)
        out_dir = tempfile.mkdtemp(prefix="validate-out-")
        try:
            raw = run_entry(kit, case_id, out_dir)
            score, bar = check_answer(snapshot, reference, raw)
        except (RuntimeError, ValueError) as exc:
            print(f"  {case_id}: FAIL ({exc})")
            failures.append(case_id)
            continue
        ok = score >= bar - 1e-9
        if score == 1.0:
            perfect += 1
        print(
            f"  {case_id}: score {score:.4f}, bar {bar:g}: "
            f"{'pass' if ok else 'FAIL'}"
        )
        if not ok:
            failures.append(case_id)
    # Determinism: the grader runs the entry twice and both runs must
    # write the same bytes.
    det_ok = False
    try:
        first = run_entry(kit, DETERMINISM_CASE, tempfile.mkdtemp(prefix="validate-det-"))
        second = run_entry(kit, DETERMINISM_CASE, tempfile.mkdtemp(prefix="validate-det-"))
        det_ok = first == second
    except RuntimeError as exc:
        print(f"  determinism ({DETERMINISM_CASE} twice): FAIL ({exc})")
    if det_ok:
        print(f"  determinism ({DETERMINISM_CASE} twice): byte-identical")
    elif DETERMINISM_CASE not in failures:
        failures.append("determinism")
    passed = len(in_names) - len([f for f in failures if f != "determinism"])
    print(
        f"summary: {passed}/{len(in_names)} examples pass their bar "
        f"({perfect} at a perfect 1.0), determinism "
        f"{'ok' if det_ok else 'FAILED'}"
    )
    if failures:
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
