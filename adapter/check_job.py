#!/usr/bin/env python3
"""Check a Harbor job whose result is known. Python standard library only.

    python adapter/check_job.py jobs/check --expect oracle --oracle-values adapter/oracle-values.csv
    python adapter/check_job.py jobs/nop --expect nop

oracle: every submission counts and has the best value the metric can give for that input.
nop: no submission counts and every reward is 0.
"""

import argparse
import csv
import json
import pathlib
import sys

TOLERANCE = 1e-9


def problem(trial, expect, values):
    try:
        score = json.loads((trial / "verifier/score.json").read_text(encoding="utf-8"))
        reward = json.loads((trial / "verifier/reward.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "no score"
    if reward != {"reward": score["reward"], "valid": int(score["valid"]), score["metric"]: score["value"]}:
        return "reward.json and score.json disagree"
    if expect == "nop":
        return (
            None if not score["valid"] and score["reward"] == 0 else f"valid {score['valid']}, reward {score['reward']}"
        )
    if not score["valid"]:
        return f"not valid: {score['reason']}"
    if score["name"] not in values:
        return "no oracle value for this input"
    if abs(score["value"] - values[score["name"]]) > TOLERANCE:
        return f"{score['metric']} {score['value']!r}, expected {values[score['name']]!r}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", type=pathlib.Path)
    parser.add_argument("--expect", choices=("oracle", "nop"), required=True)
    parser.add_argument(
        "--oracle-values", type=pathlib.Path, default=pathlib.Path(__file__).with_name("oracle-values.csv")
    )
    args = parser.parse_args()
    values = {}
    if args.expect == "oracle":
        with open(args.oracle_values, encoding="utf-8", newline="") as f:
            values = {r["name"]: float(r["value"]) for r in csv.DictReader(f)}
    trials = [p.parent for p in sorted(args.job.glob("*/result.json"))]
    problems = {t.name: text for t in trials if (text := problem(t, args.expect, values))}
    for name, text in problems.items():
        print(f"{name}: {text}")
    print(f"{len(trials) - len(problems)} of {len(trials)} trials as expected for {args.expect}")
    sys.exit(bool(problems) or not trials)


if __name__ == "__main__":
    main()
