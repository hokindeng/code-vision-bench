"""Rebuild the numerical summary from distribution-safe aggregate CSVs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import profiles
import comparison
from metrics import contributions, holm, mix, signed_gap, supported, TOLERANCES

RESULTS = Path(__file__).resolve().parents[1]
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
CHECKED = {
    f"tables/{name}"
    for name in (
        "completed.csv",
        "design.json",
        "diagnostics.json",
        "episodes.csv",
        "examples.csv",
        "first-attempts.csv",
        "matched.csv",
        "profiles.csv",
        "programs.csv",
        "request-spans.csv",
        "retrieval.csv",
        "robustness.json",
        "sensitivity.csv",
        "tolerances.csv",
        "track.csv",
        "transitions.csv",
        "usage.csv",
    )
} | {"figures/tracking.svg", "figures/requests-light.svg", "figures/requests-dark.svg"}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def close(a, b):
    check(math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12), f"mismatch {a} vs {b}")


def read(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_files(root=RESULTS):
    """Compare the tables, and the figures that no script draws, with SHA256SUMS."""
    listed = set()
    for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        check(name not in listed, f"duplicate checksum entry: {name}")
        listed.add(name)
        file = root / name
        check(
            file.resolve() == file
            and root in file.parents
            and file.is_file()
            and hashlib.sha256(file.read_bytes()).hexdigest() == digest,
            f"file changed or missing: {name}",
        )
    check(CHECKED <= listed, "incomplete checksum manifest")


def number(value):
    return float(value) if value != "" else None


def correction(rows):
    ps = {r["task"]: number(r["p"]) for r in rows}
    check(len(ps) == len(rows), "duplicate task")
    adjusted = holm(ps)
    for r in rows:
        val = adjusted[r["task"]]
        if val is None:
            check(r["holm"] == "", "missing test must not have an adjusted value")
        else:
            close(val, float(r["holm"]))
    return adjusted


def dots():
    seen = {}
    for x in read("tolerances"):
        vals = [float(x["j" + str(t)]) for t in TOLERANCES]
        check(all(0 <= v <= 1 for v in vals) and sorted(vals) == vals, "threshold scores")
        close(math.fsum(vals) / 5, float(x["aj"]))
        key = (x["source"], x["population"], x["system"])
        check(key not in seen, "duplicate threshold row")
        seen[key] = vals
    check(len(seen) == 12, "expected twelve component rows")
    return seen


def curve(vals, source, population):
    return [100 * (a - b) for a, b in zip(vals[source, population, "Agent"], vals[source, population, "CoTracker3"])]


def report(weight=47 / 75):
    axes = profiles.verify()
    check(profiles.render(axes) == (FIGURES / "radar.svg").read_text(encoding="utf-8"), "radar figure")
    design = json.loads((TABLES / "design.json").read_text())
    records = read("first-attempts")
    families = {k: [r for r in records if r["split"] == k] for k in ("All", "Holdout", "Public")}
    positive = []
    for split, rows in families.items():
        adjusted = correction(rows)
        for r in rows:
            name = r["task"]
            gap = signed_gap(float(r["agent"]), float(r["specialist"]), r["direction"])
            close(float(r["gap"]), gap)
            check(0 < int(r["groups"]) <= int(r["n"]), name)
            if supported(gap, number(r["low"]), adjusted[name], int(r["specialist_failed"])):
                positive.append((split, name))
    check(positive == [("Holdout", "Point tracking")], "decision rule")
    check([sum(int(r["n"]) for r in rows) for rows in families.values()] == [303, 229, 74], "split totals")
    main = {r["task"]: r for r in families["All"]}
    check(len(main) == 9 and len(records) == 20, "task panel")
    for name, row in main.items():
        check(
            sum(int(r["n"]) for r in records if r["split"] != "All" and r["task"] == name) == int(row["n"]),
            "split counts",
        )
    usage = read("usage")
    check(sum(float(r["total"]) for r in usage) == 11387, "primary request total")
    check(sum(float(r["at_limit"]) for r in usage) == 7, "sessions reaching the cap")
    for r in usage:
        check(int(float(r["n"])) == int(main[r["task"]]["n"]), "usage denominator")
        check(int(float(r["failed"])) == int(main[r["task"]]["agent_failed"]), "usage failures")
    for side in ("agent", "specialist"):
        n = sum(int(r["n"]) - int(r[side + "_failed"]) for r in main.values())
        check(n == design["primary_valid_" + side], "submission totals")
    tally = read("sensitivity")
    check(sum(int(r["repeats"]) for r in tally) == 35, "repeat count")
    check(sum(int(r["both"]) for r in tally) == 282, "both-valid count")
    for r in tally:
        name = r["task"]
        close(signed_gap(float(r["agent"]), float(r["specialist"]), main[name]["direction"]), float(r["gap"]))
    check(list(design["paired_stage_counts"].values()) == [282, 293, 295, 300, 301, 303], "coverage stages")
    panel = comparison.comparison()
    programs, cases = comparison.programs()
    check(comparison.render(panel) == (FIGURES / "comparison.svg").read_text(encoding="utf-8"), "comparison figure")
    lines = [
        "# Numerical results",
        "",
        "[Protocol](PROTOCOL.md) · [Analysis](README.md) · [Nine cases](FIELDNOTES.md)",
        "",
        "## Paired predictions on all 303 inputs",
        "",
        "![Completed scores and first-attempt gaps](figures/comparison.svg)",
        "",
        "The two comparisons score the same 303 inputs. The completed set contains 301 submitted pairs "
        "and two reconstructions from frame records. The first-attempt column includes delivery failures. "
        "Each row uses its own metric. A positive gap favors the agent.",
        "",
        "| Task | Inputs | Metric | Agent | Specialist | Gap | First gap | Leads / ties / trails |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in panel:
        arrow = "↑" if r["better"] == "up" else "↓"
        lines.append(
            f"| {r['task']} | {r['inputs']} | {r['metric']} {arrow} | {r['agent']:.4f} | "
            f"{r['specialist']:.4f} | {r['gap']:+.4f} | {r['first_gap']:+.4f} | "
            f"{r['agent_leads']} / {r['ties']} / {r['specialist_leads']} |"
        )
    lines.extend(
        [
            "",
            "Of the 21 pairs with a changed score, 12 change which system leads or whether the scores tie. "
            "The 282 pairs with two valid first submissions keep their scores. "
            "[Transition counts](tables/transitions.csv) · [All groups, intervals and tests](tables/completed.csv)",
            "",
            "## First attempts",
            "",
            "Every input counts, including those with a missing submission.",
            "The final column counts agent and specialist failures in that order.",
            "",
            "| Task | n | Metric | Agent | Specialist | Gap | Holm p | Failures |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, x in main.items():
        p = f"{float(x['holm']):.4f}" if x["holm"] else "—"
        arrow = "↑" if x["direction"] == "up" else "↓"
        lines.append(
            f"| {name} | {x['n']} | {x['metric']} {arrow} | {float(x['agent']):.4f} | "
            f"{float(x['specialist']):.4f} | {float(x['gap']):+.4f} | {p} | "
            f"{x['agent_failed']}/{x['specialist_failed']} |"
        )
    lines.extend(
        [
            "",
            "No full task clears the prespecified criterion. The only supported subgroup is "
            "point tracking on the 47 project-held-out RGB-Stacking inputs.",
            "",
            "## How often does each side lead?",
            "",
            "![Task profiles with exact outcome counts](figures/radar.svg)",
            "",
            "These counts use first attempts. A tie earns half credit. "
            "The shares retain frequency and discard the size of each gap.",
            "",
            "| Task | Agent leads | Ties | Specialist leads | Agent share | Specialist share | Median signed gap |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in axes:
        a, t, b = profiles.counts(r)
        x, y = profiles.shares(r)
        lines.append(f"| {r['task']} | {a} | {t} | {b} | {x:.2%} | {y:.2%} | {float(r['gap_median']):+.4f} |")
    lines.extend(
        [
            "",
            "The agent leads on 14 counting videos and trails on five, yet has higher mean error. "
            "One zero reference contributes 94.6% of the agent’s total normalized error. "
            "The depth and camera comparisons use only one and two source groups, respectively.",
            "",
            "## Point tracking",
            "",
            "Mean Jaccard differences in points by tolerance.",
            "",
            "| Source | Inclusion | 1 px | 2 px | 4 px | 8 px | 16 px | AJ |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    vals = dots()
    means = {}
    for source, split in [("All", "All"), ("RGB-Stacking", "Holdout"), ("DAVIS", "Public")]:
        for pop in ("All", "Both"):
            c = curve(vals, source, pop)
            mean = math.fsum(c) / 5
            means[source, pop] = mean
            if pop == "All":
                row = next(r for r in families[split] if r["task"] == "Point tracking")
                close(mean, float(row["gap"]) * 100)
            lines.append(f"| {source} | {pop} | " + " | ".join(f"{v:+.2f}" for v in c + [mean]) + " |")
    a, b = (means[s, "All"] for s in ("RGB-Stacking", "DAVIS"))
    close(mix(47 / 75, a, b), means["All", "All"])
    j, f = contributions(means["All", "All"], means["All", "Both"], 75, 72)
    lines.extend(
        [
            "",
            f"The 72 jointly valid pairs contribute {j:+.2f} points and three missing "
            f"outputs contribute {f:+.2f} points to the mean across all 75 inputs.",
            "",
            f"Giving RGB-Stacking {100 * weight:.2f}% of the weight yields {mix(weight, a, b):+.2f} "
            "AJ points at the observed source means. This is descriptive reweighting.",
            "",
        ]
    )
    matched = read("matched")
    adj = correction(matched)
    check(sum(int(r["n"]) for r in matched) == 50, "matched inputs")
    check(sum(int(r["both_valid"]) for r in matched) == 46, "matched submissions")
    for r in matched:
        close(float(r["gap"]), signed_gap(float(r["iterative"]), float(r["one_request"]), main[r["task"]]["direction"]))
    check(all(v is None or v > 0.05 for v in adj.values()), "matched inference")
    lines.extend(
        [
            "## Matched controls",
            "",
            f"{sum(float(x['gap']) > 0 for x in matched)} of nine point estimates favor iteration. "
            "No comparison survives its own nine-task correction. Both conditions allow code.",
            "",
        ]
    )
    windows = read("request-spans")
    full_window = windows[-1]
    check(full_window["task"] == "All" and len(windows) == 10, "request span strata")
    for field in ("n", "views", "paired", "shorter"):
        check(sum(int(row[field]) for row in windows[:-1]) == int(full_window[field]), field)
    lines.extend(
        [
            "## Model request windows",
            "",
            f"Primary sessions recorded {int(full_window['views']):,} image presentations. "
            f"On the matched inputs the median request span was "
            f"{float(full_window['paired_primary_minutes']):.2f} minutes for iteration and "
            f"{float(full_window['single_minutes']):.2f} minutes for one request. "
            "This excludes execution after the final response.",
            "",
        ]
    )
    strata = read("retrieval")
    check(sum(int(r["n"]) for r in strata) == 98, "retrieval denominator")

    def avg(field):
        return math.fsum(float(r[field]) * int(r["n"]) for r in strata) / 98

    key = "Moment retrieval"
    close(avg("agent"), float(main[key]["agent"]))
    close(avg("original"), float(main[key]["specialist"]))
    repair = design["retrieval_repair"]
    original_ps = {k: number(v["p"]) for k, v in main.items()}
    original_ps[key] = repair["p"]
    close(holm(original_ps)[key], repair["holm"])
    full = [r for r in read("completed") if r["split"] == "All"]
    after = correction(full)
    for r in full:
        close(float(r["gap"]), signed_gap(float(r["agent"]), float(r["specialist"]), main[r["task"]]["direction"]))
    updated = next(r for r in full if r["task"] == key)
    close(avg("revised"), float(updated["specialist"]))
    lines.extend(
        [
            "## Specialist repair and later coverage",
            "",
            f"The first-attempt retrieval gap of {100 * (avg('agent') - avg('original')):+.2f} points "
            f"becomes {100 * (avg('agent') - avg('revised')):+.2f} after the isolated specialist repair "
            f"(raw p = {repair['p']:.4f}, adjusted p = {repair['holm']:.4f}).",
            "",
            f"The mixed-budget analysis has a different family ranking (adjusted p = {after[key]:.4f}). "
            "It includes 301 submitted pairs and two reconstructed files. It is exploratory.",
            "",
        ]
    )
    lines.extend(
        [
            "## What do the matched inputs imply?",
            "",
            "A response can keep executing after the last recorded request. The clock below "
            "covers only the interval from the first request to the last response. "
            "No matched spans tie. The last column bounds the intersection of the preceding counts.",
            "",
            "| Task | Inputs | Iterative more accurate | Iterative shorter | Both |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for task, n, w, shorter, lo, hi in profiles.span_bounds():
        bounds = str(lo) if lo == hi else f"{lo}–{hi}"
        lines.append(f"| {task} | {n} | {w} | {shorter} | {bounds} |")
    lines.extend(
        [
            "",
            "## What does the agent check?",
            "",
            "The first column counts sessions with a validation statement. The next counts sessions with "
            "a positive return linked to the first check. The last two columns require evidence after that check. "
            "A blank return leaves the outcome unknown.",
            "",
            "| Task | Check / sessions | Positive | Later return | Image then positive | Example | Linked / typed blocks |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for r, c in zip(programs, cases):
        lines.append(
            f"| {r['task']} | {r['validate_sessions']} / {r['sessions']} | {r['eligible']} | "
            f"{r['later_matched']} | {r['image_then_positive']} | {c['session']} | {c['returns']} / {c['blocks']} |"
        )
    lines.extend(
        [
            "",
            "Among 284 positive first checks, 255 sessions later returned an image. "
            "In 205 the image preceded another positive check. No later return was linked in the 28 online "
            "sessions with positive first checks. [Read the nine cases](FIELDNOTES.md).",
            "",
        ]
    )
    lines.extend(
        [
            "",
            "See [paired distributions](tables/profiles.csv) for all 59 comparisons, "
            "[nine examples](tables/examples.csv) for the shape of one submission per task and "
            "[the protocol](PROTOCOL.md) for inclusion and weighting.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix", type=float, help="fraction of RGB-Stacking inputs, from 0 to 1")
    args = parser.parse_args()
    verify_files()
    baseline = report()
    check(baseline == (RESULTS / "RESULTS.md").read_text(encoding="utf-8"), "reference summary")
    print(baseline if args.mix is None else report(args.mix))
