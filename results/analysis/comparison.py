"""Reconstruct the two nine-task comparisons and inspect the observed program traces."""

import argparse
import csv
import json
from html import escape
from math import isclose
from pathlib import Path
import sys

from metrics import holm, signed_gap

TABLES = Path(__file__).resolve().parents[1] / "tables"
METRICS = {"success_AUC": "AUC", "ATE_RMSE": "ATE", "normalized_MAE": "nMAE", "moment_mAP": "mAP"}
TASKS = (
    "Segmentation",
    "Single object",
    "Multiple objects",
    "Point tracking",
    "Optical flow",
    "Depth",
    "Camera path",
    "Repetition count",
    "Moment retrieval",
)
GROUPS = ("Offline dense", "Online", "Events", "All")


def require(flag, message):
    if not flag:
        raise ValueError(message)


def equal(a, b, field):
    require(
        (a == b == "") or (a != "" and b != "" and isclose(float(a), float(b), rel_tol=0, abs_tol=1e-11)),
        f"Inconsistent {field}",
    )


def read(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def scores(data):
    panels = {}
    for split, size, n in [("All", 9, 303), ("Holdout", 7, 229), ("Public", 4, 74)]:
        panel = {r["task"]: r for r in data if r["split"] == split}
        require(len(panel) == size and sum(int(r["n"]) for r in panel.values()) == n, split)
        ps = {k: float(v["p"]) if v["p"] else None for k, v in panel.items()}
        adjusted = holm(ps)
        for task, r in panel.items():
            equal(r["gap"], signed_gap(float(r["agent"]), float(r["specialist"]), r["direction"]), task)
            if int(r["groups"]) == 1:
                require(all(r[k] == "" for k in ("p", "holm", "low", "high")), "Only one source group")
            else:
                require(float(r["low"]) <= float(r["high"]) and adjusted[task] is not None, "Uncertainty")
                equal(adjusted[task], r["holm"], "Holm correction")
        panels[split] = panel
    require(len(data) == 20 and tuple(panels["All"]) == TASKS, "Expected twenty task and split rows")
    for task in TASKS:
        require(
            sum(int(panel[task]["n"]) for split, panel in panels.items() if split != "All" and task in panel)
            == int(panels["All"][task]["n"]),
            "Split coverage",
        )
    return panels


def transitions(row):
    """Verify all three margins of the before/after outcome matrix."""
    task = row["task"]
    x = {k: int(v) for k, v in row.items() if k != "task"}
    require(all(n >= 0 for n in x.values()), task)
    for i in "WTL":
        require(x["first_" + i] == sum(x[i + j] for j in "WTL"), "First margin for " + task)
        require(x["final_" + i] == sum(x[j + i] for j in "WTL"), "Completed margin for " + task)
        require(x["stable_" + i + i] <= x[i + i], "Unchanged pairs for " + task)
    require(sum(x["first_" + i] for i in "WTL") == x["n"], task)
    require(sum(x[i + j] for i in "WTL" for j in "WTL" if i != j) == x["outcome_changes"], task)
    require(
        sum(x["stable_" + i + i] for i in "WTL")
        == x["both_valid_scores_unchanged"]
        == x["first_both_valid"]
        == x["n"] - x["pair_score_changes"],
        task,
    )
    require(x["pair_score_changes"] == x["agent_score_changes"] + x["expert_score_changes"], task)
    require(x["agent_primary"] + x["agent_score_changes"] == x["n"], task)
    require(
        x["agent_score_changes"]
        == sum(
            x[k] for k in ("agent_planned_repeat", "agent_diagnostic", "agent_coverage", "agent_primary_frame_receipts")
        ),
        task,
    )
    require(x["expert_score_changes"] == x["expert_failures_filled"] <= x["expert_revision_used"], task)
    return x


def robustness(first, final):
    data = json.loads((TABLES / "robustness.json").read_text(encoding="utf-8"))
    swaps = data["swaps"]
    for source, split in [("rgb_stacking", "Holdout"), ("davis", "Public")]:
        x = swaps[source]
        base = first[split]["Point tracking"]
        require(2 ** int(base["groups"]) == x["assignments"], "Paired swaps")
        equal(x["two_sided_as_extreme"] / x["assignments"], x["exact_raw"], source)
        equal(min(1, 9 * x["exact_raw"]), x["conservative_ninefold"], source)
        equal((1 + x["monte_carlo_exceedances"]) / (x["draws"] + 1), base["p"], source)
        equal(x["prespecified_holm"], base["holm"], source)
        equal(100 * float(base["gap"]), x["first_gap_points"], source)
    equal(
        swaps["rgb_stacking"]["first_gap_points"] - swaps["davis"]["first_gap_points"],
        swaps["exploratory_contrast"]["change"],
        "First-attempt source contrast",
    )
    for name, info in data["fixed_first_valid_scores"].items():
        split = {"RGB-Stacking": "Holdout", "DAVIS": "Public"}.get(name, "All")
        key = name if split == "All" else "Point tracking"
        equal(100 * float(first[split][key]["gap"]), info["first"], name)
        equal(100 * float(final[split][key]["gap"]), info["observed"], name)
        lo, hi = info["unit_score_range_points"]
        require(lo <= info["observed"] <= hi, name)
        equal(hi - lo, 100 * info["missing"] / info["n"], name)
    for name, split in [("All", "All"), ("RGB-Stacking", "Holdout"), ("DAVIS", "Public")]:
        items = [row for row in data["precision"] if row["source"] == name]
        require([r["tolerance_px_256"] for r in items] == [1, 2, 4, 8, 16], name)
        mean = lambda field: sum(r[field] for r in items) / 5
        require(abs(mean("first_gap_points") - 100 * float(first[split]["Point tracking"]["gap"])) < 1e-7, name)
        require(
            mean("completed_lower_points")
            <= 100 * float(final[split]["Point tracking"]["gap"])
            <= mean("completed_upper_points"),
            name,
        )
    return data


def comparison():
    first = scores(read("first-attempts"))
    final = scores(read("completed"))
    changes = read("transitions")
    profile = [
        r
        for r in read("profiles")
        if r["split"] == "All" and r["population"] == "All" and r["comparator"] == "Specialist"
    ]
    require(all([r["task"] for r in group] == list(TASKS) for group in (changes, profile)), "Task order")
    results = []
    totals = {}
    for delta, baseline in zip(changes, profile):
        name = delta["task"]
        before, after = first["All"][name], final["All"][name]
        counts = transitions(delta)
        for key, val in counts.items():
            totals[key] = totals.get(key, 0) + val
        require(all(before[k] == after[k] for k in ("metric", "direction", "groups", "n")), name)
        require(
            counts["n"] == int(before["n"])
            and counts["agent_score_changes"] == int(before["agent_failed"])
            and counts["expert_score_changes"] == int(before["specialist_failed"]),
            "Changes for " + name,
        )
        for side, field in zip("WTL", ("agent_leads", "ties", "other_leads")):
            equal(baseline[field], counts["first_" + side], name + " in profiles.csv")
        results.append(
            dict(
                task=name,
                inputs=counts["n"],
                groups=int(after["groups"]),
                metric=after["metric"],
                better=after["direction"],
                agent=float(after["agent"]),
                specialist=float(after["specialist"]),
                gap=float(after["gap"]),
                agent_leads=counts["final_W"],
                ties=counts["final_T"],
                specialist_leads=counts["final_L"],
                first_gap=float(before["gap"]),
                holm=float(after["holm"]) if after["holm"] else None,
            )
        )
    expected = {
        "n": 303,
        "first_both_valid": 282,
        "agent_primary": 293,
        "agent_planned_repeat": 2,
        "agent_diagnostic": 5,
        "agent_coverage": 1,
        "agent_primary_frame_receipts": 2,
        "expert_revision_used": 98,
        "expert_failures_filled": 11,
        "pair_score_changes": 21,
        "outcome_changes": 12,
    }
    require(all(totals[k] == v for k, v in expected.items()), "Coverage and score changes")
    extra = robustness(first, final)
    require(
        sum(abs(r["gap"] - r["first_gap"]) > 1e-12 for r in results) == extra["changed_gaps"] == 6,
        "Number of changes in the nine task gaps",
    )
    require(sum(r["gap"] * r["first_gap"] < 0 for r in results) == extra["sign_reversals"] == 0, "Gap directions")
    return results


def episode(rows, ref):
    """A returned result belongs to the issuing block. A blank return is unobserved."""
    n = int(ref["requests"])
    require([int(x["request"]) for x in rows] == list(range(1, n + 1)), "Request order")
    require(all(int(x["total"]) == n and x["task"] == ref["task"] for x in rows), "Task and length")
    require(len({x["session"] for x in rows}) == 1 and rows[0]["session"].endswith("-primary"), "Session")
    require(rows[0]["start_ds"] == "0" and rows[-1]["end_ds"] == ref["span_ds"], "Span")
    require(sum(int(x["end_ds"]) - int(x["start_ds"]) for x in rows) == int(ref["inside_ds"]), "Duration")
    for x in rows:
        later = x["observed_return_request"]
        block = x["typed_blocks"]
        require(block in ("0", "1") and int(x["end_ds"]) >= int(x["start_ds"]), "Block and time")
        require(
            all(
                v in ("0", "1") and v <= block
                for v in (x["shell_syntax"], x["validation_syntax"], x["submit_syntax"], x["replacement_expression"])
            ),
            "Command marker",
        )
        require(not later or (block == "1" and int(x["request"]) < int(later) <= n), "Result ordering")
        for key in ("image_item", "positive_validation", "zero_exit", "nonzero_or_traceback", "json_error"):
            require(x[key] in (("0", "1") if later else ("",)), "Unobserved " + key)
        require(int(x["verified_session_terminal"]) == int(int(x["request"]) == n), "Terminal request")
    return dict(
        session=rows[0]["session"],
        requests=n,
        blocks=sum(int(x["typed_blocks"]) for x in rows),
        returns=sum(bool(x["observed_return_request"]) for x in rows),
        image_blocks=sum(x["image_item"] == "1" for x in rows),
    )


def programs():
    raw, examples, events = read("programs"), read("examples"), read("episodes")
    require(tuple(r["task"] for r in raw) == TASKS + GROUPS, "Missing validation strata")
    require(tuple(r["task"] for r in examples) == TASKS, "Example order")
    summary = [{k: (v if k == "task" else float(v) if "." in v else int(v)) for k, v in row.items()} for row in raw]
    for x in summary:
        require(x["sessions"] == x["validate_sessions"] + x["without_marker"], "First marker")
        require(
            x["sessions"]
            >= x["validate_sessions"]
            >= x["first_check_tool_result"]
            >= x["eligible"]
            >= x["later_matched"]
            >= x["later_image"]
            >= x["both"]
            >= x["image_then_positive"],
            "Observed returns",
        )
        require(x["eligible"] == x["both"] + x["image_only"] + x["positive_only"] + x["neither_observed"], "Overlap")
        require(x["later_positive"] == x["both"] + x["positive_only"], "Later validation")
        require(x["later_image"] == x["both"] + x["image_only"], "Later image")
        for field in ("first_validate", "remaining"):
            require(x[field + "_q1"] <= x[field + "_median"] <= x[field + "_q3"], "Quartiles")
    for group, ids in zip(summary[9:], ((0, 3, 4, 5, 6), (1, 2), (7, 8), range(9))):
        for key in group:
            if key == "task" or key.endswith(("_q1", "_median", "_q3")):
                continue
            require(group[key] == sum(summary[j][key] for j in ids), f"{group['task']} {key}")
    fields = (
        "sessions",
        "total_requests",
        "validate_sessions",
        "first_check_tool_result",
        "eligible",
        "later_matched",
        "later_image",
        "image_then_positive",
    )
    require([summary[-1][k] for k in fields] == [303, 11387, 302, 290, 284, 256, 255, 205], "Program counts")
    cases = [episode([r for r in events if r["task"] == ref["task"]], ref) for ref in examples]
    require(len(events) == 425 and len({ex["session"] for ex in cases}) == 9, "Illustrated sessions")
    require(
        [sum(x[k] for x in cases) for k in ("requests", "blocks", "returns", "image_blocks")] == [425, 352, 340, 186],
        "Case totals",
    )
    return summary, cases


def display(data):
    print("Completed pairs    ·    301 submitted, 2 reconstructed    ·    gap > 0 favors the agent")
    print(f"{'Task':<20}{'n':>4}  {'Metric':<8}{'Agent':>9}{'Spec.':>9}{'Gap':>10}{'First gap':>11}{'A / T / S':>14}")
    for r in data:
        metric = METRICS.get(r["metric"], r["metric"]) + ("↑" if r["better"] == "up" else "↓")
        counts = "{agent_leads} / {ties} / {specialist_leads}".format(**r)
        print(
            f"{r['task']:<20}{r['inputs']:>4}  {metric:<8}{r['agent']:9.4f}{r['specialist']:9.4f}"
            f"{r['gap']:+10.4f}{r['first_gap']:+11.4f}{counts:>14}"
        )
    print("A / T / S counts inputs led by the agent, tied, or led by the specialist. Units differ by row.")


def render(data):
    """A fixed-width SVG with native score units and within-task frequency bars."""
    ink, muted, green, orange, gray = "#142e3b", "#526775", "#006d67", "#b04e22", "#bdc8ce"
    doc = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="618" viewBox="0 0 1110 618" role="img" aria-labelledby="title desc">',
        '<title id="title">What changes when both predictions are available?</title>',
        '<desc id="desc">Agent and specialist scores on 303 inputs. The gap changes size on six tasks, '
        "with no change in direction. The bars show paired outcome frequency within each task. "
        "The numerical table is available in RESULTS.md.</desc>",
        '<rect width="1110" height="618" fill="#fff"/>',
        '<g font-family="Helvetica, Arial, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, value, size=16, color=ink, weight=400, align="start"):
        doc.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{align}">{escape(str(value))}</text>'
        )

    def rect(x, y, width, height, color):
        doc.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>')

    label(22, 36, "What changes when both predictions are available?", 26, ink, 700)
    label(
        22,
        65,
        "303 paired predictions across nine tasks. Six gaps change in size. All nine keep their direction.",
        17,
        muted,
    )
    rect(20, 81, 1070, 1, ink)
    rect(668, 89, 110, 435, "#f1f5f6")
    label(22, 107, "Task", 16, ink, 700)
    label(223, 107, "Inputs", 15, muted, 600, "end")
    label(247, 107, "Metric", 15, muted, 600)
    for x, word, color in (
        (435, "Agent", green),
        (542, "Specialist", orange),
        (648, "Gap", ink),
        (762, "First gap", muted),
    ):
        label(x, 107, word, 16, color, 700, "end")
    label(806, 107, "Who leads on each input?", 15, ink, 700)
    rect(20, 121, 1070, 1, "#b5c2c8")
    for j, r in enumerate(data):
        y = 150 + 44 * j
        arrow = "↑" if r["better"] == "up" else "↓"
        label(22, y, r["task"], 17, ink, 600)
        label(223, y, r["inputs"], 16, muted, 400, "end")
        label(247, y, METRICS.get(r["metric"], r["metric"]) + " " + arrow, 16, muted)
        for x, field, col in (
            (435, "agent", green),
            (542, "specialist", orange),
            (648, "gap", ink),
            (762, "first_gap", muted),
        ):
            value = format(r[field], "+.4f" if "gap" in field else ".4f").replace("-", "−")
            label(x, y, value, 17, col, 700 if field == "gap" else 400, "end")
        x = 806
        for f, c in (("agent_leads", green), ("ties", gray), ("specialist_leads", orange)):
            width = 162 * r[f] / r["inputs"]
            if width:
                rect(x, y - 13, width, 14, c)
            x += width
        label(1086, y, "{agent_leads} / {ties} / {specialist_leads}".format(**r), 16, ink, 400, "end")
        rect(20, y + 15, 1070, 1, "#dce3e5" if j < 8 else ink)
    label(22, 548, "Positive gaps favor the agent. Arrows show the preferred metric direction.", 15, muted)
    for x, c, word in ((806, green, "Agent"), (891, gray, "Tie"), (957, orange, "Specialist")):
        rect(x, 536, 12, 12, c)
        label(x + 19, 548, word, 15, ink)
    label(
        22,
        575,
        "The score columns use 301 submitted pairs and two reconstructions. First gaps include delivery failures on all 303 inputs.",
        15,
        muted,
    )
    label(
        22,
        600,
        "Each bar spans one task. Lengths show frequencies, while the scores retain the original metric units.",
        15,
        muted,
    )
    return "\n".join(doc + ["</g></svg>"]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--svg", action="store_true", help="print the paired comparison graphic")
    mode.add_argument("--programs", action="store_true", help="inspect validation timing and the nine example sessions")
    fmt = parser.add_mutually_exclusive_group()
    fmt.add_argument("--csv", action="store_true")
    fmt.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.svg and (args.csv or args.json):
        parser.error("Choose one output format")
    data = comparison()
    summary, cases = programs()
    if args.programs:
        data = summary
    if args.svg:
        sys.stdout.write(render(data))
    elif args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    elif args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
    elif args.programs:
        print("First attempts      Checks      Positive   Later link    Image → check     Example      Linked blocks")
        for i, r in enumerate(summary):
            counts = f"{r['validate_sessions']} / {r['sessions']}"
            ref = f"{cases[i]['session']:>16}{cases[i]['returns']:8} / {cases[i]['blocks']}" if i < 9 else ""
            print(
                f"{r['task']:<18}{counts:>11}{r['eligible']:>11}{r['later_matched']:>13}"
                f"{r['image_then_positive']:>14}{ref}"
            )
        print("After the first positive check, 28 online sessions have no later linked return.")
        print("The last columns cover one verified first attempt per task. See FIELDNOTES.md.")
    else:
        display(data)


if __name__ == "__main__":
    main()
