"""Validate matched comparisons and render the first-attempt profile from counts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


TABLES = Path(__file__).resolve().parents[1] / "tables"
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
LABELS = ("Masks", "Box", "IDs", "Points", "Flow", "Depth", "Poses", "Counts", "Moments")
COUNTS = ("agent_leads", "ties", "other_leads")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def same(x, y):
    check(math.isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-12), f"Inconsistent estimates {x} and {y}")


def read(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def credit(a, t, b):
    """Count a tie as one half. Never average native task metrics across tasks."""
    check(all(type(v) is int and v >= 0 for v in (a, t, b)) and a + t + b > 0, "Invalid counts")
    return (2 * a + t) / (2 * (a + t + b))


def counts(row):
    return tuple(int(row[k]) for k in COUNTS)


def shares(row):
    a, t, b = counts(row)
    return credit(a, t, b), credit(b, t, a)


def verify(rows=None):
    """Check group identity, task scores, denominators, ties, failures and diagnostics."""
    rows = read("profiles") if rows is None else rows
    first = {(r["task"], r["split"]): r for r in read("first-attempts")}
    both = {r["task"]: r for r in read("sensitivity")}
    control = {r["task"]: r for r in read("matched")}
    revised = read("retrieval")
    diagnostics = json.loads((TABLES / "diagnostics.json").read_text(encoding="utf-8"))
    expected = {(t, s, p, "Specialist") for t, s in first for p in ("All", "Both")}
    expected.update((t, "All", "All", c) for t in TASKS for c in ("One request", "Repeat"))
    expected.add(("Moment retrieval", "All", "All", "Revised specialist"))
    index = {(r["task"], r["split"], r["population"], r["comparator"]): r for r in rows}
    check(len(rows) == len(index) == 59 and set(index) == expected, "Missing or duplicated profile")
    for (t, s, pop, comparator), r in index.items():
        base = first[t, s]
        check(all(r[k] == base[k] for k in ("metric", "direction")), "Metric or direction")
        n, g, a, b, x, valid = (
            int(r[k]) for k in ("n", "groups", "agent_failed", "other_failed", "both_failed", "both_valid")
        )
        check(0 <= x <= min(a, b) <= max(a, b) <= n and valid == n - a - b + x, "Delivery counts")
        check(0 < g <= n and sum(counts(r)) == n, "Input counts")
        for value, key in zip(shares(r), ("agent_share", "other_share")):
            same(value, r[key])
        if comparator == "Repeat":
            check(n == int(both[t]["repeats"]), "Repeat count")
            for key in ("agent_score", "other_score", "gap_q1", "gap_median", "gap_q3"):
                check(r[key] == "", "Repeat estimate must be absent")
            check(
                (n == 1 and not r["median_absolute_gap"])
                or (n > 1 and 0 <= float(r["median_absolute_gap"]) < math.inf),
                "Absolute gap",
            )
            continue
        check(not r["median_absolute_gap"], "Unexpected repeat statistic")
        if comparator == "One request":
            c = control[t]
            check(
                (n, g, a, b, valid)
                == tuple(int(c[k]) for k in ("n", "groups", "iterative_failed", "one_failed", "both_valid")),
                "Control delivery",
            )
            same(r["agent_score"], c["iterative"])
            same(r["other_score"], c["one_request"])
            check(not any(r[k] for k in ("gap_q1", "gap_median", "gap_q3")), "Control quartiles")
            continue
        q = [float(r[k]) for k in ("gap_q1", "gap_median", "gap_q3")]
        check(all(math.isfinite(x) for x in q) and q == sorted(q), "Signed quartiles")
        if comparator == "Revised specialist":
            check(n == g == valid == sum(int(x["n"]) for x in revised), "Repaired coverage")
            for key, k in [("agent_score", "agent"), ("other_score", "revised")]:
                same(r[key], math.fsum(int(x["n"]) * float(x[k]) for x in revised) / n)
        elif pop == "Both":
            all_pairs = index[t, s, "All", "Specialist"]
            check(valid == n == int(all_pairs["both_valid"]) and g <= int(all_pairs["groups"]), "Paired subset")
            check(all(i <= j for i, j in zip(counts(r), counts(all_pairs))), "Subset counts")
            if s == "All":
                check(n == int(both[t]["both"]), "Delivered rows")
                same(r["agent_score"], both[t]["agent"])
                same(r["other_score"], both[t]["specialist"])
        else:
            check(
                (n, g, a, b) == tuple(int(base[k]) for k in ("n", "groups", "agent_failed", "specialist_failed")),
                "First attempts",
            )
            same(r["agent_score"], base["agent"])
            same(r["other_score"], base["specialist"])
    for t in TASKS:
        for pop in ("All", "Both"):
            full = index[t, "All", pop, "Specialist"]
            split = [index[t, s, pop, "Specialist"] for s in ("Holdout", "Public") if (t, s) in first]
            for k in (*COUNTS, "agent_failed", "other_failed", "both_failed", "n"):
                check(sum(int(r[k]) for r in split) == int(full[k]), "Split totals")
    for arm, panel in [("Repeat", "repeat"), ("One request", "one_pass")]:
        rr = [index[t, "All", "All", arm] for t in TASKS]
        d = diagnostics["matched_panels"][panel]
        n, both_ok, a, b, missing = [
            sum(int(r[k]) for r in rr) for k in ("n", "both_valid", "agent_failed", "other_failed", "both_failed")
        ]
        check(
            n == d["n"]
            and [both_ok, b - missing, a - missing, missing] == d["verified_both_first_only_other_only_neither"],
            "Matched attendance",
        )
        for k in ("first_ds", "comparator_ds"):
            check(d["span"][k] == d["in_requests"][k] + d["between"][k], "Request span")
    for name, split in (("All", "All"), ("RGB-Stacking", "Holdout"), ("DAVIS", "Public")):
        d = diagnostics["tracking"][name]
        r = index["Point tracking", split, "All", "Specialist"]
        check((d["higher"]["n"], 0, d["lower"]["n"] + d["missing"]["n"]) == counts(r), "AJ counts")
        check(d["missing"]["n"] == int(r["agent_failed"]) and d["n"] == int(r["n"]), "AJ deliveries")
        same(sum(d[k]["points"] for k in ("higher", "lower", "missing")), d["points"])
        same(d["points"], 100 * float(first["Point tracking", split]["gap"]))
        for key, limit in [("gain_over_5_10_20", "higher"), ("delivered_loss_over_5_10_20", "lower")]:
            l, m, h = d[key]
            check(0 <= h <= m <= l <= d[limit]["n"], "AJ tails")
    d = diagnostics["recovery"]
    scores = d["cohort_hota"]
    base = first["Multiple objects", "All"]
    check(
        scores["n"] == int(base["n"]) == d["patched_read_successes"]
        and d["original_read_failures"] - d["large_valid_submissions"] == int(base["agent_failed"]),
        "Frame replay",
    )
    same(scores["expert"], base["specialist"])
    same(scores["primary"], base["agent"])
    recovered = next(r for r in read("completed") if (r["task"], r["split"]) == ("Multiple objects", "All"))
    same(scores["including_derived"], recovered["agent"])
    return [index[t, "All", "All", "Specialist"] for t in TASKS]


def span_bounds():
    """Bounds on wins with shorter spans, using only the two task-level margins."""
    controls = {r["task"]: r for r in read("profiles") if r["comparator"] == "One request"}
    result = []
    for row in read("request-spans"):
        if row["task"] == "All":
            continue
        r = controls[row["task"]]
        n, wins = int(r["n"]), int(r["agent_leads"])
        shorter = n - int(row["shorter"])
        check(n == int(row["paired"]) and 0 <= shorter <= n, "Span margins")
        result.append((r["task"], n, wins, shorter, max(0, wins + shorter - n), min(wins, shorter)))
    return result


def point(i, fraction, x=285, y=314, radius=192):
    theta = i * math.tau / len(TASKS)
    return x + math.sin(theta) * radius * fraction, y - math.cos(theta) * radius * fraction


def render(rows):
    """Create an offline, accessible SVG with two complementary polylines and a data table."""
    check([r["task"] for r in rows] == list(TASKS), "Axis order")
    ink, muted, teal, blue, line = "#172f42", "#465f70", "#006e65", "#2e5f9b", "#cedce2"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 634" role="img" aria-labelledby="title desc">',
        '<title id="title">Which system leads on the same input?</title>',
        '<desc id="desc">First attempts with half credit for a tie. Each axis runs from zero to one. '
        + " ".join(
            f"{escape(r['task'])} has {a} agent leads, {t} ties, {b} specialist leads."
            for r in rows
            for a, t, b in [counts(r)]
        )
        + "</desc>",
        '<rect width="1240" height="634" rx="18" fill="#f7fafb"/>',
        f'<g font-family="Helvetica,Arial,sans-serif" fill="{ink}">',
    ]

    def text(x, y, value, size=18, color=ink, anchor="start", weight=400):
        out.append(
            f'<text text-anchor="{anchor}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    def segment(x1, y1, x2, y2, color=line, w=1, extra=""):
        out.append(f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{w}"{extra}/>')

    def polygon(fracs, color, width=1, extra=""):
        vertices = " ".join("%.2f,%.2f" % point(i, v) for i, v in enumerate(fracs))
        out.append(
            f'<polygon points="{vertices}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{extra}/>'
        )

    def marker(x, y, side):
        if side == 0:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{teal}" stroke="white" stroke-width="1.6"/>')
        else:
            out.append(
                f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="white" stroke="{blue}" stroke-width="2.8"/>'
            )

    dashed = ' stroke-dasharray="8 5"'
    text(36, 47, "Which system leads on the same input?", 28, weight=700)
    for side, x, name, color in ((0, 705, "Coding agent", teal), (1, 946, "Task specialist", blue)):
        segment(x, 39, x + 52, 39, color, 3, dashed if side else "")
        marker(x + 26, 39, side)
        text(x + 64, 46, name, 21, color, weight=700)
    for k in (0.25, 0.5, 0.75, 1.0):
        polygon([k] * 9, "#8196a4" if k == 0.5 else line, 2 if k == 0.5 else 1.25)
    for i, name in enumerate(LABELS):
        segment(*point(i, 0), *point(i, 1), line, 1.25)
        x, y = point(i, 1.11)
        text(x, y + 6, name, 18, ink, "middle" if i == 0 else ("start" if i < 5 else "end"), 600)
    for side, color in ((1, blue), (0, teal)):
        values = [shares(r)[side] for r in rows]
        polygon(values, color, 3.4, dashed if side else "")
        for i, v in enumerate(values):
            marker(*point(i, v), side)
    text(285, 565, "Rings at 25%, 50%, 75% and 100%", 17, muted, "middle")
    start, end = 578, 1201
    columns = [start + 6, 854, 919, 981, 1078, 1194]
    text(start + 6, 98, "First attempts", 17, muted, weight=600)
    for x, name in zip(columns[1:], ("A", "Tie", "S", "Agent", "Specialist")):
        text(x, 98, name, 17, muted, "end", 600)
    segment(start, 112, end, 112, "#90a6b2", 1.6)
    for i, r in enumerate(rows):
        y = 145 + 46 * i
        text(columns[0], y, r["task"], 19)
        for j, v in enumerate(counts(r)):
            text(columns[j + 1], y, v, 19, ink, "end")
        for side, val in enumerate(shares(r)):
            text(columns[side + 4], y, f"{val:.2%}", 19, (teal, blue)[side], "end", 600)
        segment(start, y + 14, end, y + 14)
    text(start + 6, 565, "A and S count outright leads. Each system gets half of each tie.", 17, muted)
    segment(36, 583, 1202, 583)
    text(
        36,
        614,
        "All 303 first attempts count, including failures. Read each axis separately. The enclosed area has no score interpretation.",
        18,
        ink,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--svg", action="store_true", help="Write the standalone figure to stdout")
    mode.add_argument("--bounds", action="store_true", help="Show Table 18 paired time and score bounds")
    args = parser.parse_args()
    rows = verify()
    if args.svg:
        print(render(rows), end="")
        return
    if args.bounds:
        print("Iterative versus one request. Time is the observed request span.")
        print(f"{'Task':<20}{'Pairs':>7}{'Better':>9}{'Shorter':>9}{'Both (range)':>16}")
        for t, n, w, shorter, low, high in span_bounds():
            print(f"{t:<20}{n:>7}{w:>9}{shorter:>9}{str(low) + ' to ' + str(high):>16}")
        return
    print(f"{'First attempts':<20}{'Agent':>6}{'Tie':>5}{'Spec.':>7}{'Agent share':>14}{'Spec. share':>14}")
    for r in rows:
        a, t, b = counts(r)
        x, y = shares(r)
        print(f"{r['task']:<20}{a:>6}{t:>5}{b:>7}{x:>14.2%}{y:>14.2%}")
    print("A lead counts once and a tie counts half. Each row is a separate comparison.")


if __name__ == "__main__":
    main()
