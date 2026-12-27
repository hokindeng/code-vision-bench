"""Compare nine video tasks and reproduce the Code Vision tables offline."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from figure import gap_chart, render

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent / (HERE / "analysis.path").read_text(encoding="utf-8").strip()
MANIFEST = (HERE / "analysis.sha256").read_text(encoding="ascii").strip()
COLUMNS = "frame,ref_x,ref_y,ref_visible,pred_x,pred_y,pred_visible".split(",")
PROFILE_FILES = {"profiles.py", "profiles.csv", "radar.svg", "diagnostics.json", "examples.csv"}
COMPARISON_FILES = {"completed.csv", "transitions.csv", "programs.csv", "episodes.csv",
                    "robustness.json", "comparison.py", "FIELDNOTES.md", "comparison.svg"}


def verify_files(base, pin=None):
    manifest = (base / "SHA256SUMS").read_bytes()
    if pin is not None and hashlib.sha256(manifest).hexdigest() != pin:
        raise ValueError("unexpected analysis manifest")
    names = set()
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ")
        if name in names:
            raise ValueError(f"duplicate manifest entry: {name}")
        names.add(name)
        path = base / name
        if (path.resolve() != path or base not in path.parents or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError(f"file changed or missing: {name}")
    return names


def load_analysis():
    """Check the frozen manifest before importing the original scoring code."""
    names = verify_files(ANALYSIS, MANIFEST)
    if names & PROFILE_FILES and not PROFILE_FILES <= names:
        raise ValueError("incomplete task profile files")
    if not COMPARISON_FILES <= names:
        raise ValueError("incomplete completed-pair analysis")
    sys.path.insert(0, str(ANALYSIS))
    import metrics
    import reproduce
    return metrics, reproduce, names


def trace(path, limit):
    """Print what the agent said and ran in one public trace file."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        lines = [json.loads(line) for line in stream]
    head = lines[0]
    print(f"{head['input_id']} | {head['task']} | {head['run']} | {head['requests']} requests")
    items = {x["index"]: x["item"] for x in lines if x["kind"] == "item"}
    for row in lines:
        if row["kind"] != "response":
            continue
        print(f"\n--- request {row['request']}, finished at {row['end_s']:.0f} s")
        for index in dict.fromkeys(row["output"]):
            item = items[index]
            text = item.get("input") or "\n".join(
                part.get("text", "") for part in item.get("content") or [])
            if text:
                print(text if len(text) <= limit else text[:limit] + " ...")


def track_rows(path):
    """Read a single query track, with the first visible reference at frame zero."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != COLUMNS:
            raise ValueError("expected header " + ",".join(COLUMNS))
        for frame, cells in enumerate(rows):
            if len(cells) != len(COLUMNS) or cells[0] != str(frame):
                raise ValueError(f"expected seven fields for frame {frame}")
            _, x, y, visible, a, b, predicted = cells
            if visible not in ("0", "1") or predicted not in ("0", "1"):
                raise ValueError(f"expected visibility 0 or 1 at frame {frame}")
            if frame == 0 and visible != "1":
                raise ValueError("the query must be visible at frame zero")
            coords = [float(v) for v in (x, y, a, b)]
            if not all(map(math.isfinite, coords)):
                raise ValueError(f"non-finite coordinate at frame {frame}")
            x, y, a, b = coords
            yield frame, 0, x, y, visible == "1", a, b, predicted == "1"


def score(args, metrics):
    if args.csv is None:
        if (args.width, args.height) != (256, 256):
            raise ValueError("custom dimensions require --csv")
        rows = [(t, 0, x, 40, True, x + (args.shift if t else 0), 40, True)
                for t, x in enumerate((20, 24, 28, 32))]
        label = f"Synthetic track | horizontal shift {args.shift:g} px"
    else:
        rows = track_rows(args.csv)
        label = f"Single track | {args.width} x {args.height}"
    components, aj = metrics.point_jaccard(rows, args.width, args.height)
    print(label)
    print("  ".join(f"J@{t}={v:.4f}" for t, v in components.items()))
    print(f"AJ = {aj:.4f}")


def tasks(reproduce, as_csv):
    """Print one full-sample row per task. Keep the original fields for CSV."""
    rows = [r for r in reproduce.read("first-attempts") if r["split"] == "All"]
    reproduce.check(len({r["task"] for r in rows}) == len(rows) == 9, "task coverage")
    if as_csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    print("First attempts | 303 pairs | positive gap favors Codex")
    print(f"{'Task':<18} {'n':>3}  {'Metric':<16}   Codex    Expert       Gap   Holm p   Fail")
    for row in rows:
        metric = row["metric"] + (" ↑" if row["direction"] == "up" else " ↓")
        p = f"{float(row['holm']):.4f}" if row["holm"] else "—"
        failed = f"{row['agent_failed']}/{row['specialist_failed']}"
        print(f"{row['task']:<18} {row['n']:>3}  {metric:<16} "
              f"{float(row['agent']):7.4f}   {float(row['specialist']):7.4f}  "
              f"{float(row['gap']):+8.4f}   {p:>6}   {failed:>4}")
    print("Failures are Codex/expert. The 11 expert failures rule out a retrieval claim.")
    print("Depth has one source group. No test is available for that row.")
    print("No full task meets the prespecified superiority rule.")


def paired_rows(reproduce):
    """Match the same nine input sets without reusing one panel's tests in the other."""
    primary = [r for r in reproduce.read("first-attempts") if r["split"] == "All"]
    later = [r for r in reproduce.read("completed") if r["split"] == "All"]
    completed = {r["task"]: r for r in later}
    reproduce.check(len(primary) == len(later) == len(completed) == 9 and
                    {r["task"] for r in primary} == set(completed), "different task sets")
    rows = []
    for first in primary:
        name = first["task"]
        after = completed[name]
        for field in ("n", "metric", "direction", "groups"):
            reproduce.check(first[field] == after[field], f"different {field} for {name}")
        row = {k: first[k] for k in ("task", "n", "groups", "metric", "direction")}
        for label, source in (("completed", after), ("first", first)):
            for field in ("agent", "specialist", "gap", "low", "high", "p", "holm"):
                row[f"{label}_{field}"] = source[field]
        for side in ("agent", "specialist"):
            row[f"first_{side}_failed"] = first[f"{side}_failed"]
        rows.append(row)
    design = json.loads((ANALYSIS / "design.json").read_text(encoding="utf-8"))
    count = sum(int(r["n"]) for r in rows)
    missing = [sum(int(r[f"first_{side}_failed"]) for r in rows)
               for side in ("agent", "specialist")]
    stages = design["paired_stage_counts"]
    reproduce.check(count == design["inputs"] == stages["reconstructed"] and
                    count - sum(missing) == stages["first"], "paired delivery counts")
    for side, failed in zip(("agent", "specialist"), missing, strict=True):
        reproduce.check(count - failed == design[f"primary_valid_{side}"], f"{side} delivery")
    return rows, stages


def show_comparison(rows, stages, args):
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    if args.svg:
        print(gap_chart(rows, args.svg), end="")
        return
    count = stages["reconstructed"]
    print(f"Completed pairs (exploratory) | {stages['additional']} submitted + "
          f"{count - stages['additional']} reconstructed = {count}")
    print(f"First attempts (prespecified) | {stages['first']} valid pairs | "
          f"{count} scored with fallbacks")
    print("Gaps use the original units. Positive favors the agent. Compare within each row.")
    print(f"{'Task':<18} {'n':>3}  {'Metric':<16}  {'Completed':>10}  {'First':>10}")
    for row in rows:
        metric = row["metric"] + (" ↑" if row["direction"] == "up" else " ↓")
        print(f"{row['task']:<18} {row['n']:>3}  {metric:<16}  "
              f"{float(row['completed_gap']):+10.4f}  {float(row['first_gap']):+10.4f}")
    changed = sum(not math.isclose(float(r["completed_gap"]), float(r["first_gap"]),
                                   abs_tol=1e-12, rel_tol=1e-12) for r in rows)
    reversed_sign = sum(float(r["completed_gap"]) * float(r["first_gap"]) < 0 for r in rows)
    print(f"{changed} gaps changed in magnitude | {reversed_sign} sign reversals")
    print("No full task met the prespecified superiority criterion on first attempts.")


def examples(reproduce):
    """Read the nine submission examples selected independently of visual score."""
    records = reproduce.read("examples")
    panel = [r for r in reproduce.read("first-attempts") if r["split"] == "All"]
    reproduce.check(len(records) == len(panel) == 9, "expected one example per task")
    print("First verified primary session per task in anonymized ID order")
    print("Span covers first HTTP start to last response. These are individual examples.")
    for example, task in zip(records, panel, strict=True):
        eligible = int(task["n"]) - int(task["agent_failed"])
        reproduce.check(example["task"] == task["task"] and int(example["eligible"]) == eligible,
                        "example selection pool")
        span = int(example["span_ds"])
        inside = int(example["inside_ds"])
        reproduce.check(0 <= inside <= span and int(example["requests"]) > 0, "example span")
        print(f"\n{example['task']} | {example['access']} | {example['frames']} frames")
        print(f"  {example['requests']} requests over {span / 10:.1f} s | "
              f"{inside / 10:.1f} s inside requests")
        print(f"  Output: {example['output']}")


def tracking(reproduce):
    records = {r["split"]: r for r in reproduce.read("first-attempts")
               if r["task"] == "Point tracking"}
    values = reproduce.dots()
    for source, split in (("RGB-Stacking", "Holdout"), ("DAVIS", "Public"), ("All", "All")):
        row = records[split]
        curve = reproduce.curve(values, source, "All")
        gap = math.fsum(curve) / len(curve)
        reproduce.close(gap, float(row["gap"]) * 100)
        yield source, int(row["n"]), gap, float(row["low"]) * 100, float(row["high"]) * 100


def compare(rows, weight, metrics):
    print("First attempts | Agent minus CoTracker3 in AJ points")
    print("Source           n      Gap      95% interval")
    for name, n, gap, low, high in rows:
        print(f"{name:13}  {n:3}   {gap:+6.2f}   [{low:+6.2f}, {high:+6.2f}]")
    print("Only RGB-Stacking clears the holdout rule. No full task clears it.")
    if weight is not None:
        result = metrics.mix(weight, rows[0][2], rows[1][2])
        print(f"Descriptive mix | RGB-Stacking {weight:.2%} | {result:+.2f} AJ points")


def main():
    parser = argparse.ArgumentParser(prog="python3 -B study", description=__doc__)
    parser.add_argument("--mix", type=float, help="RGB-Stacking weight from 0 to 1")
    subs = parser.add_subparsers(dest="action")
    example = subs.add_parser("score", help="score a synthetic or CSV track")
    group = example.add_mutually_exclusive_group()
    group.add_argument("--shift", type=float, default=1, help="horizontal error in pixels")
    group.add_argument("--csv", type=Path, help="one query, using the study/track.csv schema")
    example.add_argument("--width", type=int, default=256)
    example.add_argument("--height", type=int, default=256)
    panel = subs.add_parser("tasks", help="compare the nine full-sample first attempts")
    panel.add_argument("--csv", action="store_true", help="print original CSV fields without rounding")
    paired = subs.add_parser("compare", help="compare completed and first-attempt gaps on the same inputs")
    output = paired.add_mutually_exclusive_group()
    output.add_argument("--csv", action="store_true", help="print both sets of scores and tests at source precision")
    output.add_argument("--svg", choices=("light", "dark"), help="print the delivery and gap chart")
    subs.add_parser("programs", help="summarize validation and program evidence from the analysis")
    if (ANALYSIS / "profiles.py").is_file():
        profile = subs.add_parser("profiles", help="compare first-attempt leads and ties by task")
        mode = profile.add_mutually_exclusive_group()
        mode.add_argument("--bounds", action="store_true", help="bound shorter and more accurate answers")
        mode.add_argument("--svg", action="store_true", help="write the verified radar SVG to stdout")
        subs.add_parser("examples", help="inspect one verified first submission per task")
    subs.add_parser("tables", help="print the reproduced paper summary")
    reader = subs.add_parser("trace", help="read one session from the public trace files")
    reader.add_argument("file", type=Path)
    reader.add_argument("--limit", type=int, default=1200, help="characters printed per item")
    subs.add_parser("check", help="check the report, overview figures and analysis tests")
    figure = subs.add_parser("figure", help="write the overview SVG to stdout")
    figure.add_argument("theme", choices=("light", "dark"))
    args = parser.parse_args()
    if args.mix is not None and (args.action or not 0 <= args.mix <= 1):
        parser.error("use --mix alone with an RGB-Stacking weight from 0 to 1")
    try:
        metrics, reproduce, names = load_analysis()
        has_profiles = PROFILE_FILES <= names
        if args.action == "score":
            score(args, metrics)
            return
        if args.action == "trace":
            trace(args.file, args.limit)
            return
        report = reproduce.report()
        reproduce.check(report == (ANALYSIS / "RESULTS.md").read_text(encoding="utf-8"),
                        "reference report changed")
        if args.action in ("profiles", "examples"):
            reproduce.check(has_profiles, "profiles are absent from the pinned manifest")
            if args.action == "examples":
                examples(reproduce)
            else:
                flags = ["--bounds"] if args.bounds else ["--svg"] if args.svg else []
                subprocess.run([sys.executable, "-B", ANALYSIS / "profiles.py", *flags], check=True)
            return
        if args.action == "tasks":
            tasks(reproduce, args.csv)
            return
        if args.action == "compare":
            panel, stages = paired_rows(reproduce)
            show_comparison(panel, stages, args)
            return
        if args.action == "programs":
            subprocess.run([sys.executable, "-B", ANALYSIS / "comparison.py", "--programs"],
                           cwd=ANALYSIS, check=True)
            return
        rows = list(tracking(reproduce))
        if args.action == "tables":
            print(report, end="")
        elif args.action == "figure":
            print(render(rows, args.theme), end="")
        elif args.action == "check":
            panel, _ = paired_rows(reproduce)
            for theme in ("light", "dark"):
                svg = HERE / f"tracking-{theme}.svg"
                reproduce.check(svg.read_bytes() == render(rows, theme).encode(), svg.name)
                gaps = HERE / f"gaps-{theme}.svg"
                reproduce.check(gaps.read_bytes() == gap_chart(panel, theme).encode(), gaps.name)
            subprocess.run([sys.executable, "-B", "-m", "unittest", "-q", "test_analysis"],
                           cwd=ANALYSIS, check=True)
            if has_profiles:
                print("Verified the nine-axis chart and paired comparisons.")
            print("Verified analysis files, numerical report, task gaps and tracking intervals.")
        else:
            compare(rows, args.mix, metrics)
    except (ValueError, OSError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
