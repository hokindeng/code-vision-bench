#!/usr/bin/env python3
"""Print the nine-task table of one or more Harbor jobs. Python 3.9 or newer, standard library only.

    python report.py jobs/first [jobs/second ...] [--json table.json]

This is the only aggregate that matches the paper. Harbor's own mean does not: HOTA adds up detection and
association counts over all videos, and EPE divides the summed error by the number of valid pixels. The other
seven metrics are plain means over the inputs of a task. An input without a valid submission counts with the
paper's fixed substitute score, also after an error of the agent or its model. There is no overall number.

If an input was run more than once, its first attempt counts. Jobs with several agents give one table for each.
The two columns of the paper appear only where every input of the task was scored. They are its first attempts, because one
run of your agent is a first attempt too. The main table of the paper has later answers in place of 21 missing ones.
"""
import argparse
import json
import math
import pathlib
import sys

TASKS = {  # folder name: (metric, higher is better, inputs, agent in the paper, specialist in the paper)
    "segmentation": ("J&F", True, 30, 0.7654, 0.7311),
    "single-object-tracking": ("success_AUC", True, 31, 0.7142, 0.7328),
    "multi-object-tracking": ("HOTA", True, 13, 0.3692, 0.5158),
    "point-tracking": ("AJ", True, 75, 0.7490, 0.7066),
    "optical-flow": ("EPE", False, 12, 5.3032, 1.6900),
    "depth": ("AbsRel", False, 9, 0.1270, 0.2065),
    "camera-trajectory": ("ATE_RMSE", False, 11, 0.1157, 0.1259),
    "repetition-counting": ("normalized_MAE", False, 24, 2.6425, 0.8262),
    "moment-retrieval": ("moment_mAP", True, 98, 0.5787, 0.4343),
}


def aggregate(task, scores):
    """The paper's value for one task. scores: [{"value": ..., "statistics": {...}}, ...], one per input."""
    statistics = [s["statistics"] for s in scores]
    if task == "optical-flow":
        return sum(s["error_sum"] for s in statistics) / sum(s["pixels"] for s in statistics)
    if task == "multi-object-tracking":
        videos, total = [s["hota"] for s in statistics], 0.0
        for i in range(19):  # localisation thresholds 0.05 to 0.95
            tp, fn, fp = (sum(v[k][i] for v in videos) for k in ("HOTA_TP", "HOTA_FN", "HOTA_FP"))
            association = sum(v["AssA"][i] * v["HOTA_TP"][i] for v in videos) / max(1, tp)
            total += math.sqrt(tp / max(1, tp + fn + fp) * association)
        return total / 19
    return sum(s["value"] for s in scores) / len(scores)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def system_of(result):
    info = result.get("agent_info") or {}
    model = (info.get("model_info") or {}).get("name")
    return (info.get("name") or "unknown agent") + (f", {model}" if model else "")


def read_jobs(folders):
    """({system: {input name: score}}, {system: {input name: why there is no score}}, notes)"""
    trials, notes = [], []
    for folder in folders:
        found = [p.parent for p in sorted(folder.glob("*/result.json"))]
        if not found:
            sys.exit(f"{folder} holds no Harbor trials. Give the folder of one job, for example jobs/first.")
        trials += [(t, read_json(t / "result.json") or {}, read_json(t / "verifier/score.json")) for t in found]
    scored, lost = {}, {}
    for trial, result, score in sorted(trials, key=lambda t: t[1].get("started_at") or ""):
        system = system_of(result)
        scores, failures = scored.setdefault(system, {}), lost.setdefault(system, {})
        if score is None or score.get("schema") != "code-vision.score.v1":
            name = result.get("task_name", trial.name).split("/")[-1]
            failures.setdefault(name, (result.get("exception_info") or {}).get("exception_type") or "no score.json")
        elif score["name"] in scores:
            notes.append(f"{score['name']} was run more than once. The first attempt counts; {trial.name} is not used.")
        else:
            scores[score["name"]] = score
    for system, failures in lost.items():
        for name in set(failures) & set(scored[system]):
            del failures[name]
    return scored, lost, notes


def table(scores):
    rows = []
    for task, (metric, up, total, agent, specialist) in TASKS.items():
        group = [s for s in scores.values() if s["task"] == task]
        if not group:
            continue
        complete = len(group) == total
        rows.append({"task": task, "metric": metric, "higher_is_better": up, "scored": len(group), "total": total,
                     "delivered": sum(s["valid"] for s in group), "score": aggregate(task, group),
                     "paper_agent": agent if complete else None, "paper_specialist": specialist if complete else None})
    return rows


def show(rows):
    head = ("Task", "Metric", "Scored", "Delivered", "Score", "Paper, first attempt: agent", "specialist")
    number = lambda x: "" if x is None else f"{x:.4f}"  # noqa: E731
    lines = [head] + [(r["task"], f"{r['metric']} {'↑' if r['higher_is_better'] else '↓'}", f"{r['scored']}/{r['total']}",
                       str(r["delivered"]), number(r["score"]), number(r["paper_agent"]), number(r["paper_specialist"])) for r in rows]
    if not any(r["paper_agent"] is not None for r in rows):
        lines = [line[:5] for line in lines]
    widths = [max(map(len, column)) for column in zip(*lines)]
    for line in lines:
        print("  ".join(cell.ljust(w) if i < 2 else cell.rjust(w) for i, (cell, w) in enumerate(zip(line, widths))).rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", nargs="+", type=pathlib.Path, metavar="JOB_DIR")
    parser.add_argument("--json", type=pathlib.Path, metavar="FILE", help="also write the table as JSON")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    scored, lost, notes = read_jobs(args.jobs)
    out = []
    for system, scores in scored.items():
        rows = table(scores)
        out.append({"system": system, "rows": rows, "without_score": lost[system]})
        print(f"\n{system}")
        if rows:
            show(rows)
        if any(r["scored"] != r["total"] for r in rows):
            print("Not every input was scored, so this is not a result to compare with the paper.")
        if lost[system]:
            print(f"{len(lost[system])} inputs without a score. They are not in the table. Run them again:")
            for name, reason in sorted(lost[system].items()):
                print(f"  {name}: {reason}")
    for note in notes:
        print(note)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.exit(0 if any(scored.values()) else 2)


if __name__ == "__main__":
    main()
