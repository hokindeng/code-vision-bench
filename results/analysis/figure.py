"""Draw task differences in their own units and the first-attempt tracking intervals."""

from html import escape


def gap_chart(rows, theme):
    """Keep heterogeneous metrics in columns. Only the submission counts share a scale."""
    bg, ink, muted, rule, agent, expert, accent, shade = {
        "light": ("#faf9f5", "#1b2221", "#4e595a", "#d2d7d2", "#006c64", "#225aa0", "#ad3b1e", "#edf2ef"),
        "dark": ("#191d20", "#f8f8f2", "#bdc8c8", "#444d51", "#62d7ba", "#93bfff", "#ffa98b", "#222b2e"),
    }[theme]
    labels = {"success_AUC": "AUC", "ATE_RMSE": "ATE", "normalized_MAE": "nMAE", "moment_mAP": "mAP"}
    total = sum(int(r["n"]) for r in rows)
    missed = sum(int(r["first_agent_failed"]) for r in rows)
    absent = sum(int(r["first_specialist_failed"]) for r in rows)
    both = total - missed - absent
    if not total > both > 0 or min(missed, absent) < 0:
        raise ValueError("invalid first-attempt counts")

    def text(x, y, value, size=17, fill=ink, weight=500, align="start"):
        return (
            f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{align}">{escape(str(value))}</text>'
        )

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 472" role="img" aria-labelledby="t d">',
        '<title id="t">Delivery on first attempts and accuracy on the same inputs</title>',
        f'<desc id="d">Both systems submitted on {both} of {total} inputs. Completed gaps are exploratory. '
        "Positive gaps favor the agent. Metric units differ by row.</desc>",
        f'<rect width="550" height="472" rx="12" fill="{bg}"/>',
        '<g font-family="Helvetica,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
        text(18, 31, f"{both} of {total} pairs delivered on the first attempt", 21, ink, 700),
    ]
    x = 18
    for count, fill in ((both, agent), (missed, accent), (absent, expert)):
        width = 514 * count / total
        svg.append(f'<rect x="{x:.2f}" y="44" width="{width:.2f}" height="12" fill="{fill}"/>')
        x += width
    for x, label, color in [
        (18, f"{both} both valid", agent),
        (162, f"{missed} agent missing", accent),
        (346, f"{absent} specialist missing", expert),
    ]:
        svg.append(f'<rect x="{x}" y="73" width="9" height="9" fill="{color}"/>')
        svg.append(text(x + 15, 83, label, 16, color, 600))
    for x, label, align in [
        (18, "Task", "start"),
        (203, "n", "end"),
        (230, "Metric", "start"),
        (421, "Completed", "end"),
        (532, "First", "end"),
    ]:
        svg.append(text(x, 120, label, 17, ink, 700, align))
    svg.extend(
        [
            text(421, 139, "exploratory", 15, muted, 500, "end"),
            text(532, 139, "with failures", 15, muted, 500, "end"),
            f'<path d="M18 149H532" stroke="{rule}"/>',
        ]
    )
    for i, row in enumerate(rows):
        y = 172 + i * 31
        if i % 2:
            svg.append(f'<rect x="10" y="{y - 22}" width="530" height="31" rx="4" fill="{shade}"/>')
        metric = labels.get(row["metric"], row["metric"]) + (" ↑" if row["direction"] == "up" else " ↓")
        svg.extend(
            [text(18, y, row["task"]), text(203, y, row["n"], 17, muted, 500, "end"), text(230, y, metric, 17, muted)]
        )
        for x, panel in ((421, "completed"), (532, "first")):
            gap = float(row[f"{panel}_gap"])
            color = agent if gap > 0 else expert if gap < 0 else ink
            svg.append(text(x, y, f"{gap:+.4f}".replace("-", "−"), 18, color, 700, "end"))
    svg.extend(
        [
            f'<path d="M18 434H532" stroke="{rule}"/>',
            text(18, 458, "Positive gaps favor the agent. Units differ across tasks.", 17, muted),
        ]
    )
    return "\n".join(svg + ["</g>", "</svg>", ""])


def render(rows, theme):
    background, ink, muted, line, accent, contrast = {
        "light": ("#faf9f5", "#1d201d", "#515852", "#d8d9cf", "#bb3a20", "#006d68"),
        "dark": ("#191d20", "#f6f5ed", "#b9c1bc", "#373f41", "#ff8972", "#67d3c6"),
    }[theme]

    def x(points):
        return 286 + 10 * points

    def label(px, py, value, size=18, fill=ink, weight=500, anchor="start"):
        return (
            f'<text x="{px}" y="{py}" fill="{fill}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 534 206" role="img" aria-labelledby="t d">',
        '<title id="t">Point tracking · agent minus CoTracker3</title>',
        '<desc id="d">Mean differences in Average Jaccard points. Lines show marginal '
        "95% intervals. Positive differences favor the agent.</desc>",
        f'<rect width="534" height="206" rx="12" fill="{background}"/>',
        '<g font-family="Helvetica,Arial,sans-serif">',
        label(17, 31, "Agent − CoTracker3", 20, ink, 700),
        label(517, 31, "AJ points  ·  95% intervals", 17, muted, 500, "end"),
        f'<path d="M17 46H517 M17 126H517" stroke="{line}"/>',
    ]
    for tick in range(-10, 16, 5):
        color = muted if tick == 0 else line
        svg.append(f'<path d="M{x(tick)} 51V166" stroke="{color}" stroke-width="1.2"/>')
        svg.append(label(x(tick), 190, str(tick).replace("-", "−"), 16, muted, 500, "middle"))

    for (name, n, gap, lo, hi), y, color in zip(rows, (68, 106, 148), (accent, contrast, ink), strict=True):
        if not -10 <= lo <= gap <= hi <= 15:
            raise ValueError("adjust the interval axis")
        svg.extend(
            [
                label(17, y + 6, f"{name} ({n})", 18, ink, 700 if name == "All" else 500),
                f'<path d="M{x(lo):.2f} {y}H{x(hi):.2f}" stroke="{color}" stroke-width="3"/>',
                f'<path d="M{x(lo):.2f} {y - 5}v10 M{x(hi):.2f} {y - 5}v10" stroke="{color}" stroke-width="2"/>',
                f'<circle cx="{x(gap):.2f}" cy="{y}" r="7" stroke="{background}" stroke-width="2" fill="{color}"/>',
                label(517, y + 7, f"{gap:+.2f}".replace("-", "−"), 21, color, 700, "end"),
            ]
        )
    return "\n".join(svg + ["</g>", "</svg>", ""])
