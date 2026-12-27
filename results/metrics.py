"""Independent, dependency-free definitions used in the paper."""
from math import fsum, hypot, isfinite

TOLERANCES = (1, 2, 4, 8, 16)


def holm(values, slots=9):
    """Adjust a family, reserving p=1 slots for unavailable tests."""
    if slots < len(values) or slots < 1:
        raise ValueError("family exceeds the number of slots")
    active = []
    results = {key: None for key in values}
    for key, p in values.items():
        if p is None:
            continue
        if not isfinite(p) or not 0 <= p <= 1:
            raise ValueError("expected p in [0, 1]")
        active.append((key, p))
    adjusted = 0.0
    for i, (key, p) in enumerate(sorted(active, key=lambda pair: pair[1])):
        adjusted = max(adjusted, min(1.0, (slots - i) * p))
        results[key] = adjusted
    return results


def supported(gap, low, adjusted, specialist_failed):
    """The prespecified directional decision, only for specialist comparisons."""
    return (low is not None and adjusted is not None and gap > 0 and
            low > 0 and adjusted <= 0.05 and specialist_failed == 0)


def mix(weight, rgb, davis):
    if not 0 <= weight <= 1:
        raise ValueError("RGB-Stacking weight must lie in [0, 1]")
    return weight * rgb + (1 - weight) * davis


def signed_gap(left, right, direction):
    if direction not in ("up", "down"):
        raise ValueError("invalid score direction")
    return (left - right) * (1 if direction == "up" else -1)


def contributions(mean_gap, valid_gap, n, both):
    """Both terms keep n as their denominator. Only for mean-over-input scores."""
    if not 0 < both <= n:
        raise ValueError("invalid paired counts")
    joint = valid_gap * both / n
    return joint, mean_gap - joint


def point_jaccard(rows, width, height):
    """Compute five Jaccard components and AJ on one video.

    Supply (frame, query_frame, ref_x, ref_y, ref_visible, pred_x, pred_y,
    pred_visible) rows for all query/frame combinations, in video pixels.
    Coordinates for invisible points are ignored. The query frame is excluded.
    """
    if not (isfinite(width) and isfinite(height) and width > 0 and height > 0):
        raise ValueError("invalid video shape")
    hits = dict.fromkeys(TOLERANCES, 0)
    visible = 0
    for frame, query, x, y, v, a, b, w in rows:
        if frame <= query:
            continue
        if v not in (True, False) or w not in (True, False):
            raise ValueError("invalid visibility flag")
        visible += int(v) + int(w)
        if v and w:
            if not all(map(isfinite, (x, y, a, b))):
                raise ValueError("non-finite visible coordinate")
            distance = hypot((x - a) * 256 / width, (y - b) * 256 / height)
            for t in TOLERANCES:
                hits[t] += int(distance < t)
    if not visible:
        raise ValueError("Jaccard is undefined without any visible instances")
    scores = {t: h / (visible - h) for t, h in hits.items()}
    return scores, fsum(scores.values()) / len(scores)


def normalized_count_error(prediction, reference):
    if (not isfinite(prediction) or not isfinite(reference) or
            prediction < 0 or reference < 0):
        raise ValueError("expected finite nonnegative counts")
    return abs(round(prediction) - reference) / (reference + 0.1)


def moment_ap(ranked, references):
    """Per-query AP for (start, end, confidence) triples, in seconds."""
    if not references:
        raise ValueError("at least one reference is required")
    for a, b, *rest in list(ranked) + list(references):
        if not all(map(isfinite, [a, b, *rest])) or not 0 <= a < b:
            raise ValueError("invalid interval")
    top = sorted(ranked, key=lambda x: -x[2])[:10]
    ap = []
    for threshold in range(50, 96, 5):
        available = list(references)
        precision = []
        for rank, (a, b, _) in enumerate(top, start=1):
            if not available:
                break
            ious = [max(0, min(b, y) - max(a, x)) / (max(b, y) - min(a, x))
                    for x, y in available]
            best = max(ious)
            if best >= threshold / 100:
                available.pop(ious.index(best))
                precision.append((len(references) - len(available)) / rank)
        ap.append(fsum(max(precision[i:]) for i in range(len(precision))) / len(references))
    return ap, fsum(ap) / len(ap)
