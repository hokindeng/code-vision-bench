"""Explicit, versioned scoring choices; templates never authorize a campaign."""
from __future__ import annotations

import copy

from .common import Invalid, finite


PROTOCOLS = {
    "V01": {"name": "avb-ref-davis-language-full-v1", "frames": "all_annotated",
            "aggregation": "video_mean", "target_selection": "one_predeclared_expression"},
    "V02": {"name": "avb-lasot-author-v1", "coordinates": "zero_origin_xywh",
            "absent_denominator": "full_sequence", "aggregation": "sequence_mean"},
    "V03": {"name": "avb-dancetrack-trackeval-v1", "preprocess": True,
            "aggregation": "trackeval_combine_sequences"},
    "V04": {"name": "avb-tapvid-first-v1", "query_mode": "first", "threshold_raster": 256,
            "aggregation": "video_mean", "components": ["davis", "rgb_stacking"]},
    "V05": {"name": "avb-sintel-complete-v1", "mask": "not_invalid",
            "aggregation": "valid_pixel_pool", "renderings": ["clean", "final"]},
    "V06": {"name": "avb-bonn-full-metric-v1", "alignment": "none", "crop": "none",
            "min_depth_m": 0.001, "max_depth_m": 10.0, "aggregation": "frame_then_sequence_mean"},
    "V07": {"name": "avb-tum-rgb-full-sim3-v1", "alignment": "sim3",
            "degenerate_alignment": "centered_scale_one", "rpe": "adjacent_associated_frames",
            "aggregation": "sequence_mean"},
    "V08": {"name": "avb-repcount-transrac-v1", "rounding": "ties_to_even", "epsilon": 0.1,
            "obo": "absolute_error_le_one", "aggregation": "video_mean"},
    "V09": {"name": "avb-qv-moment-full-denominator-v1", "top_k": 10,
            "iou_thresholds": [round(0.5 + i * 0.05, 2) for i in range(10)],
            "empty_prediction": "zero_in_full_query_denominator", "aggregation": "query_mean"},
}


def settings_template(tasks):
    if not tasks or len(set(tasks)) != len(tasks) or any(t not in PROTOCOLS for t in tasks):
        raise Invalid("Unique supported protocol identifiers required")
    return {"schema": "avb.protocol-settings.v1", "protocols": {t: copy.deepcopy(PROTOCOLS[t]) for t in sorted(tasks)}}


def validate_settings(document):
    if not isinstance(document, dict) or set(document) != {"schema", "protocols"} or document["schema"] != "avb.protocol-settings.v1":
        raise Invalid("Explicit protocol settings document required")
    settings = document["protocols"]
    if not isinstance(settings, dict) or not settings:
        raise Invalid("Nonempty protocol settings required")
    for task, policy in settings.items():
        if task not in PROTOCOLS or not isinstance(policy, dict) or set(policy) != set(PROTOCOLS[task]):
            raise Invalid("Unknown protocol setting fields")
        expected = copy.deepcopy(PROTOCOLS[task])
        if task == "V04":
            # Main aggregate is a video mean; components are also reported. A
            # component-macro alternative needs stratified inference and a new
            # protocol version, not a mean over whichever components survive.
            if policy["components"] not in (["davis"], ["rgb_stacking"], ["davis", "rgb_stacking"]):
                raise Invalid("Explicit supported TAP components required")
            expected["components"] = policy["components"]
        if task == "V05":
            if policy["renderings"] not in (["clean"], ["final"], ["clean", "final"]):
                raise Invalid("Explicit Sintel renderings required")
            expected["renderings"] = policy["renderings"]
        if task == "V06":
            low = finite(policy["min_depth_m"], "minimum depth")
            high = finite(policy["max_depth_m"], "maximum depth")
            if not 0 < low < high <= 1000:
                raise Invalid("Invalid frozen metric depth range")
            expected.update(min_depth_m=low, max_depth_m=high)
        if policy != expected:
            raise Invalid("Unsupported protocol change; use a reviewed, versioned adapter")
    return copy.deepcopy(settings)
