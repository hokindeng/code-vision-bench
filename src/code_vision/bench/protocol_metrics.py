"""Frozen numeric evaluation, isolated from agents and model request budgets.

Published kernels are loaded from verified reference packs. LaSOT and count
ports are separately checked against their authors' executable source. Full
video depth/trajectory settings are named research protocols, not leaderboards.
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from .common import Invalid, digest, file_hash, finite, inside, integer, load_json
from .protocol_settings import validate_settings
from .references import extracted_functions, load_module, qv_functions, trackeval_modules
from .tasks import validate_prediction


def lasot_metrics(predicted, target, absent):
    """Port of the pinned author MATLAB evaluator, including its denominator.

    Inputs are official one-origin xywh. Absent frames contribute zero to the
    numerator but remain in the original sequence-length denominator. The first
    box is initialization, and invalid later boxes reuse the preceding result.
    """
    predicted, target = np.asarray(predicted, dtype=float).copy(), np.asarray(target, dtype=float)
    absent = np.asarray(absent, dtype=bool)
    if predicted.shape != target.shape or target.ndim != 2 or target.shape[1] != 4 or absent.shape != (len(target),):
        raise Invalid("LaSOT complete sequence shapes differ")
    if not len(target) or not np.isfinite(target).all():
        raise Invalid("Invalid LaSOT annotations")
    for i in range(1, len(predicted)):
        if not np.isfinite(predicted[i]).all() or np.any(predicted[i, 2:] <= 0):
            predicted[i] = predicted[i - 1]
    predicted[0] = target[0]
    p, g = predicted[~absent], target[~absent]
    valid = (g > 0).all(axis=1)
    left, right = np.maximum(p[:, :2], g[:, :2]), np.minimum(p[:, :2] + p[:, 2:] - 1, g[:, :2] + g[:, 2:] - 1)
    intersection = np.prod(np.maximum(0, right - left + 1), axis=1)
    union = p[:, 2:].prod(axis=1) + g[:, 2:].prod(axis=1) - intersection
    iou = np.full(len(g), -1.0)
    np.divide(intersection, union, out=iou, where=valid & (union > 0))
    p_center, g_center = p[:, :2] + (p[:, 2:] - 1) / 2, g[:, :2] + (g[:, 2:] - 1) / 2
    error = np.full(len(g), -1.0)
    error[valid] = np.linalg.norm(p_center[valid] / g[valid, 2:] - g_center[valid] / g[valid, 2:], axis=1)
    denominator = len(target) + np.finfo(float).eps
    success = np.sum(iou[:, None] > np.arange(21)[None, :] * 0.05, axis=0) / denominator
    precision = np.sum(error[:, None] <= np.arange(51)[None, :] / 100, axis=0) / denominator
    return {"success_AUC": float(success.mean()), "normalized_precision_020": float(precision[20]),
            "success_curve": success.tolist(), "normalized_precision_curve": precision.tolist(),
            "total_frames": len(target), "absent_frames": int(absent.sum())}


def repetition_metrics(prediction, target):
    finite(prediction, "predicted repetition count")
    finite(target, "annotated repetition count")
    if prediction < 0 or target < 0 or int(target) != target:
        raise Invalid("Count annotation must be a nonnegative integer")
    # Matches TransRAC: torch.round ties to even, epsilon 0.1, inclusive OBO.
    rounded = float(np.rint(float(prediction)))  # rint knows no Python integers above 64 bits
    difference = abs(rounded - target)
    return {"normalized_MAE": difference / (target + 0.1), "OBO": float(difference <= 1),
            "rounded_count": rounded}


MANY_TRACKS = 2000


def identity_metrics(evaluator, data):
    """The IDF1 family of TrackEval's Identity.

    Its cost matrix has (people + tracks) squared cells. If every detection is a track of its own, that is more memory
    than a computer has. With many tracks the same assignment is solved on people x tracks only: the smallest number of
    false positives and negatives belongs to the largest number of matched frames, so the three counts are the same.
    """
    if data["num_tracker_ids"] <= MANY_TRACKS or not data["num_gt_dets"]:
        return evaluator.eval_sequence(data)
    from scipy.optimize import linear_sum_assignment
    together = np.zeros((data["num_gt_ids"], data["num_tracker_ids"]))
    for people, tracks, similarity in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"], strict=True):
        a, b = np.nonzero(np.greater_equal(similarity, evaluator.threshold))
        together[people[a], tracks[b]] += 1
    matched = int(together[linear_sum_assignment(together, maximize=True)].sum())
    return evaluator._compute_final_fields({
        "IDTP": matched, "IDFN": data["num_gt_dets"] - matched, "IDFP": data["num_tracker_dets"] - matched})


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


class AnnotationReader:
    def __init__(self, root, record):
        self.root, self.record = Path(root), record
        self.allowed = record["files"]
        self.payload = load_json(self.path(record["metadata"]["payload"]))

    def path(self, name):
        if name not in self.allowed:
            raise Invalid("Annotation reference is outside this sample's frozen allowlist")
        path = inside(self.root, name)
        if file_hash(path) != self.allowed[name]:
            raise Invalid("Frozen annotation bytes changed")
        return path

    def array(self, name, shape=None, kinds="fbu", *, finite_values=True):
        path = self.path(name)
        if path.suffix != ".npy" or path.stat().st_size > 256_000_000:
            raise Invalid("Expected bounded, non-pickled annotation array")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.dtype.kind not in kinds or a.dtype.hasobject or (shape is not None and a.shape != tuple(shape)):
            raise Invalid("Annotation array shape/type differs from its protocol")
        if finite_values and not np.isfinite(a).all():
            raise Invalid("Annotation array contains non-finite values")
        return a


class ProtocolMetrics:
    def __init__(self, references, settings):
        self.references = Path(references)
        self.settings = validate_settings({"schema": "avb.protocol-settings.v1", "protocols": settings})

    def score(self, sample, prediction_root, annotation):
        task = sample["task_id"]
        if annotation.payload.get("schema") != "avb.protocol-annotation.v1" or annotation.payload.get("task_id") != task:
            raise Invalid("Annotation protocol differs")
        if annotation.payload.get("protocol_sha256") != digest(self.settings[task]):
            raise Invalid("Annotations were prepared for different scoring rules")
        prediction = validate_prediction(sample, prediction_root)["prediction"]
        result = getattr(self, "score_" + task)(sample, Path(prediction_root), prediction, annotation)
        value = finite(float(result["value"]), "protocol score")
        return {**_plain(result), "value": value}

    def score_V01(self, sample, root, prediction, gt):
        metrics = load_module(self.references, "davis", "davis2017/metrics.py")
        rows = gt.payload["masks"]
        if len(rows) != len(sample["frames"]) or self.settings["V01"]["frames"] != "all_annotated":
            raise Invalid("Ref-DAVIS requires the complete frozen annotation timeline")
        j, f = [], []
        for frame, out, row in zip(sample["frames"], prediction["masks"], rows, strict=True):
            if row["frame"] != frame["index"]:
                raise Invalid("Segmentation annotation frame order changed")
            shape = (frame["height"], frame["width"])
            target = gt.array(row["mask"], shape, "bu")
            void = gt.array(row["void"], shape, "b")
            if not np.isin(target, [0, 1]).all():
                raise Invalid("Target mask is not binary")
            pred = np.load(inside(root, out["path"]), allow_pickle=False)
            with np.errstate(invalid="ignore", divide="ignore"):
                j.append(float(metrics.db_eval_iou(target, pred, void)))
            f.append(float(metrics.db_eval_boundary(target, pred, void)))
        return {"value": (float(np.mean(j)) + float(np.mean(f))) / 2,
                "auxiliary": {"J": float(np.mean(j)), "F": float(np.mean(f))},
                "statistics": {"frames": len(rows)}}

    def score_V02(self, sample, root, prediction, gt):
        count = len(sample["frames"])
        target = np.array(gt.array(gt.payload["boxes"], (count, 4), "f"), dtype=float)
        pred = np.asarray([row["box"] for row in prediction["boxes"]], dtype=float)
        # Back to the author's one-origin coordinates before valid-box filtering.
        target[:, :2] += 1
        pred[:, :2] += 1
        result = lasot_metrics(pred, target, gt.array(gt.payload["absent"], (count,), "b"))
        return {"value": result["success_AUC"], "auxiliary": {"normalized_precision_020": result["normalized_precision_020"]},
                "statistics": result}

    def score_V03(self, sample, root, prediction, gt):
        HOTA, Identity, Dataset = trackeval_modules(self.references)
        with tempfile.TemporaryDirectory(prefix="avb-trackeval-") as temporary:
            base = Path(temporary)
            seq = "sequence"
            gt_path, pred_path = base / "gt" / seq / "gt" / "gt.txt", base / "trackers" / "prediction" / "data" / (seq + ".txt")
            gt_path.parent.mkdir(parents=True)
            pred_path.parent.mkdir(parents=True)
            gt_path.write_bytes(gt.path(gt.payload["mot_gt"]).read_bytes())
            lines = []
            for row in prediction["detections"]:
                x, y, w, h = row["box"]
                values = [row["frame"] + 1, row["id"], x + 1, y + 1, w, h, row["score"], -1, -1, -1]
                lines.append(",".join(str(v) for v in values))
            pred_path.write_text("\n".join(lines) + ("\n" if lines else ""))
            dataset = Dataset({"GT_FOLDER": str(base / "gt"), "TRACKERS_FOLDER": str(base / "trackers"),
                               "TRACKERS_TO_EVAL": ["prediction"], "BENCHMARK": "DanceTrack", "SPLIT_TO_EVAL": "val",
                               "SEQ_INFO": {seq: len(sample["frames"])}, "SKIP_SPLIT_FOL": True,
                               "DO_PREPROC": self.settings["V03"]["preprocess"], "PRINT_CONFIG": False})
            raw = dataset.get_raw_seq_data("prediction", seq)
            data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
            hota, identity = HOTA().eval_sequence(data), identity_metrics(Identity({"PRINT_CONFIG": False}), data)
        return {"value": float(np.mean(hota["HOTA"])),
                "auxiliary": {"DetA": float(np.mean(hota["DetA"])), "AssA": float(np.mean(hota["AssA"])), "IDF1": float(identity["IDF1"])},
                "statistics": {"hota": _plain(hota), "identity": _plain(identity)}}

    def score_V04(self, sample, root, prediction, gt):
        queries, frames = sample["inputs"]["queries"], sample["frames"]
        count, time = len(queries), len(frames)
        if gt.payload["component"] not in self.settings["V04"]["components"]:
            raise Invalid("Unexpected TAP component")
        if len({(f["width"], f["height"]) for f in frames}) != 1:
            raise Invalid("TAP official raster conversion requires fixed frame geometry")
        target = gt.array(gt.payload["tracks"], (count, time, 2), "f")
        occluded = gt.array(gt.payload["occluded"], (count, time), "b")
        if gt.payload["query_ids"] != [q["id"] for q in queries]:
            raise Invalid("Official TAP query order changed")
        scale = np.asarray([256 / frames[0]["width"], 256 / frames[0]["height"]])
        q = np.asarray([[x["frame"], x["y"] * scale[1], x["x"] * scale[0]] for x in queries])
        for i, query in enumerate(queries):
            visible = np.flatnonzero(~occluded[i])
            if not len(visible) or visible[0] != query["frame"] or not np.allclose(target[i, visible[0]], [query["x"], query["y"]], rtol=0, atol=1e-5):
                raise Invalid("Public TAP first queries differ from their official readout")
        metric = extracted_functions(self.references, "tapvid", "tapnet/tapvid/evaluation_datasets.py", ["compute_tapvid_metrics"])["compute_tapvid_metrics"]
        pred = np.load(inside(root, prediction["tracks"]), allow_pickle=False)
        pred_occluded = np.load(inside(root, prediction["occluded"]), allow_pickle=False)
        values = metric(q[None], occluded[None], (target * scale)[None], pred_occluded[None], (pred * scale)[None], "first")
        values = {k: finite(float(v[0]), "TAP metric; every sample needs evaluable query frames") for k, v in values.items()}
        return {"value": values["average_jaccard"], "auxiliary": values,
                "statistics": {"component": gt.payload["component"], "queries": count, "frames": time}}

    def score_V05(self, sample, root, prediction, gt):
        total, pixels, by_frame = 0.0, 0, []
        rows = gt.payload["flows"]
        if gt.payload["rendering"] not in self.settings["V05"]["renderings"]:
            raise Invalid("Unexpected Sintel rendering")
        if len(rows) != len(sample["frames"]) - 1:
            raise Invalid("Flow ground truth must cover every adjacent pair")
        for frame, out, row in zip(sample["frames"][:-1], prediction["flows"], rows, strict=True):
            if row["frame"] != frame["index"]:
                raise Invalid("Flow annotation frame order changed")
            shape = (frame["height"], frame["width"])
            target = gt.array(row["flow"], shape + (2,), "f")
            valid = gt.array(row["valid"], shape, "b")
            pred = np.load(inside(root, out["path"]), allow_pickle=False)
            errors = np.linalg.norm(pred.astype(np.float64) - target, axis=-1)[valid]
            total += float(errors.sum())
            pixels += len(errors)
            by_frame.append(len(errors))
        if not pixels:
            raise Invalid("No evaluable flow pixels; fix the dataset before running")
        return {"value": total / pixels, "auxiliary": {},
                "statistics": {"error_sum": total, "pixels": pixels, "valid_pixels_per_pair": by_frame,
                               "rendering": gt.payload["rendering"]}}

    def score_V06(self, sample, root, prediction, gt):
        import torch
        metrics = load_module(self.references, "depth", "benchmark/eval/metric.py")
        policy = self.settings["V06"]
        rows = gt.payload["depths"]
        if len(rows) != len(sample["frames"]) or policy["alignment"] != "none":
            raise Invalid("Metric depth requires all frames and no GT scale/shift fit")
        values = {"AbsRel": [], "RMSE": [], "delta1": []}
        counts = []
        for frame, out, row in zip(sample["frames"], prediction["depths"], rows, strict=True):
            if row["frame"] != frame["index"]:
                raise Invalid("Depth annotation frame order changed")
            shape = (frame["height"], frame["width"])
            target = gt.array(row["depth"], shape, "f")
            valid = gt.array(row["valid"], shape, "b") & (target > policy["min_depth_m"]) & (target < policy["max_depth_m"])
            counts.append(int(valid.sum()))
            if not counts[-1]:
                continue  # Annotation availability is fixed, independent of prediction.
            pred = np.load(inside(root, out["path"]), allow_pickle=False)
            a, b = torch.from_numpy(np.array(pred, dtype=np.float64)), torch.from_numpy(np.array(target, dtype=np.float64))
            mask = torch.from_numpy(np.array(valid))
            for name, function in (("AbsRel", metrics.abs_relative_difference), ("RMSE", metrics.rmse_linear), ("delta1", metrics.delta1_acc)):
                values[name].append(float(function(a, b, mask).item()))
        if not values["AbsRel"]:
            raise Invalid("No valid metric-depth annotations")
        means = {k: float(np.mean(v)) for k, v in values.items()}
        return {"value": means["AbsRel"], "auxiliary": means,
                "statistics": {"valid_pixels_per_frame": counts, "scored_frames": len(values["AbsRel"]), "all_frames": len(rows)}}

    def score_V07(self, sample, root, prediction, gt):
        count = len(sample["frames"])
        target = gt.array(gt.payload["poses"], (count, 4, 4), "f")
        valid = gt.array(gt.payload["valid"], (count,), "b")
        if valid.sum() < 3:
            raise Invalid("Too few associated GT poses")
        rotations = target[valid, :3, :3]
        if (not np.allclose(target[valid, 3], [0, 0, 0, 1], rtol=0, atol=1e-6)
                or not np.allclose(np.swapaxes(rotations, 1, 2) @ rotations, np.eye(3), rtol=0, atol=1e-3)
                or not np.allclose(np.linalg.det(rotations), 1, rtol=0, atol=1e-3)):
            raise Invalid("Annotated poses must be camera-to-world SE(3)")
        pred = np.asarray([row["matrix"] for row in prediction["poses"]], dtype=float)
        function = extracted_functions(self.references, "trajectory", "evo/core/geometry.py", ["umeyama_alignment"],
                                       {"GeometryException": ValueError})["umeyama_alignment"]
        x, y = pred[valid, :3, 3].T, target[valid, :3, 3].T
        degenerate = False
        try:
            rotation, translation, scale = function(x, y, with_scale=True)
        except ValueError:
            if self.settings["V07"]["degenerate_alignment"] != "centered_scale_one":
                raise Invalid("Degenerate trajectory has no frozen scoring rule")
            degenerate = True
            rotation, scale = np.eye(3), 1.0
            translation = y.mean(axis=1) - x.mean(axis=1)
        aligned = pred.copy()
        aligned[:, :3, 3] = (scale * rotation @ pred[:, :3, 3].T + translation[:, None]).T
        aligned[:, :3, :3] = rotation @ pred[:, :3, :3]
        error = aligned[valid, :3, 3] - target[valid, :3, 3]
        ate = float(np.sqrt(np.mean(np.sum(error ** 2, axis=1))))
        translations, angles = [], []
        for i in range(count - 1):
            if not valid[i:i + 2].all():
                continue
            reference_delta = np.linalg.inv(target[i]) @ target[i + 1]
            predicted_delta = np.linalg.inv(aligned[i]) @ aligned[i + 1]
            relative = np.linalg.inv(reference_delta) @ predicted_delta
            translations.append(float(np.linalg.norm(relative[:3, 3])))
            angles.append(float(np.arccos(np.clip((np.trace(relative[:3, :3]) - 1) / 2, -1, 1))))
        if not translations:
            raise Invalid("No adjacent associated poses for frozen RPE")
        return {"value": ate, "auxiliary": {"RPE_translation_RMSE": float(np.sqrt(np.mean(np.square(translations)))),
                                             "RPE_rotation_RMSE_rad": float(np.sqrt(np.mean(np.square(angles))))},
                "statistics": {"all_frames": count, "associated_frames": int(valid.sum()),
                               "adjacent_pairs": len(translations), "degenerate_alignment": degenerate}}

    def score_V08(self, sample, root, prediction, gt):
        metrics = repetition_metrics(prediction["count"], gt.payload["count"])
        return {"value": metrics["normalized_MAE"], "auxiliary": {"OBO": metrics["OBO"]}, "statistics": {"rounded_prediction": metrics["rounded_count"]}}

    def score_V09(self, sample, root, prediction, gt):
        windows = gt.payload["relevant_windows"]
        if not windows or any(not 0 <= w[0] < w[1] <= sample["inputs"]["duration_s"] for w in windows):
            raise Invalid("QVHighlights needs valid annotated windows")
        selected = sorted(prediction["moments"], key=lambda r: -r["score"])[:10]
        reference = [{"video-id": "query", "t-start": w[0], "t-end": w[1]} for w in windows]
        predicted = [{"video-id": "query", "t-start": w["start_s"], "t-end": w["end_s"], "score": w["score"]} for w in selected]
        functions = qv_functions(self.references)
        thresholds = np.round(np.linspace(0.5, 0.95, 10), 2)
        ap = functions["compute_average_precision_detection"](reference, predicted, tiou_thresholds=thresholds)
        best = float(functions["compute_temporal_iou_batch_cross"](np.asarray([[selected[0]["start_s"], selected[0]["end_s"]]]), np.asarray(windows))[0].max()) if selected else 0.0
        return {"value": float(ap.mean()), "auxiliary": {"R1_050": float(best >= 0.5), "R1_070": float(best >= 0.7)},
                "statistics": {"ap_by_threshold": ap.tolist(), "predictions_used": len(selected), "qid": gt.payload["qid"]}}

    def aggregate(self, task, records, weights=None):
        if weights is None:
            weights = [1] * len(records)
        if len(weights) != len(records):
            raise Invalid("Aggregation weights differ from samples")
        for w in weights:
            integer(w, "source multiplicity")
        if not sum(weights):
            raise Invalid("Empty aggregation group")
        if task == "V03":
            HOTA, Identity, _ = trackeval_modules(self.references)
            hota_records, identity_records = {}, {}
            for i, (r, weight) in enumerate(zip(records, weights, strict=True)):
                for repetition in range(weight):
                    key = str(i) + "-" + str(repetition)
                    hota_records[key] = {k: np.asarray(v) if isinstance(v, list) else v for k, v in r["statistics"]["hota"].items()}
                    identity_records[key] = r["statistics"]["identity"]
            h = HOTA().combine_sequences(hota_records)
            identity = Identity({"PRINT_CONFIG": False}).combine_sequences(identity_records)
            return {"value": float(np.mean(h["HOTA"])), "auxiliary": {"DetA": float(np.mean(h["DetA"])),
                    "AssA": float(np.mean(h["AssA"])), "IDF1": float(identity["IDF1"])}}
        if task == "V05":
            total = sum(r["statistics"]["error_sum"] * w for r, w in zip(records, weights, strict=True))
            pixels = sum(r["statistics"]["pixels"] * w for r, w in zip(records, weights, strict=True))
            return {"value": total / pixels, "auxiliary": {"pixels": pixels}}
        value = float(np.average([r["value"] for r in records], weights=weights))
        shared = set.intersection(*(set(r["auxiliary"]) for r in records))
        auxiliary = {key: float(np.average([r["auxiliary"][key] for r in records], weights=weights)) for key in sorted(shared)}
        return {"value": value, "auxiliary": auxiliary}
