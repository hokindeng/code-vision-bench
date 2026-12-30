"""Official numeric kernels on synthetic inputs; never real benchmark scores."""

from __future__ import annotations

import ast
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

from code_vision.bench.campaign import open_campaign, prepare, seal
from code_vision.bench.common import Invalid, file_hash, load_json, tree_manifest, write_json
from code_vision.bench.data_io import Source, associate_times
from code_vision.bench.evaluation import evaluate, fixed_fallback, report
from code_vision.bench.fixtures import demo_config
from code_vision.bench.manifest import Sample
from code_vision.bench.protocol_data import prepare_dataset
from code_vision.bench.protocol_metrics import AnnotationReader, ProtocolMetrics, lasot_metrics, repetition_metrics
from code_vision.bench.protocol_scorer import build_scorer
from code_vision.bench.protocol_settings import validate_settings
from code_vision.bench.references import extracted_functions, load_module, verify_references
from code_vision.bench.tasks import TASKS
from protocol_fixtures import perfect_prediction, prepared_fixtures, raw_fixtures


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="avb-protocol-test-")
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()


class DataPreparation(TemporaryCase):
    def test_nine_raw_layouts_preserve_full_inputs_and_private_gt(self):
        prepared, _ = prepared_fixtures(self.root / "dataset", both_components=True)
        paths = load_json(prepared / "samples.json")
        annotations = load_json(prepared / "private/annotations.json")
        self.assertEqual(len(paths), 11)
        self.assertEqual(len(annotations["samples"]), 11)
        tasks = set()
        for path in paths:
            sample = Sample(path)
            tasks.add(sample.manifest["task_id"])
            self.assertEqual(len(sample.manifest["frames"]), 5)
            self.assertEqual(
                set(tree_manifest(sample.root)), {"sample.json", *(f["path"] for f in sample.manifest["frames"])}
            )
            if sample.manifest["task_id"] in {"V02", "V03"}:
                view = sample.stage(self.root / "staged" / sample.manifest["id"], 0)
                self.assertEqual(len(view["frames"]), 1)
                self.assertEqual(len(list((self.root / "staged" / sample.manifest["id"] / "frames").iterdir())), 1)
            public = json.dumps(sample.public_view(0))
            for forbidden in ("mot_gt", "relevant_windows", "raw_depth_units", "private/", "annotation.json"):
                self.assertNotIn(forbidden, public)
        self.assertEqual(tasks, set(TASKS))

    def test_identical_resume_and_raw_inventory_change(self):
        base = self.root / "dataset"
        prepared, settings = prepared_fixtures(base, ["V02"])
        before = tree_manifest(prepared)
        prepare_dataset(base / "dataset-plan.json", base / "source", prepared, settings)
        self.assertEqual(before, tree_manifest(prepared))
        Image.new("RGB", (32, 24)).save(base / "source/V02/rgb/000006.png")
        with self.assertRaisesRegex(Invalid, "inventory"):
            prepare_dataset(base / "dataset-plan.json", base / "source", prepared, settings)
        self.assertEqual(before, tree_manifest(prepared))

    def test_missing_frame_never_produces_a_shortened_seal(self):
        plan, settings = raw_fixtures(self.root / "source", ["V01"])
        (self.root / "source/V01/rgb/000003.png").unlink()
        with self.assertRaises(Invalid):
            prepare_dataset(plan, self.root / "source", self.root / "output", settings)
        self.assertFalse((self.root / "output/dataset-seal.json").exists())

    def test_capacity_stop_does_not_hide_frames_or_commit_partial_dataset(self):
        plan_path, settings = raw_fixtures(self.root / "source", ["V05"])
        plan = load_json(plan_path)
        plan["maximum_output_bytes"] = 2000
        write_json(plan_path, plan)
        with self.assertRaisesRegex(Invalid, "disk limit"):
            prepare_dataset(plan_path, self.root / "source", self.root / "output", settings)
        self.assertFalse((self.root / "output/dataset-seal.json").exists())

    def test_sintel_official_terminal_invalid_mask_preserves_all_forward_pairs(self):
        plan, settings = raw_fixtures(self.root / "source", ["V05"])
        # Official Sintel has T RGB frames and invalid masks, but T-1 flows.
        Image.new("L", (32, 24), 255).save(self.root / "source/V05/invalid/000005.png")
        prepared = self.root / "output"
        prepare_dataset(plan, self.root / "source", prepared, settings)
        sample = Sample(load_json(prepared / "samples.json")[0])
        self.assertEqual(len(sample.manifest["frames"]), 5)
        record = load_json(prepared / "private/annotations.json")["samples"][0]
        reader = AnnotationReader(prepared / "private", record)
        self.assertEqual(reader.payload["invalid_mask_inventory_frames"], 5)
        self.assertEqual([row["frame"] for row in reader.payload["flows"]], [0, 1, 2, 3])
        for row in reader.payload["flows"]:
            self.assertGreater(np.count_nonzero(np.load(reader.path(row["valid"]), allow_pickle=False)), 0)

    def test_sintel_shifted_or_extra_terminal_masks_cannot_be_silently_ignored(self):
        for case in ("shifted", "extra", "nonbinary", "wrong_shape"):
            with self.subTest(case=case):
                source = self.root / case / "source"
                plan, settings = raw_fixtures(source, ["V05"])
                masks = source / "V05/invalid"
                Image.new("L", (32, 24), 0).save(masks / "000005.png")
                if case == "shifted":
                    (masks / "000001.png").rename(masks / "000006.png")
                elif case == "extra":
                    Image.new("L", (32, 24), 0).save(masks / "000006.png")
                elif case == "nonbinary":
                    Image.new("L", (32, 24), 2).save(masks / "000005.png")
                else:
                    Image.new("L", (16, 24), 0).save(masks / "000005.png")
                output = self.root / case / "output"
                with self.assertRaises(Invalid):
                    prepare_dataset(plan, source, output, settings)
                self.assertFalse((output / "dataset-seal.json").exists())

    def test_pickle_symlink_and_path_escape_rejected(self):
        source = Source(self.root)
        np.save(self.root / "object.npy", np.array([{"must_not_load": True}], dtype=object))
        with self.assertRaises(Invalid):
            source.array("object.npy", kinds="f")
        (self.root / "alias.npy").symlink_to(self.root / "object.npy")
        with self.assertRaises(Invalid):
            source.path("alias.npy")
        with self.assertRaises(Invalid):
            source.path("../outside")

    def test_annotation_units_and_no_gt_alignment(self):
        prepared, settings = prepared_fixtures(self.root / "dataset", ["V06"])
        record = load_json(prepared / "private/annotations.json")["samples"][0]
        reader = AnnotationReader(prepared / "private", record)
        values = [np.load(reader.path(r["depth"]), allow_pickle=False)[1, 1] for r in reader.payload["depths"]]
        np.testing.assert_array_equal(values, [1, 2, 3, 4, 5])
        settings["protocols"]["V06"]["alignment"] = "gt_scale_shift"
        with self.assertRaises(Invalid):
            validate_settings(settings)

    def test_wrong_expression_target_stops_before_a_campaign_can_be_prepared(self):
        plan, settings = raw_fixtures(self.root / "source", ["V01"])
        mapping = self.root / "source/V01/expressions.json"
        value = load_json(mapping)
        value["videos"]["fixture"]["expressions"]["0"]["obj_id"] = "2"
        write_json(mapping, value)
        with self.assertRaisesRegex(Invalid, "review the mapping"):
            prepare_dataset(plan, self.root / "source", self.root / "output", settings)
        self.assertFalse((self.root / "output/dataset-seal.json").exists())

    def test_tap_visible_only_at_query_has_no_scorable_future(self):
        plan, settings = raw_fixtures(self.root / "source", ["V04"])
        occluded = np.ones((3, 5), dtype=bool)
        occluded[:, 0] = False
        np.save(self.root / "source/V04/occluded.npy", occluded)
        with self.assertRaisesRegex(Invalid, "No visible evaluation"):
            prepare_dataset(plan, self.root / "source", self.root / "output", settings)

    def test_empty_depth_and_flow_annotations_fail_during_data_preparation(self):
        for task in ("V05", "V06"):
            with self.subTest(task=task):
                base = self.root / task
                plan, settings = raw_fixtures(base / "source", [task])
                directory = base / "source" / task / ("invalid" if task == "V05" else "depth")
                for path in directory.glob("*.png"):
                    value = np.full((24, 32), 255 if task == "V05" else 0, dtype=np.uint16)
                    Image.fromarray(value).save(path)
                with self.assertRaisesRegex(Invalid, "No valid"):
                    prepare_dataset(plan, base / "source", base / "output", settings)
                self.assertFalse((base / "output/dataset-seal.json").exists())

    def test_association_failure_preserves_all_rgb_frames_and_blocks_acceptance(self):
        plan, settings = raw_fixtures(self.root / "source", ["V07"])
        trajectory = self.root / "source/V07/groundtruth.txt"
        rows = trajectory.read_text().splitlines()
        trajectory.write_text("\n".join(rows[:3]) + "\n")
        with self.assertRaisesRegex(Invalid, "coverage"):
            prepare_dataset(plan, self.root / "source", self.root / "output", settings)
        self.assertFalse((self.root / "output/dataset-seal.json").exists())
        self.assertEqual(len(list((self.root / "output/public/v07-fixture/frames").iterdir())), 5)

    @unittest.skipUnless(shutil.which("ffprobe"), "ffprobe required for full video timeline verification")
    def test_real_local_video_decoder_checks_all_frame_pts(self):
        import cv2

        plan_path, settings = raw_fixtures(self.root / "source", ["V08"])
        video = self.root / "source/fixture.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (32, 24))
        self.assertTrue(writer.isOpened())
        for i in range(5):
            writer.write(np.full((24, 32, 3), i * 30, dtype=np.uint8))
        writer.release()
        plan = load_json(plan_path)
        plan["samples"][0]["rgb"] = {"kind": "video", "file": "fixture.mp4", "expected_frames": 5}
        write_json(plan_path, plan)
        result = prepare_dataset(plan_path, self.root / "source", self.root / "output", settings)
        self.assertEqual(result["frames"], 5)
        sample = Sample(load_json(self.root / "output/samples.json")[0])
        np.testing.assert_allclose([r["timestamp_s"] for r in sample.manifest["frames"]], [0, 0.5, 1, 1.5, 2])


class UpstreamMetrics(TemporaryCase):
    @classmethod
    def setUpClass(cls):
        configured = os.environ.get("AVB_REFERENCE_ROOT")
        if not configured:
            raise unittest.SkipTest("Set AVB_REFERENCE_ROOT to the explicitly fetched, verified reference pack")
        cls.references = Path(configured).resolve()
        verify_references(cls.references, list(TASKS))

    def fixture(self, tasks=None, *, both=False, name="dataset"):
        prepared, settings = prepared_fixtures(self.root / name, tasks, both_components=both)
        samples = [Sample(p) for p in load_json(prepared / "samples.json")]
        annotations = {r["sample_sha256"]: r for r in load_json(prepared / "private/annotations.json")["samples"]}
        return prepared, settings, samples, annotations, ProtocolMetrics(self.references, settings["protocols"])

    def outputs(self, prepared, sample, annotations):
        reader = AnnotationReader(prepared / "private", annotations[sample.sha256])
        good = perfect_prediction(
            sample.manifest,
            prepared / "private",
            annotations[sample.sha256],
            self.root / "good" / sample.manifest["id"],
        )
        bad = self.root / "bad" / sample.manifest["id"]
        fixed_fallback(sample.manifest, bad, {"kind": "fixed-v1", "depth_metres": 1.0})
        return reader, good, bad

    def test_all_nine_official_kernels_with_known_outputs_and_failures(self):
        prepared, _, samples, annotations, scorer = self.fixture(both=True)
        for sample in samples:
            with self.subTest(task=sample.manifest["id"]):
                gt, good, bad = self.outputs(prepared, sample, annotations)
                correct = scorer.score(sample.manifest, good, gt)
                failed = scorer.score(sample.manifest, bad, gt)
                task = sample.manifest["task_id"]
                expected = 0.6 * 20 / 21 if task == "V02" else (1.0 if TASKS[task].higher_is_better else 0.0)
                self.assertAlmostEqual(correct["value"], expected)
                if TASKS[task].higher_is_better:
                    self.assertGreater(correct["value"], failed["value"])
                else:
                    self.assertLess(correct["value"], failed["value"])

    def test_davis_empty_and_void_pixels_use_author_code(self):
        metrics = load_module(self.references, "davis", "davis2017/metrics.py")
        empty = np.zeros((24, 32), dtype=bool)
        target = empty.copy()
        target[0, 0] = True
        with np.errstate(invalid="ignore"):
            self.assertEqual(float(metrics.db_eval_iou(empty, empty)), 1)
            self.assertEqual(float(metrics.db_eval_iou(target, empty)), 0)
            self.assertEqual(float(metrics.db_eval_iou(target, empty, target)), 1)
        self.assertEqual(float(metrics.db_eval_boundary(empty, empty)), 1)

    @unittest.skipUnless(shutil.which("octave"), "Octave required to execute the original LaSOT evaluator")
    def test_lasot_port_matches_original_matlab_in_octave(self):
        gt = np.array(
            [
                [1.0, 2.0, 10.0, 6.0],
                [2.0, 2.0, 10.0, 6.0],
                [1.0, 2.0, 10.0, 6.0],
                [1.0, 2.0, 10.0, 6.0],
                [1.0, 2.0, 10.0, 6.0],
                [0.0, 2.0, 10.0, 6.0],
            ]
        )
        pred = gt.copy()
        pred[0] = [20, 20, 10, 6]
        pred[1] = [3, 2, 0, 0]  # Author carries the original preceding prediction before initialization replacement.
        pred[2, 2] = 5  # Exactly 0.5 IoU tests strict success thresholds.
        pred[3, 0] += 2  # Exactly 0.20 normalized-center distance.
        pred[4] = [np.nan, 2, 10, 6]
        absent = np.array([0, 0, 0, 0, 1, 0], dtype=bool)
        (self.root / "anno/absent").mkdir(parents=True)
        (self.root / "pred/test_tracking_result").mkdir(parents=True)
        np.savetxt(self.root / "anno/fixture.txt", gt, delimiter=",")
        np.savetxt(self.root / "anno/absent/fixture.txt", absent.astype(int), fmt="%d")
        np.savetxt(self.root / "pred/test_tracking_result/fixture.txt", pred, delimiter=",")

        def quote(p):
            return "'" + str(p).replace("'", "''") + "'"

        output = self.root / "original.json"
        script = self.root / "run.m"
        script.write_text(
            "\n".join(
                [
                    "addpath(" + quote(self.references / "lasot/utils") + ");",
                    "eval_tracker({'fixture'}, {struct('name','test')}, 'OPE', {'test'}, "
                    + quote(str(self.root / "mat") + "/")
                    + ", "
                    + quote(str(self.root / "anno") + "/")
                    + ", "
                    + quote(str(self.root / "pred") + "/")
                    + ", true);",
                    "a=load(" + quote(self.root / "mat/aveSuccessRatePlot_1alg_overlap_OPE.mat") + ");",
                    "b=load(" + quote(self.root / "mat/aveSuccessRatePlot_1alg_error_OPE.mat") + ");",
                    "s=struct('success',reshape(a.ave_success_rate_plot,1,[]),'precision',reshape(b.ave_success_rate_plot,1,[]));",
                    "f=fopen(" + quote(output) + ",'w'); fprintf(f,'%s',jsonencode(s)); fclose(f);",
                ]
            )
        )
        result = subprocess.run(
            [shutil.which("octave"), "--no-gui", "--quiet", str(script)], capture_output=True, timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace")[-2000:])
        original = load_json(output)
        actual = lasot_metrics(pred, gt, absent)
        np.testing.assert_allclose(actual["success_curve"], original["success"], rtol=0, atol=1e-14)
        np.testing.assert_allclose(actual["normalized_precision_curve"], original["precision"], rtol=0, atol=1e-14)

    def test_trackeval_combines_counts_not_mean_hota(self):
        prepared, _, samples, annotations, scorer = self.fixture(["V03"])
        sample = samples[0]
        gt, good, bad = self.outputs(prepared, sample, annotations)
        a, b = scorer.score(sample.manifest, good, gt), scorer.score(sample.manifest, bad, gt)
        combined = scorer.aggregate("V03", [a, b])
        self.assertAlmostEqual(combined["value"], np.sqrt(0.5))
        self.assertAlmostEqual(combined["auxiliary"]["IDF1"], 2 / 3)
        self.assertNotAlmostEqual(combined["value"], (a["value"] + b["value"]) / 2)
        from code_vision.bench.analysis import protocol_summary
        from test_analysis import contract
        import time

        rows = [
            {
                **value,
                "job": str(i) + arm,
                "task_id": "V03",
                "sample_sha256": str(i),
                "arm": arm,
                "repeat": 0,
                "metric": "HOTA",
                "split": "sealed-confirmation",
                "source_family": "video-" + str(i),
                "fallback": arm == "native" and i == 1,
            }
            for i, native in enumerate([a, b])
            for arm, value in [("native", native), ("E1", a)]
        ]
        analysis = protocol_summary("V03", rows, ["0", "1"], scorer, contract({"V03": 2}), deadline=time.time() + 60)
        self.assertAlmostEqual(analysis[0]["agent_advantage"], np.sqrt(0.5) - 1)
        self.assertEqual(analysis[0]["agent_fallbacks"], 1)
        self.assertNotAlmostEqual(analysis[0]["agent_advantage"], -0.5)

    def test_exposure_cohorts_recompute_nonlinear_metrics_and_retain_failures(self):
        from code_vision.bench.protocol_scorer import score_request
        from code_vision.bench.evaluation import validate_scores

        plan_path, settings = raw_fixtures(self.root / "source", ["V03"])
        plan = load_json(plan_path)
        original = plan["samples"][0]
        plan["samples"] = [
            {**copy.deepcopy(original), "id": "cohort-" + str(i), "source_family": "source-" + str(i), "split": split}
            for i, split in enumerate(["official-audit", "official-audit", "sealed-confirmation"])
        ]
        write_json(plan_path, plan)
        prepared = self.root / "prepared"
        prepare_dataset(plan_path, self.root / "source", prepared, settings)
        samples = [Sample(p) for p in load_json(prepared / "samples.json")]
        annotations = load_json(prepared / "private/annotations.json")
        indexed = {r["sample_sha256"]: r for r in annotations["samples"]}
        bundle = self.root / "scorer"
        build_scorer(
            bundle, self.references, settings, prepared / "private/annotations.json", {"V03": {"kind": "fixed-v1"}}
        )
        spec = load_json(bundle / "scorer.json")
        members = []
        for i, sample in enumerate(samples):
            prediction = self.root / "prediction" / str(i)
            if i == 1:
                fixed_fallback(sample.manifest, prediction, {"kind": "fixed-v1"})
            else:
                perfect_prediction(sample.manifest, prepared / "private", indexed[sample.sha256], prediction)
            members.append(
                {
                    "job": "synthetic-" + str(i),
                    "state": "failed" if i == 1 else "completed",
                    "definition": {
                        "sample_sha256": sample.sha256,
                        "task_id": "V03",
                        "arm": "native",
                        "repeat": 0,
                        "split": sample.manifest["split"],
                        "source_family": sample.manifest["source_family"],
                    },
                    "sample_manifest": str(sample.path),
                    "prediction_root": str(prediction),
                    "prediction_files": tree_manifest(prediction),
                    "fallback": i == 1,
                }
            )
        request = {
            "schema": "avb.evaluation-request.v1",
            "campaign": "synthetic-cohort-test",
            "contract": spec["contract"],
            "planned_trials": 3,
            "members": members,
            "annotations": {
                "manifest": str(prepared / "private/annotations.json"),
                "sha256": file_hash(prepared / "private/annotations.json"),
                "samples": indexed,
            },
        }
        path = self.root / "request.json"
        write_json(path, request)
        scores = score_request(bundle, path, self.root / "scores.json")
        validate_scores(scores, request)
        cohorts = {r["split"]: r for r in scores["cohort_aggregates"]}
        self.assertAlmostEqual(scores["aggregates"][0]["value"], np.sqrt(2 / 3))
        self.assertAlmostEqual(cohorts["official-audit"]["value"], np.sqrt(1 / 2))
        self.assertEqual(cohorts["official-audit"]["denominator"], 2)
        self.assertEqual(cohorts["official-audit"]["fallbacks"], 1)
        self.assertEqual(cohorts["sealed-confirmation"]["value"], 1.0)
        missing = copy.deepcopy(scores)
        missing["cohort_aggregates"].pop()
        with self.assertRaisesRegex(Invalid, "exposure cohort"):
            validate_scores(missing, request)
        changed = copy.deepcopy(request)
        changed["members"][0]["definition"]["split"] = "sealed-confirmation"
        write_json(self.root / "relabelled.json", changed)
        with self.assertRaisesRegex(Invalid, "identity changed"):
            score_request(bundle, self.root / "relabelled.json", self.root / "invalid.json")

    def test_dancetrack_distractor_preprocessing_matches_author_defaults(self):
        plan, settings = raw_fixtures(self.root / "source", ["V03"])
        path = self.root / "source/V03/gt.txt"
        path.write_text(path.read_text() + "1,99,20,10,4,4,1,8,1\n")
        prepared = self.root / "prepared"
        prepare_dataset(plan, self.root / "source", prepared, settings)
        sample = Sample(load_json(prepared / "samples.json")[0])
        record = load_json(prepared / "private/annotations.json")["samples"][0]
        output = perfect_prediction(sample.manifest, prepared / "private", record, self.root / "output")
        prediction = load_json(output / "prediction.json")
        prediction["detections"].append({"frame": 0, "id": 99, "box": [19, 9, 4, 4], "score": 1.0})
        write_json(output / "prediction.json", prediction)
        scorer = ProtocolMetrics(self.references, settings["protocols"])
        self.assertEqual(
            scorer.score(sample.manifest, output, AnnotationReader(prepared / "private", record))["value"], 1
        )
        text = (self.references / "dancetrack/TrackEval/scripts/run_mot_challenge.py").read_text()
        self.assertIn("'DO_PREPROC': True", text)

    def test_tap_official_first_query_order_and_excluded_prefix(self):
        prepared, _, samples, annotations, scorer = self.fixture(["V04"])
        sample = samples[0]
        gt, good, _ = self.outputs(prepared, sample, annotations)
        raw = self.root / "dataset/source/V04"
        points, occluded = np.load(raw / "points.npy"), np.load(raw / "occluded.npy")
        function = extracted_functions(
            self.references, "tapvid", "tapnet/tapvid/evaluation_datasets.py", ["sample_queries_first"]
        )["sample_queries_first"]
        original = function(occluded, points * [32, 24], np.zeros((5, 24, 32, 3), dtype=np.uint8))
        query = np.array([[q["frame"], q["y"], q["x"]] for q in sample.manifest["inputs"]["queries"]])
        np.testing.assert_allclose(query, original["query_points"][0], rtol=0, atol=1e-8)
        tracks = np.load(good / "tracks.npy")
        hidden = np.load(good / "occluded.npy")
        for i, q in enumerate(sample.manifest["inputs"]["queries"]):
            tracks[i, : q["frame"] + 1] = 10000
            hidden[i, : q["frame"] + 1] = ~hidden[i, : q["frame"] + 1]
        np.save(good / "tracks.npy", tracks)
        np.save(good / "occluded.npy", hidden)
        self.assertEqual(scorer.score(sample.manifest, good, gt)["value"], 1)

    def test_tum_time_association_matches_official_one_to_one_algorithm(self):
        function = extracted_functions(
            self.references, "trajectory", "test/tum_benchmark_tools/associate.py", ["associate"]
        )["associate"]
        first = [1.0, 1.01, 1.02, 2.0]
        second = [1.005, 1.018, 2.02]
        expected = function(dict.fromkeys(first), dict.fromkeys(second), 0, 0.02)
        actual = associate_times(first, second, 0.02)
        self.assertEqual(sorted((first[i], second[j]) for i, j in actual.items()), expected)

    def test_flow_formula_matches_pinned_torch_expression_and_invalid_mask(self):
        import torch

        source = self.references / "flow/evaluate_MOFNet.py"
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "validate_sintel")
        expression = next(
            n.value
            for n in ast.walk(function)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "epe" for t in n.targets)
            and any(isinstance(v, ast.Name) and v.id == "flow_pre" for v in ast.walk(n.value))
        )
        rng = np.random.default_rng(7)
        pred = rng.normal(size=(4, 2, 24, 32))
        target = rng.normal(size=pred.shape)
        original = eval(
            compile(ast.Expression(expression), str(source), "eval"),
            {"torch": torch, "flow_pre": torch.from_numpy(pred), "flows": torch.from_numpy(target)},
        )
        np.testing.assert_allclose(np.linalg.norm(pred - target, axis=1), original.numpy(), rtol=1e-14)
        prepared, _, samples, annotations, scorer = self.fixture(["V05"])
        sample = samples[0]
        gt, good, _ = self.outputs(prepared, sample, annotations)
        flow = np.load(good / "000000.npy")
        flow[:, -1] = 1e8  # invalid annotation pixels must have no effect
        np.save(good / "000000.npy", flow)
        self.assertEqual(scorer.score(sample.manifest, good, gt)["value"], 0)
        a = {"statistics": {"error_sum": 1.0, "pixels": 1}}
        b = {"statistics": {"error_sum": 90.0, "pixels": 9}}
        self.assertAlmostEqual(scorer.aggregate("V05", [a, b])["value"], 9.1)

    def test_metric_depth_does_not_fit_away_scale_error(self):
        prepared, _, samples, annotations, scorer = self.fixture(["V06"])
        sample = samples[0]
        gt, good, _ = self.outputs(prepared, sample, annotations)
        for row in load_json(good / "prediction.json")["depths"]:
            path = good / row["path"]
            np.save(path, 2 * np.load(path))
        result = scorer.score(sample.manifest, good, gt)
        self.assertAlmostEqual(result["value"], 1.0)
        self.assertAlmostEqual(result["auxiliary"]["RMSE"], 3.0)
        self.assertEqual(result["auxiliary"]["delta1"], 0)
        self.assertEqual(result["statistics"]["scored_frames"], 5)

    def test_sim3_and_degenerate_trajectory_keep_full_coverage(self):
        from scipy.spatial.transform import Rotation

        prepared, _, samples, annotations, scorer = self.fixture(["V07"])
        sample = samples[0]
        gt, good, bad = self.outputs(prepared, sample, annotations)
        prediction = load_json(good / "prediction.json")
        rotation = Rotation.from_euler("z", 0.7).as_matrix()
        translation = np.array([5, 6, 7])
        for row in prediction["poses"]:
            matrix = np.asarray(row["matrix"])
            matrix[:3, :3] = rotation @ matrix[:3, :3]
            matrix[:3, 3] = 2 * rotation @ matrix[:3, 3] + translation
            row["matrix"] = matrix.tolist()
        write_json(good / "prediction.json", prediction)
        result = scorer.score(sample.manifest, good, gt)
        self.assertAlmostEqual(result["value"], 0, places=12)
        self.assertAlmostEqual(result["auxiliary"]["RPE_translation_RMSE"], 0, places=12)
        failed = scorer.score(sample.manifest, bad, gt)
        self.assertGreater(failed["value"], 0)
        self.assertTrue(failed["statistics"]["degenerate_alignment"])
        self.assertEqual(failed["statistics"]["associated_frames"], 5)
        self.assertEqual(failed["statistics"]["adjacent_pairs"], 4)

    def test_count_port_matches_author_rounding_epsilon_and_obo_statements(self):
        import torch

        path = self.references / "repcount/testing/test_looping.py"
        tree = ast.parse(path.read_text())
        batch_loop = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.For)
            and isinstance(n.target, ast.Tuple)
            and [e.id for e in n.target.elts] == ["input", "target"]
        )
        names = {"count", "predict_count", "mae", "gaps", "OBO"}
        selected = [
            n
            for n in batch_loop.body
            if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))
            or (isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "item")
        ]
        code = compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec")
        for pred, count in [(0.5, 0), (1.5, 0), (2.5, 3), (3.5, 3), (4.5, 3), (20.0, 10)]:
            namespace = {
                "torch": torch,
                "output": torch.tensor([[pred]], dtype=torch.float64),
                "target": torch.tensor([[count]], dtype=torch.float64),
                "device": "cpu",
                "acc": 0,
            }
            exec(code, namespace)
            actual = repetition_metrics(pred, count)
            self.assertAlmostEqual(actual["normalized_MAE"], namespace["mae"].item())
            self.assertEqual(actual["OBO"], namespace["OBO"])
            self.assertEqual(actual["rounded_count"], namespace["predict_count"].item())

    def test_qv_empty_query_remains_in_full_denominator_and_top_ten_is_stable(self):
        prepared, _, samples, annotations, scorer = self.fixture(["V09"])
        sample = samples[0]
        gt, good, bad = self.outputs(prepared, sample, annotations)
        a = scorer.score(sample.manifest, good, gt)
        b = scorer.score(sample.manifest, bad, gt)
        self.assertEqual(scorer.aggregate("V09", [a, b])["value"], 0.5)
        prediction = {
            "moments": [{"start_s": 0.0, "end_s": 0.25, "score": 0.9} for _ in range(10)]
            + [{"start_s": 0.5, "end_s": 1.5, "score": 0.8}]
        }
        write_json(good / "prediction.json", prediction)
        self.assertEqual(scorer.score(sample.manifest, good, gt)["value"], 0)
        prediction["moments"][-1]["score"] = 1.0
        write_json(good / "prediction.json", prediction)
        self.assertEqual(scorer.score(sample.manifest, good, gt)["value"], 1)

    def test_reference_and_annotation_tampering_are_rejected(self):
        copied = self.root / "reference-copy"
        shutil.copytree(self.references / "qvhighlights", copied / "qvhighlights")
        path = copied / "qvhighlights/standalone_eval/utils.py"
        path.write_text(path.read_text() + "\n# changed\n")
        with self.assertRaisesRegex(Invalid, "changed"):
            verify_references(copied, ["V09"])
        prepared, _, _, annotations, _ = self.fixture(["V08"])
        record = next(iter(annotations.values()))
        payload = prepared / "private" / record["metadata"]["payload"]
        original = load_json(payload)
        original["count"] = 999
        write_json(payload, original)
        with self.assertRaisesRegex(Invalid, "changed"):
            AnnotationReader(prepared / "private", record)

    def test_one_pass_component_subset_is_labelled_without_weakening_main_coverage(self):
        prepared, settings, samples, _, _ = self.fixture(["V04"], both=True)
        bundle = self.root / "scorer"
        built = build_scorer(
            bundle, self.references, settings, prepared / "private/annotations.json", {"V04": {"kind": "fixed-v1"}}
        )
        config = demo_config()
        config["evaluation_contract_sha256"] = built["evaluation_contract_sha256"]
        trials = [{"sample_id": s.manifest["id"], "arm": "native", "repeat": 0} for s in samples]
        trials.append({"sample_id": samples[0].manifest["id"], "arm": "one_pass", "repeat": 0})
        campaign = self.root / "campaign"
        prepare(campaign, config, [str(s.path) for s in samples], trials)
        _, ledger, _ = open_campaign(campaign)
        for job in ledger.store.jobs(ledger.campaign):
            ledger.claim(job["id"], "test")
            ledger.finish(job["id"], "test", "failed", detail="known synthetic failure")
        seal(campaign)
        result = evaluate(
            campaign,
            self.root / "evaluation",
            scorer_spec=bundle / "scorer.json",
            annotations=prepared / "private/annotations.json",
        )
        groups = {r["arm"]: r for r in result["scores"]["aggregates"]}
        self.assertEqual(result["planned_trials"], 3)
        self.assertTrue(groups["native"]["component_coverage"]["complete"])
        self.assertFalse(groups["one_pass"]["component_coverage"]["complete"])
        self.assertEqual(groups["one_pass"]["denominator"], 1)
        from code_vision.bench.protocol_scorer import score_request

        request = load_json(self.root / "evaluation/request.json")
        request["members"] = [r for r in request["members"] if r["definition"]["arm"] == "native"]
        request["members"][0]["definition"]["arm"] = "one_pass"
        request["planned_trials"] = 2
        write_json(self.root / "missing-main-component.json", request)
        with self.assertRaisesRegex(Invalid, "component/rendering"):
            score_request(bundle, self.root / "missing-main-component.json", self.root / "invalid-scores.json")

    def test_predeclared_single_rendering_repeat_does_not_change_primary_sintel_pair(self):
        prepared, settings, samples, _, _ = self.fixture(["V05"], both=True)
        bundle = self.root / "scorer"
        built = build_scorer(
            bundle, self.references, settings, prepared / "private/annotations.json", {"V05": {"kind": "fixed-v1"}}
        )
        config = demo_config(arms=["native"])
        config["evaluation_contract_sha256"] = built["evaluation_contract_sha256"]
        trials = [{"sample_id": s.manifest["id"], "arm": "native", "repeat": 0} for s in samples]
        trials.append({"sample_id": samples[0].manifest["id"], "arm": "native", "repeat": 1})
        campaign = self.root / "campaign"
        prepare(campaign, config, [str(s.path) for s in samples], trials)
        _, ledger, _ = open_campaign(campaign)
        for job in ledger.store.jobs(ledger.campaign):
            ledger.claim(job["id"], "test")
            ledger.finish(job["id"], "test", "failed", detail="synthetic complete-denominator repeat check")
        seal(campaign)
        result = evaluate(
            campaign,
            self.root / "evaluation",
            scorer_spec=bundle / "scorer.json",
            annotations=prepared / "private/annotations.json",
        )
        groups = {r["repeat"]: r for r in result["scores"]["aggregates"]}
        self.assertEqual(result["planned_trials"], 3)
        self.assertEqual(groups[0]["denominator"], 2)
        self.assertTrue(groups[0]["component_coverage"]["complete"])
        self.assertEqual(groups[1]["denominator"], 1)
        self.assertFalse(groups[1]["component_coverage"]["complete"])
        from code_vision.bench.protocol_scorer import score_request

        request = load_json(self.root / "evaluation/request.json")
        # Keep both annotation members and the full failure denominator so
        # this negative check reaches the primary-rendering coverage guard.
        other_primary = next(
            m
            for m in request["members"]
            if m["definition"]["repeat"] == 0 and m["definition"]["sample_sha256"] == samples[1].sha256
        )
        other_primary["definition"]["repeat"] = 1
        write_json(self.root / "missing-primary-rendering.json", request)
        with self.assertRaisesRegex(Invalid, "component/rendering"):
            score_request(bundle, self.root / "missing-primary-rendering.json", self.root / "invalid-scores.json")

    def test_frozen_offline_scorer_scores_all_failed_trials_without_omissions(self):
        prepared, settings, samples, _, _ = self.fixture(both=True)
        policies = {
            t: {"kind": "fixed-v1", **({"depth_metres": 1.0} if t == "V06" else {})} for t in settings["protocols"]
        }
        bundle = self.root / "scorer"
        built = build_scorer(bundle, self.references, settings, prepared / "private/annotations.json", policies)
        config = demo_config()
        config["evaluation_contract_sha256"] = built["evaluation_contract_sha256"]
        campaign = self.root / "campaign"
        prepare(campaign, config, [str(s.path) for s in samples])
        with self.assertRaises(Invalid):
            evaluate(
                campaign,
                self.root / "premature",
                scorer_spec=bundle / "scorer.json",
                annotations=prepared / "private/annotations.json",
            )
        _, ledger, _ = open_campaign(campaign)
        for job in ledger.store.jobs(ledger.campaign):
            ledger.claim(job["id"], "test")
            ledger.finish(job["id"], "test", "failed", detail="deliberate synthetic all-failure protocol check")
        seal(campaign)
        try:
            result = evaluate(
                campaign,
                self.root / "evaluation",
                scorer_spec=bundle / "scorer.json",
                annotations=prepared / "private/annotations.json",
            )
        except RuntimeError:
            self.fail((self.root / "evaluation/scorer.log").read_text()[-6000:])
        self.assertEqual(result["planned_trials"], 22)
        self.assertEqual(result["failed_trials"], 22)
        self.assertFalse(result["official_benchmark_result"])
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["result_kind"], "research_protocol")
        self.assertEqual(len(result["scores"]["aggregates"]), 18)
        self.assertEqual(sum(r["denominator"] for r in result["scores"]["aggregates"]), 22)
        self.assertEqual(load_json(self.root / "evaluation/scorer-receipt.json")["devices"], "minimal")
        self.assertTrue(all(np.isfinite(r["value"]) for r in result["scores"]["records"]))
        depths = [r for r in result["scores"]["records"] if r["task_id"] == "V06"]
        self.assertTrue(all(r["value"] > 0 for r in depths))
        # Exercise reporting labels with explicit test metadata, not a real run.
        classification_fixture = copy.deepcopy(result)
        classification_fixture["synthetic"] = False
        write_json(self.root / "classification-fixture.json", classification_fixture)
        report(self.root / "classification-fixture.json", self.root / "classification.md")
        text = (self.root / "classification.md").read_text()
        self.assertIn("Frozen research protocol", text)
        self.assertNotIn("Synthetic engineering", text)
        frozen = bundle / "code/code_vision_scorer/protocol_metrics.py"
        frozen.write_text(frozen.read_text() + "\n# tamper\n")
        with self.assertRaisesRegex(Invalid, "changed"):
            evaluate(
                campaign,
                self.root / "tampered",
                scorer_spec=bundle / "scorer.json",
                annotations=prepared / "private/annotations.json",
            )
