"""Regressions from the first real development batch; no model calls."""

import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest

from code_vision.bench.campaign import open_campaign, prepare
from code_vision.bench.common import Invalid, digest, file_hash, write_json
from code_vision.bench.fixtures import demo_config, make_samples
from code_vision.bench.manifest import Sample
from code_vision.bench.provider import input_bound, parse_output, reasoning_replay_index
from code_vision.bench.trial import CpuPool, Trial


class RealHarnessRegressions(unittest.TestCase):
    def test_inspect_reports_recoverable_tool_error_and_accepts_next_call(self):
        from inspect_ai.model import ChatMessageAssistant, execute_tools
        from inspect_ai.tool import ToolCall
        from code_vision.bench.provider import TRIALS
        from code_vision.bench.runner import observe_tool

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = demo_config(arms=["native"])
            config["limits"]["max_images_per_request"] = 4
            prepare(root / "campaign", config, make_samples(root / "data", ["V04"]))
            _, ledger, samples = open_campaign(root / "campaign")
            job = ledger.store.jobs(ledger.campaign)[0]["id"]
            ledger.claim(job, "test")
            trial = Trial(root / "campaign", ledger, job, "test", next(iter(samples.values())), CpuPool(1))
            trial.initial_message()
            key = "recoverable-tool-regression"
            TRIALS[key] = trial
            try:
                tools = [observe_tool(key)]

                async def run(frames, call_id):
                    message = ChatMessageAssistant(
                        content="", tool_calls=[ToolCall(id=call_id, function="observe", arguments={"frames": frames})]
                    )
                    return await execute_tools([message], tools, max_output=0)

                denied = asyncio.run(run([0, 1], "denied"))
                self.assertIn("Only 1 additional", denied.messages[0].error.message)
                self.assertEqual(trial._remaining_image_slots(), 1)
                accepted = asyncio.run(run([0], "accepted"))
                self.assertIsNone(accepted.messages[0].error)
                self.assertEqual(trial._remaining_image_slots(), 0)
                self.assertEqual(ledger.row(job)["state"], "running")
                self.assertEqual(ledger.summary()["usage"]["agent_calls"], 0)
            finally:
                del TRIALS[key]

    def test_full_history_image_admission_is_recoverable_and_replayable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = demo_config(arms=["native"])
            config["limits"]["max_images_per_request"] = 4
            prepare(root / "campaign", config, make_samples(root / "data", ["V04"]))
            _, ledger, samples = open_campaign(root / "campaign")
            job = ledger.store.jobs(ledger.campaign)[0]["id"]
            ledger.claim(job, "test")
            trial = Trial(root / "campaign", ledger, job, "test", next(iter(samples.values())), CpuPool(1))
            initial = copy.deepcopy(trial.initial_message())
            self.assertEqual(len(initial["images"]), 3)
            denied = asyncio.run(trial.invoke("observe", frames=[0, 1]))
            self.assertIn("Only 1 additional", denied["tool_error"])
            self.assertEqual(trial._remaining_image_slots(), 1)
            delivered = asyncio.run(trial.invoke("observe", frames=[0]))
            self.assertEqual(delivered["remaining_context_image_slots"], 0)
            self.assertIn("tool_error", asyncio.run(trial.invoke("observe", frames=[1])))
            replay = Trial(root / "campaign", ledger, job, "test", trial.sample, CpuPool(1))
            self.assertEqual(replay.initial_message(), initial)
            self.assertEqual(asyncio.run(replay.invoke("observe", frames=[0, 1])), denied)
            self.assertEqual(asyncio.run(replay.invoke("observe", frames=[0])), delivered)
            self.assertEqual(ledger.summary()["usage"]["agent_calls"], 0)

    def test_compact_card_preserves_complete_code_input_and_causal_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = make_samples(root / "data", ["V04", "V02"])
            offline = Sample(paths[0])
            card = offline.task_card()
            full = offline.stage(root / "input")
            self.assertNotIn("frames", card)
            self.assertEqual(card["inputs"], full["inputs"])
            self.assertEqual(len(full["frames"]), card["input_manifest"]["available_frame_count"])
            frame = copy.deepcopy(offline.manifest["frames"][-1])
            offline.manifest["frames"].extend(
                {**frame, "index": i, "path": f"frames/{i}.png", "timestamp_s": i} for i in range(7, 10007)
            )
            self.assertLess(len(json.dumps(offline.task_card())), 6000)
            causal = Sample(paths[1]).task_card(0)
            self.assertEqual(causal["input_manifest"]["available_frame_count"], 1)
            self.assertEqual(causal["input_manifest"]["last_frame"]["index"], 0)
            self.assertFalse(causal["input_manifest"]["all_protocol_frames_available_to_code"])

    def test_encrypted_state_uses_verified_usage_without_changing_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            items = [
                {"id": f"r{i}", "type": "reasoning", "summary": [], "encrypted_content": "x" * 200000 + str(i)}
                for i in range(2)
            ]
            raw = {"output": items, "usage": {"input_tokens": 50, "output_tokens": 2000}}
            write_json(root / "response.json", raw)
            write_json(root / "receipt.json", {"response_sha256": file_hash(root / "response.json")})
            index = reasoning_replay_index([root])
            payload = {"input": [*items, {"type": "input_image", "image_url": "data:image/png;base64," + "y" * 200000}]}
            identity = digest(payload)
            bound, images = input_bound(payload, 4096, index)
            self.assertEqual(images, 1)
            self.assertGreater(bound, 4096 + 2000)
            self.assertLess(bound, 8000)
            self.assertEqual(digest(payload), identity)
            with self.assertRaises(Invalid):
                input_bound(payload, 4096)
            with self.assertRaises(Invalid):
                input_bound({"input": [items[0], items[0]]}, 4096, index)
            changed = copy.deepcopy(items[0])
            changed["encrypted_content"] += "tampered"
            with self.assertRaises(Invalid):
                input_bound({"input": [changed]}, 4096, index)
            write_json(root / "response.json", {**raw, "usage": {"output_tokens": 1}})
            with self.assertRaises(Invalid):
                reasoning_replay_index([root])

    def test_codex_omitted_empty_content_matches_only_the_original_reasoning(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            item = {
                "id": "r-codex",
                "type": "reasoning",
                "summary": [],
                "content": [],
                "encrypted_content": "original-opaque-state",
            }
            response = {"output": [item], "usage": {"input_tokens": 50, "output_tokens": 2000}}
            write_json(root / "response.json", response)
            write_json(root / "receipt.json", {"response_sha256": file_hash(root / "response.json")})
            index = reasoning_replay_index([root])
            omitted = {k: v for k, v in item.items() if k != "content"}
            payload = {"input": [omitted]}
            before = digest(payload)
            bound, images = input_bound(payload, 4096, index)
            self.assertEqual(images, 0)
            self.assertGreater(bound, 2000)
            self.assertLess(bound, 4000)
            self.assertEqual(digest(payload), before)
            for field, value in [
                ("id", "another-id"),
                ("encrypted_content", "changed"),
                ("summary", [{"type": "summary_text", "text": "changed"}]),
                ("content", [{"type": "reasoning_text", "text": "changed"}]),
            ]:
                with self.subTest(field=field, value=value), self.assertRaises(Invalid):
                    input_bound({"input": [{**omitted, field: value}]}, 4096, index)
            with self.assertRaisesRegex(Invalid, "Duplicate encrypted reasoning"):
                input_bound({"input": [item, omitted]}, 4096, index)
            input_bound({"input": [{**omitted, "content": None}]}, 4096, index)
            # Neither representation can be accepted without an authentic receipt.
            with self.assertRaises(Invalid):
                input_bound(payload, 4096)

    def test_incomplete_one_pass_is_explicit_and_never_repaired_as_valid_code(self):
        raw = {
            "model": "test",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {"type": "function_call", "name": "execute", "call_id": "c", "arguments": '{"code":"unfinished'}
            ],
        }
        out = parse_output(raw, {"input_tokens": 10, "output_tokens": 8000, "usd_micros": 1})
        self.assertEqual(out.choices[0].stop_reason, "max_tokens")
        self.assertTrue(out.message.tool_calls[0].parse_error)
        self.assertEqual(out.message.tool_calls[0].arguments, {})


if __name__ == "__main__":
    unittest.main()
