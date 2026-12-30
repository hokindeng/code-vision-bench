"""No-network regressions for partial provider receipts and duplicate dispatch."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from code_vision.bench.common import Invalid, NeedsReview, digest, load_json, write_json
from code_vision.bench.http_receipt import completed_reply, _inline_request as file_request
from code_vision.bench.provider import recover_direct_receipt


class HttpReceiptTests(unittest.IsolatedAsyncioTestCase):
    async def run_transport(self, root, exit_code, content):
        async def spawn(*args, **kwargs):
            self.assertIn("avb@/deployment/credential-handle", args)
            self.assertIn("X-Client-Request-Id: original-request", args)
            Path(args[args.index("--output") + 1]).write_bytes(content)
            Path(args[args.index("--dump-header") + 1]).write_bytes(
                b"HTTP/2 200\r\nx-request-id: provider-original\r\nset-cookie: private-value\r\n\r\n"
            )

            class Child:
                returncode = exit_code

                async def communicate(self, body):
                    return b"200", b""

            return Child()

        mocked = AsyncMock(side_effect=spawn)
        with patch("code_vision.bench.http_receipt.asyncio.create_subprocess_exec", mocked):
            if exit_code:
                with self.assertRaises(NeedsReview):
                    await file_request(
                        "https://example.org/responses",
                        "/deployment/credential-handle",
                        body=b'{"synthetic":true}',
                        timeout=30,
                        maximum_bytes=1000,
                        request_id="original-request",
                        receipt_directory=root,
                    )
                result = None
            else:
                result = await file_request(
                    "https://example.org/responses",
                    "/deployment/credential-handle",
                    body=b'{"synthetic":true}',
                    timeout=30,
                    maximum_bytes=1000,
                    request_id="original-request",
                    receipt_directory=root,
                )
            with self.assertRaisesRegex(NeedsReview, "Original HTTP intent"):
                await file_request(
                    "https://example.org/responses",
                    "/deployment/credential-handle",
                    body=b'{"synthetic":true}',
                    timeout=30,
                    maximum_bytes=1000,
                    request_id="original-request",
                    receipt_directory=root,
                )
        self.assertEqual(mocked.await_count, 1)
        self.assertEqual((root / "body.bin").read_bytes(), content)
        receipt = load_json(root / "transport.json")
        self.assertEqual(receipt["provider_request_id"], "provider-original")
        self.assertNotIn("private-value", json.dumps(receipt))
        self.assertEqual(receipt["curl_exit_code"], exit_code)
        return result, receipt

    async def test_timeout_retains_partial_reply_and_never_reposts(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, receipt = await self.run_transport(Path(temporary) / "http", 28, b'{"id":"partial')
            self.assertIsNone(result)
            self.assertFalse(receipt["complete"])

    async def test_complete_response_has_durable_bytes_before_return(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "http"
            result, receipt = await self.run_transport(path, 0, b'{"id":"complete"}')
            self.assertEqual(result, (200, "provider-original", b'{"id":"complete"}'))
            self.assertTrue(receipt["complete"])
            intent = load_json(path / "intent.json")
            recovered = completed_reply(
                path, request_id="original-request", body_sha256=intent["body_sha256"], maximum_bytes=1000
            )
            self.assertEqual(recovered[1], result[2])
            (path / "body.bin").write_bytes(b'{"id":"tampered"}')
            with self.assertRaisesRegex(Invalid, "bytes changed"):
                completed_reply(
                    path, request_id="original-request", body_sha256=intent["body_sha256"], maximum_bytes=1000
                )

    async def test_direct_controller_recovers_the_original_http_body_without_a_new_call(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "requests/0000"
            payload = {"synthetic": True}
            write_json(root / "request.json", payload)
            write_json(
                root / "transport-request.json", {"request_id": "original-request", "request_sha256": digest(payload)}
            )
            await self.run_transport(root / "http", 0, b'{"id":"complete"}')
            ledger = SimpleNamespace(config={"limits": {"image_token_reserve": 4096}})
            with patch("code_vision.bench.provider.MAX_REPLY_BYTES", 1000):
                self.assertTrue(recover_direct_receipt(ledger, root, {"id": "original-attempt"}))
                self.assertTrue(recover_direct_receipt(ledger, root, {"id": "original-attempt"}))
            self.assertEqual((root / "response.json").read_bytes(), b'{"id":"complete"}')
            self.assertEqual(load_json(root / "receipt.json")["attempt_id"], "original-attempt")
