"""Real local HTTP/SSE admission tests; no model service or usage invented."""

import http.client, json, threading, unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from code_vision.bench import codex_client as client


class ContextAdmission(unittest.TestCase):
    def exchange(self, payload, *, capacity, compression=None):
        server = ThreadingHTTPServer(("127.0.0.1", 0), client.ResponseProxy)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        original = {
            "id": "synthetic-response",
            "object": "response",
            "status": "completed",
            "output": [],
            "usage": {"input_tokens": 23, "output_tokens": 7, "total_tokens": 30},
        }
        try:
            with (
                patch.object(client, "NATIVE_ENCODED_LIMIT", capacity),
                patch.object(client, "exchange", return_value=original) as send,
            ):
                connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
                headers = {"Content-Type": "application/json"}
                if compression:
                    headers["Content-Encoding"] = compression
                connection.request("POST", "/v1/responses", body=json.dumps(payload), headers=headers)
                response = connection.getresponse()
                status = response.status
                body = response.read().decode()
                connection.close()
                return status, body, send.call_args_list, original
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()

    def test_oversized_rejected_as_native_context_event_before_provider(self):
        status, body, calls, _ = self.exchange({"input": [{"role": "user", "content": "x" * 1000}]}, capacity=128)
        self.assertEqual(status, 200)
        self.assertIn("event: response.failed", body)
        self.assertIn("context_length_exceeded", body)
        self.assertEqual(calls, [])
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
        self.assertTrue(events)
        self.assertTrue(all(event["response"].get("usage") is None for event in events))

    def test_admitted_payload_and_real_usage_unchanged(self):
        payload = {"input": [{"role": "user", "content": "synthetic"}]}
        status, body, calls, original = self.exchange(payload, capacity=4096)
        self.assertEqual(status, 200)
        self.assertEqual(calls[0].args[0], {"method": "model", "payload": payload})
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1]["response"]["usage"], original["usage"])

    def test_common_tool_comparison_keeps_its_original_transport(self):
        status, body, calls, _ = self.exchange({"input": ["x" * 1000]}, capacity=None)
        self.assertEqual(status, 200)
        self.assertEqual(len(calls), 1)
        self.assertIn("response.completed", body)

    def test_exact_boundary_is_admitted(self):
        payload = {"input": ["synthetic"]}
        size = len(json.dumps(payload, separators=(",", ":")).encode())
        self.assertEqual(len(self.exchange(payload, capacity=size)[2]), 1)
        self.assertEqual(self.exchange(payload, capacity=size - 1)[2], [])

    def test_compressed_payload_never_reaches_provider(self):
        status, body, calls, _ = self.exchange({"input": []}, capacity=4096, compression="gzip")
        self.assertEqual(status, 400)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
