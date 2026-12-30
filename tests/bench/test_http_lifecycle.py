"""Real curl/TLS/process-death checks against a local, zero-cost HTTP fixture."""

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from code_vision.bench.common import NeedsReview, load_json
from code_vision.bench.http_receipt import completed_reply, file_request


class HttpLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.cert, cls.key = cls.root / "ca.pem", cls.root / "server-key.pem"
        subprocess.run(
            [
                "/usr/bin/openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(cls.key),
                "-out",
                str(cls.cert),
                "-days",
                "1",
                "-subj",
                "/CN=127.0.0.1",
                "-addext",
                "subjectAltName=IP:127.0.0.1",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=15,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(self.directory.cleanup)
        self.work = Path(self.directory.name)
        # This is a freshly created synthetic string, never a deployment secret.
        self.handle = self.work / "fixture-auth.txt"
        self.handle.write_text("synthetic-local-fixture\n")
        self.handle.chmod(0o600)
        self.requests = []
        self.received = threading.Event()
        test = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = self.rfile.read(int(self.headers["Content-Length"]))
                test.requests.append((self.path, payload))
                test.received.set()
                reply = json.dumps({"id": "local-response", "usage": {"input_tokens": 5, "output_tokens": 3}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(reply)))
                self.send_header("x-request-id", "local-provider-id")
                self.end_headers()
                if self.path == "/delayed":
                    time.sleep(1.5)
                if self.path == "/partial":
                    self.wfile.write(reply[:12])
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self.wfile.write(reply)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(self.cert, self.key)
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def endpoint(self, path):
        return f"https://127.0.0.1:{self.server.server_address[1]}/{path}"

    def call(self, path, root=None):
        with patch.dict(os.environ, {"CURL_CA_BUNDLE": str(self.cert)}):
            return asyncio.run(
                file_request(
                    self.endpoint(path),
                    str(self.handle),
                    body=b'{"synthetic":true}',
                    timeout=8,
                    maximum_bytes=10000,
                    request_id="local-original-request",
                    receipt_directory=root or self.work / "http",
                )
            )

    def test_real_tls_reply_is_durable_and_duplicate_post_is_refused(self):
        status, provider_id, raw = self.call("complete")
        self.assertEqual(status, 200)
        self.assertEqual(provider_id, "local-provider-id")
        self.assertEqual(json.loads(raw)["id"], "local-response")
        with self.assertRaisesRegex(NeedsReview, "Original HTTP intent"):
            self.call("complete")
        self.assertEqual(len(self.requests), 1)
        receipt = load_json(self.work / "http/transport.json")
        self.assertTrue(receipt["complete"])
        self.assertNotIn("synthetic-local-fixture", json.dumps(receipt))

    def test_real_partial_http_body_is_retained_and_not_retried(self):
        with self.assertRaises(NeedsReview):
            self.call("partial")
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(len((self.work / "http/body.bin").read_bytes()), 12)
        self.assertFalse(load_json(self.work / "http/transport.json")["complete"])
        with self.assertRaises(NeedsReview):
            self.call("partial")
        self.assertEqual(len(self.requests), 1)

    def test_sigkill_controller_does_not_lose_the_original_reply(self):
        root = self.work / "killed-controller-http"
        code = (
            "import asyncio,sys; from code_vision.bench.http_receipt import file_request; "
            'asyncio.run(file_request(sys.argv[1],sys.argv[2],body=b"{}",timeout=8,maximum_bytes=10000,'
            'request_id="local-original-request",receipt_directory=sys.argv[3]))'
        )
        parent = subprocess.Popen(
            [sys.executable, "-c", code, self.endpoint("delayed"), str(self.handle), str(root)],
            env={**os.environ, "CURL_CA_BUNDLE": str(self.cert)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(lambda: parent.poll() is None and parent.kill())
        self.assertTrue(self.received.wait(6), "Local fixture never received the original request")
        parent.kill()
        parent.wait(timeout=3)
        until = time.monotonic() + 8
        while not (root / "transport.json").exists() and time.monotonic() < until:
            time.sleep(0.05)
        intent = load_json(root / "intent.json")
        recovered = completed_reply(
            root, request_id="local-original-request", body_sha256=intent["body_sha256"], maximum_bytes=10000
        )
        self.assertIsNotNone(recovered)
        self.assertEqual(json.loads(recovered[1])["id"], "local-response")
        self.assertEqual(len(self.requests), 1)
        # Even a second worker invocation is a receipt read, never another POST.
        result = subprocess.run(
            [sys.executable, "-m", "code_vision.bench.http_transport", "--root", str(root)],
            capture_output=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(len(self.requests), 1)


if __name__ == "__main__":
    unittest.main()
